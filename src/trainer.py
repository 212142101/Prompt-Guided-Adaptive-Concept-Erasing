from __future__ import annotations

import time
from pathlib import Path

import torch

from .losses import classification_loss
from .utils import AverageMeter, accuracy, save_json


class DomainExpertPretrainer:
    def __init__(self, cfg, model, loader_bundle, logger, run_dir: str | Path):
        self.cfg = cfg
        self.model = model
        self.domain = loader_bundle["domain"]
        self.train_loader = loader_bundle["train_loader"]
        self.eval_loader = loader_bundle["eval_loader"]
        self.logger = logger
        self.run_dir = Path(run_dir)
        self.device = torch.device(cfg.device)
        self.scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp and self.device.type == "cuda")
        self.optimizer = torch.optim.AdamW(
            self.model.experts[self.domain].parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
        self.best = {"epoch": -1, "acc": 0.0}

    def _step_optimizer(self, loss):
        self.optimizer.zero_grad(set_to_none=True)
        if self.scaler.is_enabled():
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            self.optimizer.step()

    def train_one_epoch(self):
        self.model.train()
        loss_meter = AverageMeter()
        acc_meter = AverageMeter()

        for images, labels, _, _ in self.train_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=self.cfg.amp and self.device.type == "cuda"):
                logits, _, _, _ = self.model.forward_expert(images, self.domain)
                loss = classification_loss(logits, labels)

            self._step_optimizer(loss)
            batch_size = images.size(0)
            loss_meter.update(loss.item(), batch_size)
            acc_meter.update(accuracy(logits.detach(), labels), batch_size)

        return {"loss": loss_meter.avg, "acc": acc_meter.avg}

    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        loss_meter = AverageMeter()
        acc_meter = AverageMeter()

        for images, labels, _, _ in self.eval_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            logits, _, _, _ = self.model.forward_expert(images, self.domain)
            loss = classification_loss(logits, labels)
            batch_size = images.size(0)
            loss_meter.update(loss.item(), batch_size)
            acc_meter.update(accuracy(logits, labels), batch_size)

        return {"loss": loss_meter.avg, "acc": acc_meter.avg}

    def fit(self):
        best_path = self.run_dir / f"expert_{self.domain}_best.pt"
        self.logger.info("-" * 80)
        self.logger.info(f"Pretraining expert library entry: {self.domain}")
        self.logger.info("-" * 80)
        for epoch in range(1, self.cfg.expert_pretrain_epochs + 1):
            start = time.time()
            train_stats = self.train_one_epoch()
            eval_stats = self.evaluate()
            if eval_stats["acc"] > self.best["acc"]:
                self.best = {"epoch": epoch, "acc": eval_stats["acc"]}
                torch.save(self.model.experts[self.domain].state_dict(), best_path)
            elapsed = time.time() - start
            self.logger.info(
                "ExpertLib | domain=%s | epoch=%03d | time=%.1fs | train_acc=%.3f | eval_acc=%.3f | best=%.3f @ %d"
                % (
                    self.domain,
                    epoch,
                    elapsed,
                    train_stats["acc"],
                    eval_stats["acc"],
                    self.best["acc"],
                    self.best["epoch"],
                )
            )
        return {"best_path": str(best_path), **self.best}


class FusionTrainer:
    def __init__(self, cfg, model, loaders, logger, run_dir: str | Path):
        self.cfg = cfg
        self.model = model
        self.train_loader = loaders["train_loader"]
        self.source_eval_loader = loaders["source_eval_loader"]
        self.target_eval_loader = loaders["target_eval_loader"]
        self.logger = logger
        self.run_dir = Path(run_dir)
        self.device = torch.device(cfg.device)
        self.scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp and self.device.type == "cuda")
        self.optimizer = torch.optim.AdamW(
            self.model.fused_classifier.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
        self.best = {"epoch": -1, "source_acc": 0.0, "target_acc": 0.0}

    def _step_optimizer(self, loss):
        self.optimizer.zero_grad(set_to_none=True)
        if self.scaler.is_enabled():
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            self.optimizer.step()

    def train_one_epoch(self):
        self.model.train()
        loss_meter = AverageMeter()
        acc_meter = AverageMeter()

        for images, labels, _, _ in self.train_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=self.cfg.amp and self.device.type == "cuda"):
                logits, _ = self.model(images)
                loss = classification_loss(logits, labels)

            self._step_optimizer(loss)
            batch_size = images.size(0)
            loss_meter.update(loss.item(), batch_size)
            acc_meter.update(accuracy(logits.detach(), labels), batch_size)

        return {"loss": loss_meter.avg, "acc": acc_meter.avg}

    @torch.no_grad()
    def evaluate(self, loader, baseline: str | None = None):
        self.model.eval()
        loss_meter = AverageMeter()
        acc_meter = AverageMeter()

        for images, labels, _, _ in loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            if baseline == "source_prompt":
                logits = self.model.source_prompt_zeroshot_logits(images)
            elif baseline == "vanilla":
                logits = self.model.vanilla_zeroshot_logits(images)
            else:
                logits, _ = self.model(images)
            loss = classification_loss(logits, labels)
            batch_size = images.size(0)
            loss_meter.update(loss.item(), batch_size)
            acc_meter.update(accuracy(logits, labels), batch_size)

        return {"loss": loss_meter.avg, "acc": acc_meter.avg}

    def fit(self):
        self.logger.info("=" * 80)
        self.logger.info(f"Target domain: {self.cfg.target_domain}")
        self.logger.info(f"Source domains: {', '.join(self.cfg.source_domains)}")
        self.logger.info(f"Concept count: {len(self.cfg.concept_names)}")
        self.logger.info(f"Fusion epochs: {self.cfg.epochs}")
        self.logger.info(f"Batch size: {self.cfg.batch_size}")
        self.logger.info("=" * 80)

        vanilla_zero_shot_source = self.evaluate(self.source_eval_loader, baseline="vanilla")
        vanilla_zero_shot_target = self.evaluate(self.target_eval_loader, baseline="vanilla")
        source_prompt_zero_shot_source = self.evaluate(self.source_eval_loader, baseline="source_prompt")
        source_prompt_zero_shot_target = self.evaluate(self.target_eval_loader, baseline="source_prompt")
        self.logger.info(
            "Zero-shot vanilla | source_acc=%.3f | target_acc=%.3f"
            % (vanilla_zero_shot_source["acc"], vanilla_zero_shot_target["acc"])
        )
        self.logger.info(
            "Zero-shot source-prompt | source_acc=%.3f | target_acc=%.3f"
            % (source_prompt_zero_shot_source["acc"], source_prompt_zero_shot_target["acc"])
        )

        self.logger.info("=" * 80)
        self.logger.info("Stage 2 | Freeze source experts and train only the fusion head")
        self.logger.info("=" * 80)

        for epoch in range(1, self.cfg.epochs + 1):
            start = time.time()
            train_stats = self.train_one_epoch()
            source_stats = self.evaluate(self.source_eval_loader)
            target_stats = self.evaluate(self.target_eval_loader)

            if target_stats["acc"] > self.best["target_acc"]:
                self.best = {
                    "epoch": epoch,
                    "source_acc": source_stats["acc"],
                    "target_acc": target_stats["acc"],
                }
                torch.save(self.model.state_dict(), self.run_dir / "best.pt")

            torch.save(self.model.state_dict(), self.run_dir / "latest.pt")

            elapsed = time.time() - start
            self.logger.info(
                "Stage2 | epoch=%03d | time=%.1fs | train_acc=%.3f | source_acc=%.3f | target_acc=%.3f | cls=%.4f | best=%.3f @ %d"
                % (
                    epoch,
                    elapsed,
                    train_stats["acc"],
                    source_stats["acc"],
                    target_stats["acc"],
                    train_stats["loss"],
                    self.best["target_acc"],
                    self.best["epoch"],
                )
            )

        summary = {
            "best": self.best,
            "vanilla_zero_shot_source": vanilla_zero_shot_source,
            "vanilla_zero_shot_target": vanilla_zero_shot_target,
            "source_prompt_zero_shot_source": source_prompt_zero_shot_source,
            "source_prompt_zero_shot_target": source_prompt_zero_shot_target,
        }
        save_json(self.run_dir / "summary.json", summary)
        self.logger.info(f"Finished. Best target acc={self.best['target_acc']:.3f} @ epoch {self.best['epoch']}")
        return summary
