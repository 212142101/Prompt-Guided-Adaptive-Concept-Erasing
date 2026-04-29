from __future__ import annotations

import time
from pathlib import Path

import torch

from .losses import (
    adaptive_erasing_loss,
    classification_loss,
    prompt_entropy_loss,
    sparsity_loss,
    stability_loss,
)
from .utils import AverageMeter, accuracy, save_json


class Trainer:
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
            self.model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )

        self.best = {
            "epoch": -1,
            "source_acc": 0.0,
            "target_acc": 0.0,
        }
        self.source_domain_ids = torch.tensor(self.model.source_domain_ids, device=self.device, dtype=torch.long)

    def _step_losses(self, logits, labels, domain_ids, aux):
        # Main loss = fused classification + expert-domain supervision + routing regularizers.
        # 主损失 = 融合分类 + expert 域监督 + 路由正则项。
        cls = classification_loss(logits, labels)
        expert_cls = logits.new_tensor(0.0)
        active_expert_count = 0
        for expert_idx, source_domain_id in enumerate(self.source_domain_ids):
            mask = domain_ids == source_domain_id
            if mask.any():
                expert_cls = expert_cls + classification_loss(aux["expert_logits"][mask, expert_idx], labels[mask])
                active_expert_count += 1
        if active_expert_count > 0:
            expert_cls = expert_cls / active_expert_count
        erase = adaptive_erasing_loss(aux["raw_concepts"], aux["erase_mask"])
        entropy = prompt_entropy_loss(aux["prompt_weights"])
        sparse = sparsity_loss(aux["erase_mask"])
        stable = stability_loss(aux["raw_concepts"], aux["gated_concepts"], aux["erase_mask"])
        total = (
            cls
            + self.cfg.alpha * expert_cls
            + self.cfg.beta * entropy
            + self.cfg.gamma * sparse
            + self.cfg.delta * stable
            + 0.0 * erase
        )
        return total, {
            "cls_loss": cls.item(),
            "expert_cls_loss": expert_cls.item(),
            "erase_loss": erase.item(),
            "entropy_loss": entropy.item(),
            "sparse_loss": sparse.item(),
            "stability_loss": stable.item(),
        }

    def train_one_epoch(self, epoch: int):
        self.model.train()
        loss_meter = AverageMeter()
        acc_meter = AverageMeter()
        last_parts = {}

        for images, labels, domain_ids, _ in self.train_loader:
            # Each batch contains image, class label, domain id, and path.
            # 每个 batch 包含图像、类别标签、域编号和路径。
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            domain_ids = domain_ids.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=self.cfg.amp and self.device.type == "cuda"):
                logits, aux = self.model(images)
                loss, parts = self._step_losses(logits, labels, domain_ids, aux)

            if self.scaler.is_enabled():
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            batch_size = images.size(0)
            loss_meter.update(loss.item(), batch_size)
            acc_meter.update(accuracy(logits.detach(), labels), batch_size)
            last_parts = parts

        return {
            "train_loss": loss_meter.avg,
            "train_acc": acc_meter.avg,
            **last_parts,
        }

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

        return {
            "loss": loss_meter.avg,
            "acc": acc_meter.avg,
        }

    def fit(self):
        # Log the global experiment setup first.
        # 先记录全局实验配置。
        self.logger.info("=" * 80)
        self.logger.info(f"Target domain: {self.cfg.target_domain}")
        self.logger.info(f"Source domains: {', '.join(self.cfg.source_domains)}")
        self.logger.info(f"Concept count: {len(self.cfg.concept_names)}")
        self.logger.info(f"Epochs: {self.cfg.epochs}")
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

        for epoch in range(1, self.cfg.epochs + 1):
            start = time.time()
            train_stats = self.train_one_epoch(epoch)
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
                "Epoch %03d | time=%.1fs | train_acc=%.3f | source_acc=%.3f | target_acc=%.3f | "
                "cls=%.4f | expert_cls=%.4f | entropy=%.4f | sparse=%.4f | stable=%.4f | best=%.3f @ %d"
                % (
                    epoch,
                    elapsed,
                    train_stats["train_acc"],
                    source_stats["acc"],
                    target_stats["acc"],
                    train_stats["cls_loss"],
                    train_stats["expert_cls_loss"],
                    train_stats["entropy_loss"],
                    train_stats["sparse_loss"],
                    train_stats["stability_loss"],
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
