#!/usr/bin/env python
"""Unified training script for all residual DG model variants.

Replaces: train_residual_prompt_dg.py, train_expert_residual_prompt_dg.py,
          train_text_residual_prompt_dg.py

Usage:
    python scripts/train_dg.py --target_domain sketch --model_type expert
    python scripts/train_dg.py --target_domain sketch --model_type residual --num_layers 3
    python scripts/train_dg.py --target_domain sketch --model_type text --coral_weight 0.01
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, fields
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from residual_clip.config import ExperimentConfig
from residual_clip.data import build_feature_loader
from residual_clip.datasets import get_dataset_spec
from residual_clip.io import load_classifier_weights, load_feature_cache, run_dir as build_run_dir
from residual_clip.model import ExpertResidualPromptDG, ResidualPromptDG, TextFeatureResidualPromptDG
from residual_clip.prompts import PACS_DOMAINS
from residual_clip.training import evaluate, train_epoch
from residual_clip.utils import ensure_dir, save_json, set_seed, setup_logger


MODEL_REGISTRY = {
    "residual": ResidualPromptDG,
    "expert": ExpertResidualPromptDG,
    "text": TextFeatureResidualPromptDG,
}


def default_lr_for_model_type(model_type: str) -> float:
    return ExperimentConfig.lr


def build_model(cfg: ExperimentConfig, metadata: dict, payload: dict, device: torch.device):
    feature_dim = payload["features"].shape[1]
    num_classes = len(metadata["class_names"])
    source_domains = metadata["source_domains"]
    domains = metadata.get("domains", PACS_DOMAINS)
    source_domain_ids = [domains.index(d) for d in source_domains]
    expert_gate_max = cfg.gate_max if cfg.model_type == "residual" else max(cfg.gate_max, 0.5)

    if cfg.model_type == "residual":
        model = ResidualPromptDG(
            feature_dim=feature_dim,
            num_classes=num_classes,
            num_domains=len(domains),
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
            num_layers=cfg.num_layers,
            gate_bias_init=cfg.gate_bias_init,
            gate_max=expert_gate_max,
        )
    elif cfg.model_type == "expert":
        model = ExpertResidualPromptDG(
            feature_dim=feature_dim,
            num_classes=num_classes,
            num_domains=len(domains),
            source_domain_ids=source_domain_ids,
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
            gate_bias_init=cfg.gate_bias_init,
            gate_max=expert_gate_max,
            num_layers=cfg.num_layers,
        )
    elif cfg.model_type == "text":
        weights = load_classifier_weights(cfg.cache_root, cfg.dataset, cfg.target_domain, cfg.clip_type)
        model = TextFeatureResidualPromptDG(
            vanilla_text_features=weights["vanilla"],
            domain_text_features=weights["domain"],
            source_domain_ids=source_domain_ids,
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
            gate_bias_init=cfg.gate_bias_init,
            gate_max=expert_gate_max,
            num_layers=cfg.num_layers,
        )
    else:
        raise ValueError(f"Unknown model_type: {cfg.model_type}. Choose from {list(MODEL_REGISTRY)}")

    return model.to(device)


def main():
    parser = argparse.ArgumentParser(description="Unified residual DG training")
    # Dataset
    parser.add_argument("--dataset", default=ExperimentConfig.dataset)
    parser.add_argument("--target_domain", default=ExperimentConfig.target_domain)
    parser.add_argument("--cache_root", default=ExperimentConfig.cache_root)
    parser.add_argument("--output_root", default=ExperimentConfig.output_root)
    parser.add_argument("--clip_type", default=ExperimentConfig.clip_type)

    # Training
    parser.add_argument("--train_batch_size", type=int, default=ExperimentConfig.train_batch_size)
    parser.add_argument("--epochs", type=int, default=ExperimentConfig.epochs)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=ExperimentConfig.weight_decay)
    parser.add_argument("--lr_scheduler", default=ExperimentConfig.lr_scheduler, choices=["none", "cosine", "step"])
    parser.add_argument("--warmup_epochs", type=int, default=ExperimentConfig.warmup_epochs)
    parser.add_argument("--early_stop_patience", type=int, default=0)
    parser.add_argument("--early_stop_min_delta", type=float, default=0.0)

    # Model
    parser.add_argument("--model_type", default=ExperimentConfig.model_type, choices=list(MODEL_REGISTRY))
    parser.add_argument("--hidden_dim", type=int, default=ExperimentConfig.hidden_dim)
    parser.add_argument("--num_layers", type=int, default=ExperimentConfig.num_layers)
    parser.add_argument("--dropout", type=float, default=ExperimentConfig.dropout)
    parser.add_argument("--gate_bias_init", type=float, default=ExperimentConfig.gate_bias_init)
    parser.add_argument("--gate_max", type=float, default=ExperimentConfig.gate_max)

    # Loss
    parser.add_argument("--kl_weight", type=float, default=ExperimentConfig.kl_weight)
    parser.add_argument("--delta_l2_weight", type=float, default=ExperimentConfig.delta_l2_weight)
    parser.add_argument("--gate_l1_weight", type=float, default=ExperimentConfig.gate_l1_weight)
    parser.add_argument("--gate_clip_correct_weight", type=float, default=ExperimentConfig.gate_clip_correct_weight)
    parser.add_argument("--domain_loss_weight", type=float, default=ExperimentConfig.domain_loss_weight)
    parser.add_argument("--prompt_l2_weight", type=float, default=ExperimentConfig.prompt_l2_weight)
    parser.add_argument("--coral_weight", type=float, default=ExperimentConfig.coral_weight)

    # Misc
    parser.add_argument("--seed", type=int, default=ExperimentConfig.seed)
    parser.add_argument("--device", default=ExperimentConfig.device)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    args.dataset = get_dataset_spec(args.dataset).name
    if args.lr is None:
        args.lr = default_lr_for_model_type(args.model_type)

    cfg_keys = {field.name for field in fields(ExperimentConfig)}
    cfg_values = {key: value for key, value in vars(args).items() if key in cfg_keys}
    cfg = ExperimentConfig(**{**asdict(ExperimentConfig()), **cfg_values})
    set_seed(cfg.seed)
    device = torch.device(cfg.device)

    # Load cached features
    _, metadata, payloads = load_feature_cache(cfg.cache_root, cfg.dataset, cfg.target_domain, cfg.clip_type)
    pin_memory = device.type == "cuda"
    train_loader = build_feature_loader(payloads["source_train"], cfg.train_batch_size, shuffle=True, pin_memory=pin_memory)
    source_loader = build_feature_loader(payloads["source_eval"], cfg.train_batch_size, shuffle=False, pin_memory=pin_memory)
    target_loader = build_feature_loader(payloads["target_eval"], cfg.train_batch_size, shuffle=False, pin_memory=pin_memory)

    # Build model
    model = build_model(cfg, metadata, payloads["source_train"], device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    # Learning rate scheduler
    if cfg.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    elif cfg.lr_scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.lr_step_size, gamma=cfg.lr_gamma)
    else:
        scheduler = None

    # Warmup
    if cfg.warmup_epochs > 0:
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, total_iters=cfg.warmup_epochs
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_scheduler, scheduler], milestones=[cfg.warmup_epochs]
        )

    # Setup logging
    run_dir = ensure_dir(build_run_dir(cfg.output_root, cfg.dataset, cfg.target_domain, cfg.clip_type, tag=cfg.tag))
    logger = setup_logger(run_dir / "train.log")
    save_json(run_dir / "config.json", {**asdict(cfg), "residual_anchor": "source_prompt", "metadata": metadata})
    logger.info(f"Model: {cfg.model_type}, target: {cfg.target_domain}, device: {device}")
    logger.info(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    # Training loop
    best = {"epoch": -1, "target_residual": 0.0}
    stale_epochs = 0
    for epoch in range(1, cfg.epochs + 1):
        train_stats = train_epoch(model, train_loader, optimizer, cfg, device)
        source_stats = evaluate(model, source_loader, device)
        target_stats = evaluate(model, target_loader, device)

        if scheduler is not None:
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]
        else:
            current_lr = cfg.lr

        if target_stats["residual"] > best["target_residual"] + args.early_stop_min_delta:
            best = {"epoch": epoch, "target_residual": target_stats["residual"]}
            stale_epochs = 0
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            stale_epochs += 1
        torch.save(model.state_dict(), run_dir / "latest.pt")

        logger.info(
            "epoch=%03d lr=%.6f train_acc=%.3f loss=%.4f gate=%.4f | "
            "source clip=%.3f residual=%.3f | "
            "target clip=%.3f source_prompt=%.3f residual=%.3f gate=%.4f | best=%.3f @ %d",
            epoch,
            current_lr,
            train_stats["acc"],
            train_stats["loss"],
            train_stats["gate"],
            source_stats["clip"],
            source_stats["residual"],
            target_stats["clip"],
            target_stats["source_prompt"],
            target_stats["residual"],
            target_stats["gate"],
            best["target_residual"],
            best["epoch"],
        )
        if args.early_stop_patience > 0 and stale_epochs >= args.early_stop_patience:
            logger.info("early stop at epoch=%03d", epoch)
            break

    summary = {
        "best": best,
        "final_source": source_stats,
        "final_target": target_stats,
    }
    save_json(run_dir / "summary.json", summary)
    logger.info(f"Done. Best target residual: {best['target_residual']:.3f} @ epoch {best['epoch']}")


if __name__ == "__main__":
    main()
