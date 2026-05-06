#!/usr/bin/env python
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
from residual_clip.io import load_classifier_weights, load_feature_cache, run_dir as build_run_dir
from residual_clip.model import TextFeatureResidualPromptDG
from residual_clip.prompts import PACS_DOMAINS
from residual_clip.training import evaluate, train_epoch
from residual_clip.utils import ensure_dir, save_json, set_seed, setup_logger


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_domain", default=ExperimentConfig.target_domain, choices=PACS_DOMAINS)
    parser.add_argument("--cache_root", default=ExperimentConfig.cache_root)
    parser.add_argument("--output_root", default=ExperimentConfig.output_root)
    parser.add_argument("--clip_type", default=ExperimentConfig.clip_type)
    parser.add_argument("--train_batch_size", type=int, default=ExperimentConfig.train_batch_size)
    parser.add_argument("--epochs", type=int, default=ExperimentConfig.epochs)
    parser.add_argument("--lr", type=float, default=ExperimentConfig.lr)
    parser.add_argument("--weight_decay", type=float, default=ExperimentConfig.weight_decay)
    parser.add_argument("--hidden_dim", type=int, default=ExperimentConfig.hidden_dim)
    parser.add_argument("--kl_weight", type=float, default=ExperimentConfig.kl_weight)
    parser.add_argument("--delta_l2_weight", type=float, default=ExperimentConfig.delta_l2_weight)
    parser.add_argument("--gate_l1_weight", type=float, default=0.02)
    parser.add_argument("--gate_clip_correct_weight", type=float, default=ExperimentConfig.gate_clip_correct_weight)
    parser.add_argument("--domain_loss_weight", type=float, default=ExperimentConfig.domain_loss_weight)
    parser.add_argument("--prompt_l2_weight", type=float, default=ExperimentConfig.prompt_l2_weight)
    parser.add_argument("--gate_bias_init", type=float, default=ExperimentConfig.gate_bias_init)
    parser.add_argument("--gate_max", type=float, default=ExperimentConfig.gate_max)
    parser.add_argument("--early_stop_patience", type=int, default=3)
    parser.add_argument("--early_stop_min_delta", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=ExperimentConfig.seed)
    parser.add_argument("--device", default=ExperimentConfig.device)
    args = parser.parse_args()
    cfg_keys = {field.name for field in fields(ExperimentConfig)}
    cfg_values = {key: value for key, value in vars(args).items() if key in cfg_keys}
    cfg = ExperimentConfig(**{**asdict(ExperimentConfig()), **cfg_values})
    set_seed(cfg.seed)
    device = torch.device(cfg.device)

    _, metadata, payloads = load_feature_cache(cfg.cache_root, cfg.dataset, cfg.target_domain, cfg.clip_type)
    weights = load_classifier_weights(cfg.cache_root, cfg.dataset, cfg.target_domain, cfg.clip_type)
    train_loader = build_feature_loader(payloads["source_train"], cfg.train_batch_size, shuffle=True)
    source_loader = build_feature_loader(payloads["source_eval"], cfg.train_batch_size, shuffle=False)
    target_loader = build_feature_loader(payloads["target_eval"], cfg.train_batch_size, shuffle=False)

    source_domain_ids = [PACS_DOMAINS.index(domain) for domain in metadata["source_domains"]]
    model = TextFeatureResidualPromptDG(
        vanilla_text_features=weights["vanilla"],
        domain_text_features=weights["domain"],
        source_domain_ids=source_domain_ids,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        gate_bias_init=cfg.gate_bias_init,
        gate_max=cfg.gate_max,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    run_dir = ensure_dir(build_run_dir(cfg.output_root, cfg.dataset, cfg.target_domain, cfg.clip_type, tag="text_residual"))
    logger = setup_logger(run_dir / "train.log")
    save_json(run_dir / "config.json", {**asdict(cfg), "metadata": metadata})

    best = {"epoch": -1, "target_residual": 0.0}
    stale_epochs = 0
    for epoch in range(1, cfg.epochs + 1):
        train_stats = train_epoch(model, train_loader, optimizer, cfg, device)
        source_stats = evaluate(model, source_loader, device)
        target_stats = evaluate(model, target_loader, device)
        if target_stats["residual"] > best["target_residual"] + args.early_stop_min_delta:
            best = {"epoch": epoch, "target_residual": target_stats["residual"]}
            stale_epochs = 0
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            stale_epochs += 1
        torch.save(model.state_dict(), run_dir / "latest.pt")
        logger.info(
            "epoch=%03d train_acc=%.3f loss=%.4f gate=%.4f | "
            "source clip=%.3f residual=%.3f route=%.3f | "
            "target clip=%.3f source_prompt=%.3f residual=%.3f gate=%.4f route=%.3f | best=%.3f @ %d",
            epoch,
            train_stats["acc"],
            train_stats["loss"],
            train_stats["gate"],
            source_stats["clip"],
            source_stats["residual"],
            source_stats["route"],
            target_stats["clip"],
            target_stats["source_prompt"],
            target_stats["residual"],
            target_stats["gate"],
            target_stats["route"],
            best["target_residual"],
            best["epoch"],
        )
        if args.early_stop_patience > 0 and stale_epochs >= args.early_stop_patience:
            logger.info(
                "early stop at epoch=%03d because target_residual did not improve by %.3f for %d epochs",
                epoch,
                args.early_stop_min_delta,
                args.early_stop_patience,
            )
            break

    save_json(run_dir / "summary.json", {"best": best, "final_source": source_stats, "final_target": target_stats})


if __name__ == "__main__":
    main()
