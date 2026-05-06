#!/usr/bin/env python
"""Unified evaluation script for all residual DG model variants.

Replaces: eval_residual_prompt_dg.py, eval_expert_residual_prompt_dg.py,
          eval_text_residual_prompt_dg.py

Usage:
    python scripts/eval_dg.py --target_domain sketch --model_type expert
    python scripts/eval_dg.py --target_domain sketch --model_type residual --checkpoint /path/to/best.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from residual_clip.config import ExperimentConfig
from residual_clip.data import build_feature_loader
from residual_clip.io import load_classifier_weights, load_target_cache, run_dir as build_run_dir
from residual_clip.model import ExpertResidualPromptDG, ResidualPromptDG, TextFeatureResidualPromptDG
from residual_clip.prompts import PACS_DOMAINS
from residual_clip.training import collect_predictions
from residual_clip.utils import accuracy_from_logits


MODEL_REGISTRY = {
    "residual": ResidualPromptDG,
    "expert": ExpertResidualPromptDG,
    "text": TextFeatureResidualPromptDG,
}


def build_model(cfg, metadata, payload, device):
    feature_dim = payload["features"].shape[1]
    num_classes = len(metadata["class_names"])
    source_domains = metadata["source_domains"]
    source_domain_ids = [PACS_DOMAINS.index(d) for d in source_domains]

    if cfg.model_type == "residual":
        model = ResidualPromptDG(
            feature_dim=feature_dim,
            num_classes=num_classes,
            num_domains=len(PACS_DOMAINS),
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
            num_layers=cfg.num_layers,
            gate_bias_init=cfg.gate_bias_init,
            gate_max=cfg.gate_max,
        )
    elif cfg.model_type == "expert":
        model = ExpertResidualPromptDG(
            feature_dim=feature_dim,
            num_classes=num_classes,
            num_domains=len(PACS_DOMAINS),
            source_domain_ids=source_domain_ids,
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
            gate_bias_init=cfg.gate_bias_init,
            gate_max=cfg.gate_max,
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
            gate_max=cfg.gate_max,
            num_layers=cfg.num_layers,
        )
    else:
        raise ValueError(f"Unknown model_type: {cfg.model_type}")
    return model.to(device)


def print_acc(name: str, preds: torch.Tensor, labels: torch.Tensor):
    correct = int((preds == labels).sum().item())
    total = int(labels.numel())
    print(f"  {name:30s}: {correct / total * 100:.3f}% ({correct}/{total})")
    return preds == labels


def main():
    parser = argparse.ArgumentParser(description="Unified residual DG evaluation")
    parser.add_argument("--target_domain", default=ExperimentConfig.target_domain, choices=PACS_DOMAINS)
    parser.add_argument("--cache_root", default=ExperimentConfig.cache_root)
    parser.add_argument("--output_root", default=ExperimentConfig.output_root)
    parser.add_argument("--clip_type", default=ExperimentConfig.clip_type)
    parser.add_argument("--model_type", default=ExperimentConfig.model_type, choices=list(MODEL_REGISTRY))
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--batch_size", type=int, default=ExperimentConfig.train_batch_size)
    parser.add_argument("--hidden_dim", type=int, default=ExperimentConfig.hidden_dim)
    parser.add_argument("--num_layers", type=int, default=ExperimentConfig.num_layers)
    parser.add_argument("--dropout", type=float, default=ExperimentConfig.dropout)
    parser.add_argument("--gate_bias_init", type=float, default=ExperimentConfig.gate_bias_init)
    parser.add_argument("--gate_max", type=float, default=ExperimentConfig.gate_max)
    parser.add_argument("--device", default=ExperimentConfig.device)
    args = parser.parse_args()

    # Build config from args
    cfg = ExperimentConfig(**{
        k: v for k, v in vars(args).items()
        if k in ExperimentConfig.__dataclass_fields__
    })

    _, metadata, payload = load_target_cache(cfg.cache_root, cfg.dataset, cfg.target_domain, cfg.clip_type)
    loader = build_feature_loader(payload, args.batch_size, shuffle=False)
    device = torch.device(args.device)

    model = build_model(cfg, metadata, payload, device)
    ckpt = Path(args.checkpoint) if args.checkpoint else (
        build_run_dir(args.output_root, cfg.dataset, cfg.target_domain, cfg.clip_type, tag=cfg.model_type) / "best.pt"
    )
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=device))
        print(f"Loaded checkpoint: {ckpt}")
    else:
        print(f"Warning: checkpoint not found at {ckpt}, using untrained model")

    preds = collect_predictions(model, loader, device)
    labels = preds["labels"]

    print(f"\n{'='*60}")
    print(f"  Evaluation: {cfg.model_type} on {cfg.target_domain}")
    print(f"{'='*60}")
    clip_ok = print_acc("Vanilla CLIP", preds["clip"], labels)
    source_ok = print_acc("Source-prompt CLIP", preds["source_prompt"], labels)
    residual_ok = print_acc(f"Residual model ({cfg.model_type})", preds["residual"], labels)

    # Oracle diagnostics
    clip_res_oracle = clip_ok | residual_ok
    three_oracle = clip_ok | source_ok | residual_ok
    total = int(labels.numel())
    print(f"\n  Oracle diagnostics:")
    print_acc("CLIP or residual", clip_res_oracle, torch.ones_like(labels))
    print_acc("CLIP or source-prompt or residual", three_oracle, torch.ones_like(labels))
    print(f"  Residual-only correct beyond vanilla CLIP: {int((residual_ok & ~clip_ok).sum())}")
    print(f"  Vanilla CLIP-only correct beyond residual: {int((clip_ok & ~residual_ok).sum())}")
    print(f"  All three wrong: {int((~three_oracle).sum())}")
    print(f"  Mean gate: {preds['gate'].mean().item():.4f}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
