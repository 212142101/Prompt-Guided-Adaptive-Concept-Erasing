#!/usr/bin/env python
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
from residual_clip.model import TextFeatureResidualPromptDG
from residual_clip.prompts import PACS_DOMAINS
from residual_clip.training import collect_predictions


def print_acc(name: str, preds: torch.Tensor, labels: torch.Tensor):
    correct = int((preds == labels).sum().item())
    total = int(labels.numel())
    print(f"{name}: {correct / total * 100:.3f}% ({correct}/{total})")
    return preds == labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_domain", default=ExperimentConfig.target_domain, choices=PACS_DOMAINS)
    parser.add_argument("--cache_root", default=ExperimentConfig.cache_root)
    parser.add_argument("--output_root", default=ExperimentConfig.output_root)
    parser.add_argument("--clip_type", default=ExperimentConfig.clip_type)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--batch_size", type=int, default=ExperimentConfig.train_batch_size)
    parser.add_argument("--hidden_dim", type=int, default=ExperimentConfig.hidden_dim)
    parser.add_argument("--gate_max", type=float, default=ExperimentConfig.gate_max)
    parser.add_argument("--device", default=ExperimentConfig.device)
    args = parser.parse_args()

    _, metadata, payload = load_target_cache(args.cache_root, ExperimentConfig.dataset, args.target_domain, args.clip_type)
    weights = load_classifier_weights(args.cache_root, ExperimentConfig.dataset, args.target_domain, args.clip_type)
    loader = build_feature_loader(payload, args.batch_size, shuffle=False)
    source_domain_ids = [PACS_DOMAINS.index(domain) for domain in metadata["source_domains"]]
    device = torch.device(args.device)
    model = TextFeatureResidualPromptDG(
        vanilla_text_features=weights["vanilla"],
        domain_text_features=weights["domain"],
        source_domain_ids=source_domain_ids,
        hidden_dim=args.hidden_dim,
        gate_max=args.gate_max,
    ).to(device)
    ckpt = Path(args.checkpoint) if args.checkpoint else (
        build_run_dir(args.output_root, ExperimentConfig.dataset, args.target_domain, args.clip_type, tag="text_residual") / "best.pt"
    )
    model.load_state_dict(torch.load(ckpt, map_location=device))
    preds = collect_predictions(model, loader, device)
    labels = preds["labels"]

    print(f"target_domain={args.target_domain}")
    print(f"checkpoint={ckpt}")
    clip_ok = print_acc("Vanilla CLIP", preds["clip"], labels)
    source_ok = print_acc("Source-prompt CLIP", preds["source_prompt"], labels)
    residual_ok = print_acc("Text-feature residual model", preds["residual"], labels)
    clip_res_oracle = clip_ok | residual_ok
    three_oracle = clip_ok | source_ok | residual_ok
    total = int(labels.numel())
    print("\nOracle diagnostics")
    print(f"CLIP or text residual: {int(clip_res_oracle.sum()) / total * 100:.3f}% ({int(clip_res_oracle.sum())}/{total})")
    print(f"CLIP or source-prompt or text residual: {int(three_oracle.sum()) / total * 100:.3f}% ({int(three_oracle.sum())}/{total})")
    print(f"Text-residual-only correct beyond vanilla CLIP: {int((residual_ok & ~clip_ok).sum())}")
    print(f"Vanilla CLIP-only correct beyond text residual: {int((clip_ok & ~residual_ok).sum())}")
    print(f"All three wrong: {int((~three_oracle).sum())}")
    print(f"Mean gate: {preds['gate'].mean().item():.4f}")


if __name__ == "__main__":
    main()
