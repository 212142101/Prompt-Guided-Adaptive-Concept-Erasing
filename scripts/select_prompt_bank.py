#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import clip
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from residual_clip.clip_tools import build_classifier_weights
from residual_clip.config import ExperimentConfig
from residual_clip.data import ImageSplit
from residual_clip.datasets import get_dataset_spec
from residual_clip.io import cache_dir as build_cache_dir
from residual_clip.prompt_selection import (
    PromptSelection,
    choose_prompt_bank,
    prompt_banks_for_target,
    source_heldout_domains,
    summarize_scores,
)
from residual_clip.utils import ensure_dir, save_json, set_seed


@torch.no_grad()
def eval_bank(model, loader, class_names, templates, device) -> float:
    weights = build_classifier_weights(model, class_names, templates, device)
    correct = 0.0
    total = 0
    for images, labels, _, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device)
        features = F.normalize(model.encode_image(images).float(), dim=-1)
        logits = features @ weights.T
        correct += logits.argmax(dim=-1).eq(labels).float().sum().item()
        total += labels.numel()
    return correct / max(total, 1) * 100.0


def select_for_target(args, model, preprocess, spec, target_domain: str, device: torch.device) -> PromptSelection:
    heldout_domains = source_heldout_domains(spec, target_domain)
    banks = prompt_banks_for_target(spec, target_domain)
    domain_scores = {name: [] for name in banks}
    class_names = spec.class_names
    if class_names is None:
        probe = ImageSplit(args.data_root, args.split_root, [heldout_domains[0]], spec.domains, "test", preprocess)
        class_names = probe.class_names

    for heldout in heldout_domains:
        dataset = ImageSplit(args.data_root, args.split_root, [heldout], spec.domains, "test", preprocess, class_names)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        for name, bank in banks.items():
            domain_scores[name].append(eval_bank(model, loader, class_names, bank.templates, device))

    scores = summarize_scores(domain_scores)
    selected = choose_prompt_bank(scores, args.prompt_selection_metric)
    return PromptSelection(
        selected=selected,
        scores=scores,
        source_domains=heldout_domains,
        metric=args.prompt_selection_metric,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=ExperimentConfig.dataset)
    parser.add_argument("--target_domain", default="all")
    parser.add_argument("--data_root", default="")
    parser.add_argument("--split_root", default="")
    parser.add_argument("--cache_root", default=ExperimentConfig.cache_root)
    parser.add_argument("--clip_type", default=ExperimentConfig.clip_type)
    parser.add_argument("--batch_size", type=int, default=ExperimentConfig.batch_size)
    parser.add_argument("--num_workers", type=int, default=ExperimentConfig.num_workers)
    parser.add_argument("--prompt_selection_metric", choices=["mean", "worst"], default="worst")
    parser.add_argument("--seed", type=int, default=ExperimentConfig.seed)
    parser.add_argument("--device", default=ExperimentConfig.device)
    args = parser.parse_args()

    set_seed(args.seed)
    spec = get_dataset_spec(args.dataset)
    args.data_root = args.data_root or spec.data_root
    args.split_root = args.split_root or spec.split_root
    targets = spec.domains if args.target_domain == "all" else [args.target_domain]

    device = torch.device(args.device)
    model, preprocess = clip.load(args.clip_type, device=device, jit=False)
    model.eval()

    for target_domain in targets:
        selection = select_for_target(args, model, preprocess, spec, target_domain, device)
        run_dir = ensure_dir(build_cache_dir(args.cache_root, spec.name, target_domain, args.clip_type))
        save_json(run_dir / "prompt_selection.json", selection.to_json())
        score = selection.scores[selection.selected]
        print(
            f"{spec.name} {target_domain}: selected={selection.selected} "
            f"{selection.metric}={score[selection.metric]:.3f} mean={score['mean']:.3f} worst={score['worst']:.3f}"
        )


if __name__ == "__main__":
    main()
