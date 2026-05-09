#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import clip
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from residual_clip.clip_tools import build_classifier_weights
from residual_clip.config import ExperimentConfig
from residual_clip.data import build_image_loaders
from residual_clip.datasets import get_dataset_spec
from residual_clip.prompt_selection import prompt_banks_for_target
from residual_clip.utils import accuracy_from_logits, set_seed


@torch.no_grad()
def eval_templates(model, loader, class_names, templates, device):
    weights = build_classifier_weights(model, class_names, templates, device)
    total = 0
    correct = 0.0
    for images, labels, _, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device)
        features = F.normalize(model.encode_image(images).float(), dim=-1)
        logits = features @ weights.T
        batch_size = labels.numel()
        total += batch_size
        correct += accuracy_from_logits(logits, labels) * batch_size
    return correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="VLCS")
    parser.add_argument("--target_domain", default="all")
    parser.add_argument("--data_root", default="")
    parser.add_argument("--split_root", default="")
    parser.add_argument("--clip_type", default=ExperimentConfig.clip_type)
    parser.add_argument("--batch_size", type=int, default=ExperimentConfig.batch_size)
    parser.add_argument("--num_workers", type=int, default=ExperimentConfig.num_workers)
    parser.add_argument("--seed", type=int, default=ExperimentConfig.seed)
    parser.add_argument("--device", default=ExperimentConfig.device)
    args = parser.parse_args()

    set_seed(args.seed)
    spec = get_dataset_spec(args.dataset)
    data_root = args.data_root or spec.data_root
    split_root = args.split_root or spec.split_root
    targets = spec.domains if args.target_domain == "all" else [args.target_domain]

    device = torch.device(args.device)
    model, preprocess = clip.load(args.clip_type, device=device, jit=False)
    model.eval()

    print("target\tvanilla\tvanilla_ensemble\tgeneral_plus_source\tvanilla_plus_source\tsource_only\tdomain_oracle_prompt")
    for target_domain in targets:
        datasets, loaders, _ = build_image_loaders(
            data_root,
            split_root,
            target_domain,
            preprocess,
            args.batch_size,
            args.num_workers,
            spec.domains,
            spec.class_names,
        )
        class_names = datasets["target_eval"].class_names
        target_loader = loaders["target_eval"]
        banks = prompt_banks_for_target(spec, target_domain)
        general_templates = spec.general_templates or []
        domain_templates = spec.domain_templates[target_domain]
        scores = {
            name: eval_templates(model, target_loader, class_names, bank.templates, device)
            for name, bank in banks.items()
        }
        scores.update({
            "domain_oracle_prompt": eval_templates(model, target_loader, class_names, general_templates + domain_templates, device),
        })
        print(
            f"{target_domain}\t"
            f"{scores['vanilla']:.3f}\t"
            f"{scores['vanilla_ensemble']:.3f}\t"
            f"{scores['general_plus_source']:.3f}\t"
            f"{scores['vanilla_plus_source']:.3f}\t"
            f"{scores['source_only']:.3f}\t"
            f"{scores['domain_oracle_prompt']:.3f}"
        )


if __name__ == "__main__":
    main()
