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

from residual_clip.clip_tools import build_domain_classifier_weights, build_vanilla_and_source_weights
from residual_clip.config import ExperimentConfig
from residual_clip.data import build_image_loaders
from residual_clip.datasets import get_dataset_spec
from residual_clip.io import cache_dir as build_cache_dir
from residual_clip.utils import ensure_dir, save_json, set_seed


@torch.no_grad()
def cache_split(model, loader, vanilla_weights, source_prompt_weights, device):
    features, labels, domains, paths = [], [], [], []
    clip_logits, source_prompt_logits = [], []
    for images, y, d, rel_paths in loader:
        images = images.to(device, non_blocking=True)
        image_features = model.encode_image(images).float()
        image_features = F.normalize(image_features, dim=-1)
        features.append(image_features.cpu())
        labels.append(y.long())
        domains.append(d.long())
        paths.extend(list(rel_paths))
        clip_logits.append((image_features @ vanilla_weights.T).cpu())
        source_prompt_logits.append((image_features @ source_prompt_weights.T).cpu())
    return {
        "features": torch.cat(features),
        "labels": torch.cat(labels),
        "domains": torch.cat(domains),
        "paths": paths,
        "clip_logits": torch.cat(clip_logits),
        "source_prompt_logits": torch.cat(source_prompt_logits),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=ExperimentConfig.dataset)
    parser.add_argument("--target_domain", default=ExperimentConfig.target_domain)
    parser.add_argument("--data_root", default=ExperimentConfig.data_root)
    parser.add_argument("--split_root", default=ExperimentConfig.split_root)
    parser.add_argument("--cache_root", default=ExperimentConfig.cache_root)
    parser.add_argument("--clip_type", default=ExperimentConfig.clip_type)
    parser.add_argument("--batch_size", type=int, default=ExperimentConfig.batch_size)
    parser.add_argument("--num_workers", type=int, default=ExperimentConfig.num_workers)
    parser.add_argument(
        "--prompt_bank",
        default="auto",
        help="Prompt bank for source_prompt logits. Use auto to read prompt_selection.json.",
    )
    parser.add_argument("--seed", type=int, default=ExperimentConfig.seed)
    parser.add_argument("--device", default=ExperimentConfig.device)
    args = parser.parse_args()
    set_seed(args.seed)
    spec = get_dataset_spec(args.dataset)
    if args.data_root == ExperimentConfig.data_root:
        args.data_root = spec.data_root
    if args.split_root == ExperimentConfig.split_root:
        args.split_root = spec.split_root

    targets = spec.domains if args.target_domain == "all" else [args.target_domain]
    device = torch.device(args.device)
    model, preprocess = clip.load(args.clip_type, device=device, jit=False)
    model.eval()

    for target_domain in targets:
        datasets, loaders, source_domains = build_image_loaders(
            args.data_root,
            args.split_root,
            target_domain,
            preprocess,
            args.batch_size,
            args.num_workers,
            spec.domains,
            spec.class_names,
        )
        class_names = datasets["source_train"].class_names
        run_dir = ensure_dir(build_cache_dir(args.cache_root, spec.name, target_domain, args.clip_type))
        prompt_selection = None
        selection_path = run_dir / "prompt_selection.json"
        if args.prompt_bank == "auto" and selection_path.exists():
            import json

            with selection_path.open("r", encoding="utf-8") as handle:
                prompt_selection = json.load(handle)
        vanilla_weights, source_prompt_weights = build_vanilla_and_source_weights(
            model,
            class_names,
            target_domain,
            device,
            spec,
            args.prompt_bank,
            prompt_selection,
        )
        domain_weights = build_domain_classifier_weights(model, class_names, device, spec)
        metadata = {
            "dataset": spec.name,
            "target_domain": target_domain,
            "source_domains": source_domains,
            "domains": spec.domains,
            "class_names": class_names,
            "clip_type": args.clip_type,
            "prompt_bank": args.prompt_bank if args.prompt_bank != "auto" or prompt_selection is None else prompt_selection["selected"],
            "prompt_selection": prompt_selection,
        }
        save_json(run_dir / "metadata.json", metadata)
        torch.save(
            {
                "vanilla": vanilla_weights.cpu(),
                "source_prompt": source_prompt_weights.cpu(),
                "domain": domain_weights.cpu(),
            },
            run_dir / "classifier_weights.pt",
        )
        for split_name, loader in loaders.items():
            payload = cache_split(model, loader, vanilla_weights, source_prompt_weights, device)
            torch.save(payload, run_dir / f"{split_name}.pt")
            print(f"{target_domain} {split_name}: {payload['features'].shape[0]} samples -> {run_dir / f'{split_name}.pt'}")


if __name__ == "__main__":
    main()
