from __future__ import annotations

import json
from pathlib import Path

import torch


def cache_dir(cache_root: str | Path, dataset: str, target_domain: str, clip_type: str) -> Path:
    return Path(cache_root) / f"{dataset}_{target_domain}_{clip_type.replace('/', '-')}"


def run_dir(output_root: str | Path, dataset: str, target_domain: str, clip_type: str, tag: str = "residual") -> Path:
    return Path(output_root) / f"{dataset}_{target_domain}_{clip_type.replace('/', '-')}_{tag}"


def load_metadata(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_feature_cache(cache_root: str | Path, dataset: str, target_domain: str, clip_type: str):
    root = cache_dir(cache_root, dataset, target_domain, clip_type)
    metadata = load_metadata(root / "metadata.json")
    payloads = {
        "source_train": torch.load(root / "source_train.pt", map_location="cpu"),
        "source_eval": torch.load(root / "source_eval.pt", map_location="cpu"),
        "target_eval": torch.load(root / "target_eval.pt", map_location="cpu"),
    }
    return root, metadata, payloads


def load_classifier_weights(cache_root: str | Path, dataset: str, target_domain: str, clip_type: str):
    root = cache_dir(cache_root, dataset, target_domain, clip_type)
    return torch.load(root / "classifier_weights.pt", map_location="cpu")


def load_target_cache(cache_root: str | Path, dataset: str, target_domain: str, clip_type: str):
    root = cache_dir(cache_root, dataset, target_domain, clip_type)
    metadata = load_metadata(root / "metadata.json")
    payload = torch.load(root / "target_eval.pt", map_location="cpu")
    return root, metadata, payload
