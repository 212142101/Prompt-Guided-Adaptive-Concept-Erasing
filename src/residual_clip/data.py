from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision.datasets import ImageFolder

@dataclass
class ImageSplitSample:
    rel_path: str
    label: int
    domain: str


def read_split_file(split_root: str | Path, domain: str, split: str) -> list[tuple[str, int]]:
    split_file = Path(split_root) / f"{domain}_{split}_kfold.txt"
    items: list[tuple[str, int]] = []
    with split_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rel_path, label = line.split()
            items.append((rel_path, int(label) - 1))
    return items


class ImageSplit(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        split_root: str | Path,
        domains: Iterable[str],
        all_domains: Iterable[str],
        split: str,
        preprocess,
        class_names: list[str] | None = None,
    ):
        self.data_root = Path(data_root)
        self.split_root = Path(split_root)
        self.domains = list(domains)
        self.split = split
        self.preprocess = preprocess
        self.class_names = class_names or ImageFolder(self.data_root / self.domains[0]).classes
        self.domain2id = {domain: idx for idx, domain in enumerate(all_domains)}
        self.samples: list[ImageSplitSample] = []
        for domain in self.domains:
            for rel_path, label in read_split_file(self.split_root, domain, split):
                self.samples.append(ImageSplitSample(rel_path=rel_path, label=label, domain=domain))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        image = Image.open(self.data_root / sample.rel_path).convert("RGB")
        return (
            self.preprocess(image),
            sample.label,
            self.domain2id[sample.domain],
            sample.rel_path,
        )


def build_image_loaders(
    data_root,
    split_root,
    target_domain,
    preprocess,
    batch_size,
    num_workers,
    domains,
    class_names: list[str] | None = None,
):
    source_domains = [domain for domain in domains if domain != target_domain]
    datasets = {
        "source_train": ImageSplit(data_root, split_root, source_domains, domains, "train", preprocess, class_names),
        "source_eval": ImageSplit(data_root, split_root, source_domains, domains, "test", preprocess, class_names),
        "target_eval": ImageSplit(data_root, split_root, [target_domain], domains, "test", preprocess, class_names),
    }
    loaders = {
        name: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )
        for name, dataset in datasets.items()
    }
    return datasets, loaders, source_domains


class FeatureDataset(Dataset):
    def __init__(self, payload: dict):
        self.features = payload["features"].float()
        self.labels = payload["labels"].long()
        self.domains = payload["domains"].long()
        self.clip_logits = payload["clip_logits"].float()
        self.source_prompt_logits = payload["source_prompt_logits"].float()

    def __len__(self) -> int:
        return self.labels.numel()

    def __getitem__(self, idx: int):
        return (
            self.features[idx],
            self.labels[idx],
            self.domains[idx],
            self.clip_logits[idx],
            self.source_prompt_logits[idx],
        )


def build_feature_loader(payload: dict, batch_size: int, shuffle: bool, pin_memory: bool = True):
    return DataLoader(
        FeatureDataset(payload),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=pin_memory,
    )
