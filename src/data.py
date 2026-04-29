from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Iterable

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision.datasets import ImageFolder
import torchvision.transforms as T

from .prompts import PACS_DOMAINS


CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def build_transforms(train: bool = True, image_size: int = 224):
    if train:
        return T.Compose([
            T.Resize(image_size, interpolation=T.InterpolationMode.BICUBIC),
            T.RandomResizedCrop(image_size, scale=(0.7, 1.0), interpolation=T.InterpolationMode.BICUBIC),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(CLIP_MEAN, CLIP_STD),
        ])
    return T.Compose([
        T.Resize(image_size, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(CLIP_MEAN, CLIP_STD),
    ])


def _read_split_file(split_root: str | os.PathLike, domain: str, split: str) -> list[tuple[str, int]]:
    # PACS split files store relative image paths and 1-based labels.
    # PACS 的 split 文件保存相对路径和从 1 开始的标签。
    split_file = Path(split_root) / f"{domain}_{split}_kfold.txt"
    items: list[tuple[str, int]] = []
    with split_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rel_path, label = line.split()
            items.append((rel_path, int(label) - 1))
    return items


@dataclass
class PACSSample:
    image_path: str
    label: int
    domain: str


class PACSSplitDataset(Dataset):
    def __init__(
        self,
        data_root: str | os.PathLike,
        split_root: str | os.PathLike,
        domains: Iterable[str],
        split: str,
        num_shots: int | None = None,
        seed: int = 0,
        transform=None,
    ):
        self.data_root = Path(data_root)
        self.split_root = Path(split_root)
        self.domains = list(domains)
        self.split = split
        self.transform = transform or build_transforms(train=(split == "train"))

        first_domain = ImageFolder(self.data_root / self.domains[0])
        self.class_names = first_domain.classes
        self.classname2id = {name.replace("_", " ").lower(): idx for idx, name in enumerate(self.class_names)}
        self.domain2id = {name: idx for idx, name in enumerate(PACS_DOMAINS)}

        # Preload all samples from the selected domains and split.
        # 预先读取选定域和划分下的全部样本。
        self.samples: list[PACSSample] = []
        for domain in self.domains:
            for rel_path, label in _read_split_file(self.split_root, domain, split):
                self.samples.append(PACSSample(
                    image_path=str(self.data_root / rel_path),
                    label=label,
                    domain=domain,
                ))

        if split == "train" and num_shots is not None and num_shots > 0:
            self.samples = self._subsample_shots(num_shots=num_shots, seed=seed)

    def _subsample_shots(self, num_shots: int, seed: int) -> list[PACSSample]:
        # Keep a fixed number of samples per (domain, class) pair for few-shot runs.
        # few-shot 实验里，对每个 (domain, class) 只保留固定数量样本。
        rng = random.Random(seed)
        grouped: dict[tuple[str, int], list[PACSSample]] = {}
        for sample in self.samples:
            grouped.setdefault((sample.domain, sample.label), []).append(sample)

        selected: list[PACSSample] = []
        for key in sorted(grouped):
            bucket = list(grouped[key])
            rng.shuffle(bucket)
            selected.extend(bucket[:num_shots])
        return selected

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        image = Image.open(sample.image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        # Return image, class label, domain id, and the original path.
        # 返回图像、类别标签、域编号和原始路径。
        return image, sample.label, self.domain2id[sample.domain], sample.image_path


def build_pacs_loaders(
    data_root: str | os.PathLike,
    split_root: str | os.PathLike,
    target_domain: str,
    batch_size: int,
    num_workers: int = 4,
    num_shots: int | None = None,
    seed: int = 0,
):
    source_domains = [d for d in PACS_DOMAINS if d != target_domain]

    # Source training uses the three non-target domains.
    # 源域训练使用除目标域外的三个域。
    train_ds = PACSSplitDataset(
        data_root,
        split_root,
        source_domains,
        "train",
        num_shots=num_shots,
        seed=seed,
        transform=build_transforms(train=True),
    )
    # Source evaluation measures how well the model fits seen domains.
    # 源域测试用于看模型在已见域上的表现。
    source_eval_ds = PACSSplitDataset(
        data_root,
        split_root,
        source_domains,
        "test",
        transform=build_transforms(train=False),
    )
    # Target evaluation is the leave-one-domain-out test split.
    # 目标域测试就是留一域设置下的真正测试集。
    target_eval_ds = PACSSplitDataset(
        data_root,
        split_root,
        [target_domain],
        "test",
        transform=build_transforms(train=False),
    )

    # Build one train/eval loader per source domain for strict domain-expert pretraining.
    # 为严格的域专家预训练，额外构建每个源域各自的 train/eval loader。
    source_domain_train_loaders = {}
    source_domain_eval_loaders = {}
    for domain in source_domains:
        domain_train_ds = PACSSplitDataset(
            data_root,
            split_root,
            [domain],
            "train",
            num_shots=num_shots,
            seed=seed,
            transform=build_transforms(train=True),
        )
        domain_eval_ds = PACSSplitDataset(
            data_root,
            split_root,
            [domain],
            "test",
            transform=build_transforms(train=False),
        )
        source_domain_train_loaders[domain] = DataLoader(
            domain_train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )
        source_domain_eval_loaders[domain] = DataLoader(
            domain_eval_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    source_eval_loader = DataLoader(source_eval_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    target_eval_loader = DataLoader(target_eval_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return {
        "train_dataset": train_ds,
        "source_eval_dataset": source_eval_ds,
        "target_eval_dataset": target_eval_ds,
        "train_loader": train_loader,
        "source_eval_loader": source_eval_loader,
        "target_eval_loader": target_eval_loader,
        "source_domain_train_loaders": source_domain_train_loaders,
        "source_domain_eval_loaders": source_domain_eval_loaders,
        "class_names": train_ds.class_names,
        "source_domains": source_domains,
        "target_domain": target_domain,
    }


def build_single_domain_pacs_loaders(
    data_root: str | os.PathLike,
    split_root: str | os.PathLike,
    domain: str,
    batch_size: int,
    num_workers: int = 4,
    num_shots: int | None = None,
    seed: int = 0,
):
    train_ds = PACSSplitDataset(
        data_root,
        split_root,
        [domain],
        "train",
        num_shots=num_shots,
        seed=seed,
        transform=build_transforms(train=True),
    )
    eval_ds = PACSSplitDataset(
        data_root,
        split_root,
        [domain],
        "test",
        transform=build_transforms(train=False),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return {
        "train_dataset": train_ds,
        "eval_dataset": eval_ds,
        "train_loader": train_loader,
        "eval_loader": eval_loader,
        "class_names": train_ds.class_names,
        "domain": domain,
    }
