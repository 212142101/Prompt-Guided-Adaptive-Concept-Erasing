from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ExperimentConfig:
    # Dataset
    dataset: str = "PACS"
    data_root: str = "/home/data/dg_dataset/pacs/images/kfold"
    split_root: str = "/home/data/dg_dataset/pacs/splits"
    target_domain: str = "sketch"
    output_root: str = "runs"
    cache_root: str = "feature_cache"
    clip_type: str = "ViT-B/16"

    # Data loading
    batch_size: int = 256
    train_batch_size: int = 512
    num_workers: int = 8

    # Training
    epochs: int = 50
    lr: float = 1e-3
    weight_decay: float = 1e-4
    lr_scheduler: str = "cosine"  # "none", "cosine", "step"
    lr_step_size: int = 20
    lr_gamma: float = 0.1
    warmup_epochs: int = 0

    # Model architecture
    hidden_dim: int = 256
    dropout: float = 0.1
    num_layers: int = 2  # depth of residual/gate MLPs
    gate_bias_init: float = -2.0
    gate_max: float = 0.35

    # Loss weights
    kl_weight: float = 1.0
    delta_l2_weight: float = 1e-3
    gate_l1_weight: float = 1e-3
    gate_clip_correct_weight: float = 2.0
    domain_loss_weight: float = 0.1
    prompt_l2_weight: float = 1e-2
    coral_weight: float = 0.0  # CORAL feature alignment loss weight

    # Model type: "residual", "expert", "text"
    model_type: str = "expert"

    # Misc
    seed: int = 0
    device: str = "cuda:0"
    wandb_project: str = ""
    wandb_run_name: str = ""
    tag: str = ""  # output subdirectory tag

    def __post_init__(self):
        if not self.tag:
            self.tag = self.model_type
