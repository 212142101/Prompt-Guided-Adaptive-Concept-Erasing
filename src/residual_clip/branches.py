from __future__ import annotations

import torch

from .model import ExpertResidualPromptDG, TextFeatureResidualPromptDG
from .prompts import PACS_DOMAINS


def build_free_expert(metadata: dict, payload: dict, hidden_dim: int, device: torch.device, gate_max: float = 0.35):
    source_domain_ids = [PACS_DOMAINS.index(domain) for domain in metadata["source_domains"]]
    return ExpertResidualPromptDG(
        feature_dim=payload["features"].shape[1],
        num_classes=len(metadata["class_names"]),
        num_domains=len(PACS_DOMAINS),
        source_domain_ids=source_domain_ids,
        hidden_dim=hidden_dim,
        gate_max=gate_max,
    ).to(device)


def build_text_expert(metadata: dict, payload: dict, weights: dict, hidden_dim: int, device: torch.device, gate_max: float = 0.35):
    source_domain_ids = [PACS_DOMAINS.index(domain) for domain in metadata["source_domains"]]
    return TextFeatureResidualPromptDG(
        vanilla_text_features=weights["vanilla"],
        domain_text_features=weights["domain"],
        source_domain_ids=source_domain_ids,
        hidden_dim=hidden_dim,
        gate_max=gate_max,
    ).to(device)


@torch.no_grad()
def collect_branch_logits(
    free_expert,
    text_expert,
    loader,
    device: torch.device,
):
    free_expert.eval()
    text_expert.eval()
    chunks = {"features": [], "labels": [], "branches": []}
    for features, labels, domains, clip_logits, source_prompt_logits in loader:
        features = features.to(device)
        domains = domains.to(device)
        clip_logits = clip_logits.to(device)
        source_prompt_logits = source_prompt_logits.to(device)
        free_logits, _ = free_expert(features, domains, clip_logits, source_prompt_logits)
        text_logits, _ = text_expert(features, domains, clip_logits, source_prompt_logits)
        branch_logits = torch.stack([clip_logits, source_prompt_logits, free_logits, text_logits], dim=1)
        chunks["features"].append(features.cpu())
        chunks["labels"].append(labels.long())
        chunks["branches"].append(branch_logits.cpu())
    return {key: torch.cat(value) for key, value in chunks.items()}


class BranchLogitDataset(torch.utils.data.Dataset):
    def __init__(self, payload: dict):
        self.features = payload["features"].float()
        self.labels = payload["labels"].long()
        self.branches = payload["branches"].float()

    def __len__(self):
        return self.labels.numel()

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx], self.branches[idx]
