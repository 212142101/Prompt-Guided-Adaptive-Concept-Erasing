from __future__ import annotations

import torch

from .model import ExpertResidualPromptDG, TextFeatureResidualPromptDG
from .prompts import PACS_DOMAINS


def build_free_expert(metadata: dict, payload: dict, hidden_dim: int, device: torch.device, gate_max: float = 0.35):
    domains = metadata.get("domains", PACS_DOMAINS)
    source_domain_ids = [domains.index(domain) for domain in metadata["source_domains"]]
    return ExpertResidualPromptDG(
        feature_dim=payload["features"].shape[1],
        num_classes=len(metadata["class_names"]),
        num_domains=len(domains),
        source_domain_ids=source_domain_ids,
        hidden_dim=hidden_dim,
        gate_max=gate_max,
    ).to(device)


def build_text_expert(metadata: dict, payload: dict, weights: dict, hidden_dim: int, device: torch.device, gate_max: float = 0.35):
    domains = metadata.get("domains", PACS_DOMAINS)
    source_domain_ids = [domains.index(domain) for domain in metadata["source_domains"]]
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
    corrected_alpha: float = 0.5,
    corrected_beta: float = 0.5,
    corrected_gate: float = 1.0,
    include_corrected: bool = True,
):
    free_expert.eval()
    text_expert.eval()
    chunks = {"features": [], "labels": [], "branches": []}
    for features, labels, domains, clip_logits, source_prompt_logits in loader:
        features = features.to(device)
        domains = domains.to(device)
        clip_logits = clip_logits.to(device)
        source_prompt_logits = source_prompt_logits.to(device)
        free_logits, free_aux = free_expert(features, domains, clip_logits, source_prompt_logits)
        text_logits, text_aux = text_expert(features, domains, clip_logits, source_prompt_logits)
        branch_list = [clip_logits, source_prompt_logits, free_logits, text_logits]
        if include_corrected:
            corrected_delta = corrected_alpha * free_aux["delta"] + corrected_beta * text_aux["delta"]
            corrected_logits = source_prompt_logits + corrected_gate * corrected_delta
            branch_list.append(corrected_logits)
        branch_logits = torch.stack(branch_list, dim=1)
        chunks["features"].append(features.cpu())
        chunks["labels"].append(labels.long())
        chunks.setdefault("domains", []).append(domains.long().cpu())
        chunks["branches"].append(branch_logits.cpu())
    return {key: torch.cat(value) for key, value in chunks.items()}


class BranchLogitDataset(torch.utils.data.Dataset):
    def __init__(self, payload: dict):
        self.features = payload["features"].float()
        self.labels = payload["labels"].long()
        self.branches = payload["branches"].float()
        self.domains = payload.get("domains")
        if self.domains is not None:
            self.domains = self.domains.long()

    def __len__(self):
        return self.labels.numel()

    def __getitem__(self, idx):
        if self.domains is None:
            return self.features[idx], self.labels[idx], self.branches[idx]
        return self.features[idx], self.labels[idx], self.branches[idx], self.domains[idx]
