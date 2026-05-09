from __future__ import annotations

import torch
import torch.nn.functional as F

from .utils import accuracy_from_logits


def coral_loss(features: torch.Tensor, domain_ids: torch.Tensor) -> torch.Tensor:
    """CORAL (Deep CORAL) loss: align feature covariances across source domains.

    Computes the Frobenius norm squared between covariance matrices of features
    from different source domains. This encourages domain-invariant features.
    """
    unique_domains = domain_ids.unique()
    if unique_domains.numel() < 2:
        return torch.tensor(0.0, device=features.device)

    loss = torch.tensor(0.0, device=features.device)
    count = 0
    for i in range(len(unique_domains)):
        for j in range(i + 1, len(unique_domains)):
            mask_i = domain_ids == unique_domains[i]
            mask_j = domain_ids == unique_domains[j]
            if mask_i.sum() < 2 or mask_j.sum() < 2:
                continue
            feats_i = features[mask_i]
            feats_j = features[mask_j]
            cov_i = _covariance(feats_i)
            cov_j = _covariance(feats_j)
            loss = loss + (cov_i - cov_j).pow(2).sum() / 4.0
            count += 1
    return loss / max(count, 1)


def _covariance(x: torch.Tensor) -> torch.Tensor:
    """Compute covariance matrix for a batch of features."""
    x = x - x.mean(dim=0, keepdim=True)
    return (x.T @ x) / (x.size(0) - 1)


def residual_loss(final_logits, anchor_logits, labels, aux, cfg):
    ce = F.cross_entropy(final_logits, labels)
    kl = F.kl_div(
        F.log_softmax(final_logits, dim=-1),
        F.softmax(anchor_logits.detach(), dim=-1),
        reduction="batchmean",
    )
    delta_l2 = aux["delta"].pow(2).mean()
    gate_l1 = aux["gate"].mean()
    anchor_correct = anchor_logits.detach().argmax(dim=-1).eq(labels).float().view(-1, 1)
    gate_anchor_correct = (aux["gate"].pow(2) * anchor_correct).mean()
    loss = (
        ce
        + cfg.kl_weight * kl
        + cfg.delta_l2_weight * delta_l2
        + cfg.gate_l1_weight * gate_l1
        + cfg.gate_clip_correct_weight * gate_anchor_correct
    )
    stats = {
        "ce": ce.item(),
        "kl": kl.item(),
        "delta_l2": delta_l2.item(),
        "gate_l1": gate_l1.item(),
        "gate_anchor_correct": gate_anchor_correct.item(),
    }
    return loss, stats


def expert_residual_loss(final_logits, anchor_logits, labels, domains, aux, cfg, features=None):
    loss, stats = residual_loss(final_logits, anchor_logits, labels, aux, cfg)
    if "route_logits" in aux and cfg.domain_loss_weight > 0:
        domain_loss = F.cross_entropy(aux["route_logits"], domains)
        loss = loss + cfg.domain_loss_weight * domain_loss
        stats["domain_ce"] = domain_loss.item()
    if "prompt_l2" in aux and cfg.prompt_l2_weight > 0:
        prompt_l2 = aux["prompt_l2"]
        loss = loss + cfg.prompt_l2_weight * prompt_l2
        stats["prompt_l2"] = prompt_l2.item()
    # CORAL feature alignment loss
    if features is not None and cfg.coral_weight > 0:
        coral = coral_loss(features, domains)
        loss = loss + cfg.coral_weight * coral
        stats["coral"] = coral.item()
    return loss, stats


def move_batch(batch, device):
    features, labels, domains, clip_logits, source_prompt_logits = batch
    return (
        features.to(device),
        labels.to(device),
        domains.to(device),
        clip_logits.to(device),
        source_prompt_logits.to(device),
    )


def train_epoch(model, loader, optimizer, cfg, device):
    model.train()
    totals = {"loss": 0.0, "acc": 0.0, "gate": 0.0}
    total = 0
    for batch in loader:
        features, labels, domains, clip_logits, source_prompt_logits = move_batch(batch, device)
        final_logits, aux = model(features, domains, clip_logits, source_prompt_logits)
        loss, _ = expert_residual_loss(
            final_logits, source_prompt_logits, labels, domains, aux, cfg, features=features
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        batch_size = labels.numel()
        total += batch_size
        totals["loss"] += loss.item() * batch_size
        totals["acc"] += accuracy_from_logits(final_logits.detach(), labels) * batch_size
        totals["gate"] += aux["gate"].detach().mean().item() * batch_size
    return {key: value / max(total, 1) for key, value in totals.items()}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    totals = {"clip": 0.0, "source_prompt": 0.0, "residual": 0.0, "gate": 0.0, "route": 0.0}
    total = 0
    for batch in loader:
        features, labels, domains, clip_logits, source_prompt_logits = move_batch(batch, device)
        final_logits, aux = model(features, domains, clip_logits, source_prompt_logits)
        batch_size = labels.numel()
        total += batch_size
        totals["clip"] += accuracy_from_logits(clip_logits, labels) * batch_size
        totals["source_prompt"] += accuracy_from_logits(source_prompt_logits, labels) * batch_size
        totals["residual"] += accuracy_from_logits(final_logits, labels) * batch_size
        totals["gate"] += aux["gate"].mean().item() * batch_size
        if "route_logits" in aux:
            totals["route"] += accuracy_from_logits(aux["route_logits"], domains) * batch_size
    return {key: value / max(total, 1) for key, value in totals.items()}


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    outputs = {"labels": [], "clip": [], "source_prompt": [], "residual": [], "gate": []}
    for batch in loader:
        features, labels, domains, clip_logits, source_prompt_logits = move_batch(batch, device)
        final_logits, aux = model(features, domains, clip_logits, source_prompt_logits)
        outputs["labels"].append(labels.cpu())
        outputs["clip"].append(clip_logits.cpu().argmax(dim=-1))
        outputs["source_prompt"].append(source_prompt_logits.cpu().argmax(dim=-1))
        outputs["residual"].append(final_logits.cpu().argmax(dim=-1))
        outputs["gate"].append(aux["gate"].cpu())
    return {key: torch.cat(value) for key, value in outputs.items()}
