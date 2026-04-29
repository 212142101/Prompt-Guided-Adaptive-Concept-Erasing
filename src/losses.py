from __future__ import annotations

import torch
import torch.nn.functional as F


def classification_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    # Standard cross-entropy classification loss.
    # 标准交叉熵分类损失。
    return F.cross_entropy(logits, labels)


def adaptive_erasing_loss(raw_acts: torch.Tensor, erase_mask: torch.Tensor) -> torch.Tensor:
    # Penalize concepts that should be erased more strongly.
    # 对需要被擦除的概念施加更强惩罚。
    return (raw_acts.abs() * erase_mask).mean()


def prompt_entropy_loss(prompt_weights: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    # Encourage a confident but still soft prompt routing.
    # 鼓励 prompt 路由更有置信度，但仍保持软分配。
    probs = prompt_weights.clamp_min(eps)
    return -(probs * probs.log()).sum(dim=-1).mean()


def sparsity_loss(mask: torch.Tensor) -> torch.Tensor:
    # Keep the erase mask sparse so we do not erase everything.
    # 让擦除掩码保持稀疏，避免把所有概念都擦掉。
    return mask.mean()


def stability_loss(raw_acts: torch.Tensor, gated_acts: torch.Tensor, erase_mask: torch.Tensor) -> torch.Tensor:
    # Preserve stable concepts while suppressing shifted ones.
    # 在抑制偏移概念的同时保留稳定概念。
    stable_mask = (1.0 - erase_mask).detach()
    return ((raw_acts - gated_acts).abs() * stable_mask).mean()
