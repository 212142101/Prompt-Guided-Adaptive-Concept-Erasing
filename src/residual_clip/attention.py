from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BranchAttentionFusion(nn.Module):
    """Per-class dynamic attention over prediction branches."""

    def __init__(
        self,
        feature_dim: int,
        num_classes: int,
        num_branches: int,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        clip_prior_bias: float = 1.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_branches = num_branches
        input_dim = feature_dim + num_branches * num_classes + num_branches * 2
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_branches * num_classes),
        )
        self.branch_bias = nn.Parameter(torch.zeros(num_branches, num_classes))
        with torch.no_grad():
            self.branch_bias[0].fill_(clip_prior_bias)

    @staticmethod
    def _branch_uncertainty(branch_logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(branch_logits, dim=-1)
        probs = probs.clamp_min(1e-8)
        entropy = -(probs * probs.log()).sum(dim=-1)
        top2 = probs.topk(k=2, dim=-1).values
        margin = top2[:, :, 0] - top2[:, :, 1]
        return torch.stack([entropy, margin], dim=-1)

    def forward(self, features: torch.Tensor, branch_logits: torch.Tensor):
        batch_size = features.size(0)
        uncertainty = self._branch_uncertainty(branch_logits).flatten(start_dim=1)
        inputs = torch.cat([features, branch_logits.flatten(start_dim=1), uncertainty], dim=-1)
        attn_logits = self.net(inputs).view(batch_size, self.num_branches, self.num_classes)
        attn_logits = attn_logits + self.branch_bias.unsqueeze(0)
        weights = F.softmax(attn_logits, dim=1)
        final_logits = (weights * branch_logits).sum(dim=1)
        return final_logits, weights


def attention_regularization(weights: torch.Tensor, clip_weight_floor: float = 0.15):
    clip_floor_loss = F.relu(clip_weight_floor - weights[:, 0, :]).mean()
    entropy = -(weights.clamp_min(1e-8) * weights.clamp_min(1e-8).log()).sum(dim=1).mean()
    return clip_floor_loss, entropy


def branch_routing_targets(branch_logits: torch.Tensor, labels: torch.Tensor, temperature: float = 0.25) -> torch.Tensor:
    """Build soft source-domain supervision for the branch router.

    The target is high for branches that predict the source label correctly, then
    refined by their true-class probability. This keeps routing dynamic without
    requiring target-domain labels.
    """
    probs = F.softmax(branch_logits, dim=-1)
    label_index = labels.view(-1, 1, 1).expand(-1, branch_logits.size(1), 1)
    true_prob = probs.gather(dim=-1, index=label_index).squeeze(-1)
    correct = branch_logits.argmax(dim=-1).eq(labels.view(-1, 1)).float()
    scores = true_prob + correct
    return F.softmax(scores / temperature, dim=1)


def routing_supervision_loss(
    weights: torch.Tensor,
    branch_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.25,
) -> torch.Tensor:
    targets = branch_routing_targets(branch_logits, labels, temperature=temperature)
    true_class_weights = weights.gather(
        dim=2,
        index=labels.view(-1, 1, 1).expand(-1, weights.size(1), 1),
    ).squeeze(-1)
    return -(targets * true_class_weights.clamp_min(1e-8).log()).sum(dim=1).mean()


def disagreement_weighted_entropy(weights: torch.Tensor, branch_logits: torch.Tensor) -> torch.Tensor:
    """Encourage non-collapsed routing when branches disagree on the class."""
    branch_preds = branch_logits.argmax(dim=-1)
    num_branches = branch_preds.size(1)
    vote_agreement = []
    for idx in range(num_branches):
        vote_agreement.append(branch_preds.eq(branch_preds[:, idx : idx + 1]).float().mean(dim=1))
    max_vote_agreement = torch.stack(vote_agreement, dim=1).max(dim=1).values
    disagreement = 1.0 - max_vote_agreement
    entropy = -(weights.clamp_min(1e-8) * weights.clamp_min(1e-8).log()).sum(dim=1).mean(dim=1)
    return (disagreement * entropy).mean()
