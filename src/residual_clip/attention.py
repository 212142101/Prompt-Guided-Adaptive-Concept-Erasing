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


class OutputReliabilityRouter(nn.Module):
    """Sample-wise router based on branch output reliability.

    This is the hard/sparse router used in the stable PACS run. It scores each
    branch from confidence, margin, entropy, peer agreement, and image context,
    then uses a low-temperature softmax to choose near-discrete branch weights.
    It does not use target labels or dataset-specific domain IDs.
    """

    def __init__(
        self,
        feature_dim: int,
        num_classes: int,
        num_branches: int,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        score_temperature: float = 0.1,
        branch_dropout: float = 0.0,
        select_margin: float = 0.0,
        topk_fusion: int = 1,
        branch_prior: torch.Tensor | None = None,
        prior_scale: float = 1.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_branches = num_branches
        self.score_temperature = score_temperature
        self.branch_dropout = branch_dropout
        self.select_margin = select_margin
        self.topk_fusion = topk_fusion
        self.heuristic_scale = nn.Parameter(torch.tensor(1.0))
        self.branch_prior_scale = nn.Parameter(torch.tensor(prior_scale))
        if branch_prior is None:
            self.register_buffer("branch_prior", torch.zeros(num_branches))
        else:
            prior = torch.as_tensor(branch_prior, dtype=torch.float32)
            if prior.numel() != num_branches:
                raise ValueError(f"branch_prior must have {num_branches} entries, got {prior.numel()}")
            self.register_buffer("branch_prior", prior)
        branch_feature_dim = 16
        self.branch_embed = nn.Parameter(torch.zeros(num_branches, hidden_dim))
        nn.init.normal_(self.branch_embed, std=0.02)
        self.branch_scorer = nn.Sequential(
            nn.LayerNorm(branch_feature_dim),
            nn.Linear(branch_feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.context_scorer = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_branches),
        )
        self.score_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )

    @staticmethod
    def _branch_heuristic(branch_logits: torch.Tensor) -> torch.Tensor:
        feats = OutputReliabilityRouter.reliability_features(branch_logits)
        confidence = feats[..., 0]
        margin = feats[..., 2]
        normalized_entropy = feats[..., 3]
        agrees_with_ref = feats[..., 6]
        other_agreement = feats[..., 8]
        peer_js = feats[..., 10]
        confidence_advantage = feats[..., 11]
        margin_advantage = feats[..., 12]
        mean_confidence_advantage = feats[..., 13]
        mean_margin_advantage = feats[..., 14]
        heuristic = (
            1.0 * confidence
            + 0.75 * margin
            - 0.75 * normalized_entropy
            + 0.40 * agrees_with_ref
            + 0.35 * other_agreement
            - 0.25 * peer_js
            + 0.25 * confidence_advantage
            + 0.25 * margin_advantage
            + 0.10 * mean_confidence_advantage
            + 0.10 * mean_margin_advantage
        )
        return heuristic

    @staticmethod
    def reliability_features(branch_logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(branch_logits, dim=-1).clamp_min(1e-8)
        top2 = probs.topk(k=2, dim=-1)
        confidence = top2.values[:, :, 0]
        second_confidence = top2.values[:, :, 1]
        margin = confidence - second_confidence
        entropy = -(probs * probs.log()).sum(dim=-1)
        normalized_entropy = entropy / torch.log(torch.tensor(probs.size(-1), device=probs.device, dtype=probs.dtype))
        preds = probs.argmax(dim=-1)
        top1_id = top2.indices[:, :, 0].float() / max(probs.size(-1) - 1, 1)
        top2_id = top2.indices[:, :, 1].float() / max(probs.size(-1) - 1, 1)

        ref_probs = probs[:, 0:1, :]
        ref_pred = preds[:, 0:1]
        agrees_with_ref = preds.eq(ref_pred).float()
        pair_agreement = preds.unsqueeze(2).eq(preds.unsqueeze(1)).float().mean(dim=2)
        kl_from_ref = (probs * (probs.log() - ref_probs.log())).sum(dim=-1)
        m = branch_logits.size(1)
        pairwise_agreement = preds.unsqueeze(2).eq(preds.unsqueeze(1)).float()
        other_agreement = (pairwise_agreement.sum(dim=2) - 1.0) / max(m - 1, 1)

        peer_probs = probs.unsqueeze(2).expand(-1, -1, m, -1)
        other_probs = probs.unsqueeze(1).expand(-1, m, -1, -1)
        mixture = 0.5 * (peer_probs + other_probs).clamp_min(1e-8)
        js = 0.5 * (
            (peer_probs * (peer_probs.log() - mixture.log())).sum(dim=-1)
            + (other_probs * (other_probs.log() - mixture.log())).sum(dim=-1)
        )
        peer_js = (js.sum(dim=2) - js.diagonal(dim1=1, dim2=2)) / max(m - 1, 1)

        ref_confidence = confidence[:, 0:1].expand_as(confidence)
        ref_margin = margin[:, 0:1].expand_as(margin)
        confidence_advantage = confidence - ref_confidence
        margin_advantage = margin - ref_margin
        mean_confidence_advantage = confidence - confidence.mean(dim=1, keepdim=True)
        mean_margin_advantage = margin - margin.mean(dim=1, keepdim=True)

        is_ref = torch.zeros_like(confidence)
        is_ref[:, 0] = 1.0
        return torch.stack(
            [
                confidence,
                second_confidence,
                margin,
                normalized_entropy,
                top1_id,
                top2_id,
                agrees_with_ref,
                pair_agreement,
                other_agreement,
                kl_from_ref,
                peer_js,
                confidence_advantage,
                margin_advantage,
                mean_confidence_advantage,
                mean_margin_advantage,
                is_ref,
            ],
            dim=-1,
        )

    def _adaptive_temperature(self, scores: torch.Tensor) -> torch.Tensor:
        if scores.size(1) <= 1:
            return scores.new_full((scores.size(0), 1), max(self.score_temperature, 1e-6))
        top2 = scores.topk(k=2, dim=1).values
        gap = top2[:, 0] - top2[:, 1]
        temp_scale = 1.0 + 0.5 * torch.sigmoid(-gap)
        return max(self.score_temperature, 1e-6) * temp_scale.unsqueeze(1)

    def _drop_branch_scores(self, scores: torch.Tensor) -> torch.Tensor:
        if not self.training or self.branch_dropout <= 0:
            return scores
        keep = torch.rand_like(scores).gt(self.branch_dropout)
        empty = ~keep.any(dim=1)
        if empty.any():
            fallback = torch.randint(0, scores.size(1), (int(empty.sum().item()),), device=scores.device)
            keep[empty] = False
            keep[empty, fallback] = True
        return scores.masked_fill(~keep, -1e4)

    def score_branches(self, features: torch.Tensor, branch_logits: torch.Tensor) -> torch.Tensor:
        reliability = self.reliability_features(branch_logits)
        branch_hidden = self.branch_scorer(reliability) + self.branch_embed.unsqueeze(0)
        branch_scores = self.score_head(branch_hidden).squeeze(-1)
        scores = branch_scores + self.context_scorer(features)
        scores = scores + self.heuristic_scale * self._branch_heuristic(branch_logits)
        scores = scores + self.branch_prior_scale * self.branch_prior.unsqueeze(0)
        return scores

    def forward(self, features: torch.Tensor, branch_logits: torch.Tensor):
        scores = self.score_branches(features, branch_logits)
        scores = self._drop_branch_scores(scores)
        weights_per_sample = F.softmax(scores / self._adaptive_temperature(scores), dim=1)
        weights = weights_per_sample.unsqueeze(-1).expand(-1, -1, self.num_classes)
        final_logits = (weights * branch_logits).sum(dim=1)
        return final_logits, weights

    def reliability_fusion_logits(
        self,
        features: torch.Tensor,
        branch_logits: torch.Tensor,
        confidence_weight: float = 0.5,
        margin_weight: float = 0.5,
        entropy_weight: float = 0.5,
        agreement_weight: float = 0.25,
        clip_rescue_max: float = 0.0,
        clip_rescue_threshold: float = 0.2,
        clip_rescue_scale: float = 8.0,
    ):
        """Fuse branches with per-sample reliability instead of hard selection.

        The learned score is trained as a branch-correctness logit. At inference
        time we combine that reliability estimate with target-available output
        statistics: confidence, margin, entropy, and peer agreement.
        """
        scores = self.score_branches(features, branch_logits)
        scores = self._drop_branch_scores(scores)
        feats = self.reliability_features(branch_logits)
        confidence = feats[..., 0]
        margin = feats[..., 2]
        normalized_entropy = feats[..., 3]
        other_agreement = feats[..., 8]
        reliability = torch.sigmoid(scores)
        fusion_scores = (
            reliability
            + confidence_weight * confidence
            + margin_weight * margin
            - entropy_weight * normalized_entropy
            + agreement_weight * other_agreement
            + self.branch_prior_scale * self.branch_prior.unsqueeze(0)
        )
        weights_per_sample = F.softmax(fusion_scores / self._adaptive_temperature(fusion_scores), dim=1)
        if clip_rescue_max > 0 and branch_logits.size(1) > 1:
            clip_margin = margin[:, 0]
            expert_margin = margin[:, 1:].max(dim=1).values
            expert_agreement = feats[:, 1:, 8].mean(dim=1)
            clip_entropy = normalized_entropy[:, 0]
            rescue_score = clip_margin - expert_margin + 0.5 * expert_agreement - 0.5 * clip_entropy
            clip_floor = clip_rescue_max * torch.sigmoid(clip_rescue_scale * (rescue_score - clip_rescue_threshold))
            clip_floor = clip_floor.clamp(0.0, 0.95)
            clip_weight = torch.maximum(weights_per_sample[:, 0], clip_floor)
            non_clip = weights_per_sample[:, 1:]
            non_clip_sum = non_clip.sum(dim=1, keepdim=True).clamp_min(1e-8)
            non_clip = non_clip / non_clip_sum * (1.0 - clip_weight).unsqueeze(1)
            weights_per_sample = torch.cat([clip_weight.unsqueeze(1), non_clip], dim=1)
        weights = weights_per_sample.unsqueeze(-1).expand(-1, -1, self.num_classes)
        final_logits = (weights * branch_logits).sum(dim=1)
        return final_logits, weights

    def select_logits(self, features: torch.Tensor, branch_logits: torch.Tensor):
        scores = self.score_branches(features, branch_logits)
        if self.topk_fusion <= 1 or branch_logits.size(1) == 1:
            selected = scores.argmax(dim=1)
            logits = branch_logits[torch.arange(branch_logits.size(0), device=branch_logits.device), selected]
            weights_per_sample = F.one_hot(selected, num_classes=branch_logits.size(1)).float()
            return logits, weights_per_sample.unsqueeze(-1).expand(-1, -1, self.num_classes)

        k = min(self.topk_fusion, branch_logits.size(1))
        top = scores.topk(k=k, dim=1)
        top_weights = F.softmax(top.values / self._adaptive_temperature(scores), dim=1)
        if self.select_margin > 0 and k > 1:
            confident = (top.values[:, 0] - top.values[:, 1]).ge(self.select_margin)
            top_weights = torch.where(
                confident.view(-1, 1),
                F.one_hot(torch.zeros_like(top.indices[:, 0]), num_classes=k).float(),
                top_weights,
            )
        weights_per_sample = torch.zeros_like(scores)
        weights_per_sample.scatter_(1, top.indices, top_weights)
        weights = weights_per_sample.unsqueeze(-1).expand(-1, -1, self.num_classes)
        logits = (weights * branch_logits).sum(dim=1)
        return logits, weights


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
