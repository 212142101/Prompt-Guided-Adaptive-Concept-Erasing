from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _clip_uncertainty_features(clip_logits: torch.Tensor) -> torch.Tensor:
    """Extract uncertainty features from CLIP logits: entropy + top-2 margin."""
    probs = F.softmax(clip_logits, dim=-1).clamp_min(1e-8)
    entropy = -(probs * probs.log()).sum(dim=-1, keepdim=True)
    top2 = probs.topk(k=2, dim=-1).values
    margin = top2[:, :1] - top2[:, 1:2]
    return torch.cat([entropy, margin], dim=-1)


def _build_mlp(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    dropout: float = 0.1,
    num_layers: int = 2,
) -> nn.Sequential:
    """Build a flexible-depth MLP with LayerNorm, GELU, Dropout."""
    layers = []
    dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
    for i in range(len(dims) - 1):
        layers.append(nn.LayerNorm(dims[i]))
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


def _inverse_softplus(value: float) -> float:
    """Map a positive initialization value to an unconstrained parameter."""
    value = max(float(value), 1e-6)
    return math.log(math.expm1(value))


class ResidualPromptDG(nn.Module):
    """CLIP-preserving residual classifier (v2 — enhanced).

    Improvements over v1:
    - Deeper residual MLPs (configurable num_layers)
    - Gate receives domain embedding + CLIP uncertainty features
    - Gate bias initialized low so CLIP is the default path
    - Gate scale is learnable, so the residual budget can adapt per dataset
    """

    def __init__(
        self,
        feature_dim: int,
        num_classes: int,
        num_domains: int,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        num_layers: int = 2,
        gate_bias_init: float = -2.0,
        gate_max: float = 1.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.gate_scale_raw = nn.Parameter(torch.tensor(_inverse_softplus(gate_max), dtype=torch.float32))
        self.domain_embed = nn.Embedding(num_domains, feature_dim)

        # Deeper residual MLPs
        self.class_delta = _build_mlp(
            feature_dim, hidden_dim, num_classes, dropout, num_layers
        )
        self.domain_delta = _build_mlp(
            feature_dim * 2, hidden_dim, num_classes, dropout, num_layers
        )

        # Enhanced gate: now also sees domain embedding + CLIP uncertainty
        # gate input = features(feature_dim) + clip_logits(num_classes) + source_prompt_logits(num_classes)
        #             + domain_features(feature_dim) + uncertainty(2)
        gate_input_dim = feature_dim + num_classes * 2 + feature_dim + 2
        self.gate = _build_mlp(gate_input_dim, hidden_dim, 1, dropout, num_layers)
        # Replace last activation with Sigmoid
        self.gate = nn.Sequential(
            *list(self.gate.children())[:-1],
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        # Initialize gate bias low so CLIP is default
        final_linear = self.gate[-2]
        if isinstance(final_linear, nn.Linear):
            nn.init.constant_(final_linear.bias, gate_bias_init)

    def gate_scale(self) -> torch.Tensor:
        return F.softplus(self.gate_scale_raw) + 1e-6

    def forward(
        self,
        features: torch.Tensor,
        domain_ids: torch.Tensor,
        clip_logits: torch.Tensor,
        source_prompt_logits: torch.Tensor,
    ):
        domain_features = self.domain_embed(domain_ids)
        class_delta = self.class_delta(features)
        domain_delta = self.domain_delta(torch.cat([features, domain_features], dim=-1))
        delta = class_delta + domain_delta

        # Enhanced gate features: add domain embedding + CLIP uncertainty
        uncertainty = _clip_uncertainty_features(clip_logits)
        gate_features = torch.cat(
            [features, clip_logits, source_prompt_logits, domain_features, uncertainty],
            dim=-1,
        )
        gate = self.gate(gate_features) * self.gate_scale()
        final_logits = source_prompt_logits + gate * delta
        return final_logits, {
            "delta": delta,
            "class_delta": class_delta,
            "domain_delta": domain_delta,
            "gate": gate,
            "gate_scale": self.gate_scale().detach(),
        }



class ExpertResidualPromptDG(nn.Module):
    """Joint class/domain residual experts on top of frozen CLIP logits (v2).

    Improvements over v1:
    - Uses shared _clip_uncertainty_features and _build_mlp utilities
    - Gate receives domain one-hot + CLIP uncertainty for better gating
    - Gate scale is learnable, so routing capacity is not frozen to one dataset
    - Deeper router/gate MLPs (configurable num_layers)
    """

    def __init__(
        self,
        feature_dim: int,
        num_classes: int,
        num_domains: int,
        source_domain_ids: list[int],
        hidden_dim: int = 256,
        dropout: float = 0.1,
        gate_bias_init: float = -2.0,
        gate_max: float = 0.35,
        num_layers: int = 2,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_domains = num_domains
        self.gate_scale_raw = nn.Parameter(torch.tensor(_inverse_softplus(gate_max), dtype=torch.float32))
        self.register_buffer("source_domain_ids", torch.tensor(source_domain_ids, dtype=torch.long))
        self.class_residual = nn.Parameter(torch.zeros(num_classes, feature_dim))
        self.domain_residual = nn.Parameter(torch.zeros(num_domains, num_classes, feature_dim))
        nn.init.normal_(self.class_residual, std=0.01)
        nn.init.normal_(self.domain_residual, std=0.01)

        self.router = _build_mlp(feature_dim, hidden_dim, num_domains, dropout, num_layers)

        # Enhanced gate: also sees domain one-hot + uncertainty
        # gate input = features(feature_dim) + clip_logits(num_classes) + source_prompt_logits(num_classes)
        #             + domain_onehot(num_domains) + uncertainty(2)
        gate_input_dim = feature_dim + num_classes * 2 + num_domains + 2
        self.gate = _build_mlp(gate_input_dim, hidden_dim, 1, dropout, num_layers)
        self.gate = nn.Sequential(
            *list(self.gate.children())[:-1],
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        final_linear = self.gate[-2]
        if isinstance(final_linear, nn.Linear):
            nn.init.constant_(final_linear.bias, gate_bias_init)

    def gate_scale(self) -> torch.Tensor:
        return F.softplus(self.gate_scale_raw) + 1e-6

    def _masked_router_logits(self, features: torch.Tensor) -> torch.Tensor:
        route_logits = self.router(features)
        mask = torch.full_like(route_logits, -1e4)
        mask[:, self.source_domain_ids.to(features.device)] = 0.0
        return route_logits + mask

    def forward(
        self,
        features: torch.Tensor,
        domain_ids: torch.Tensor,
        clip_logits: torch.Tensor,
        source_prompt_logits: torch.Tensor,
    ):
        class_delta = features @ self.class_residual.T
        domain_expert_logits = torch.einsum("bd,mcd->bmc", features, self.domain_residual)
        route_logits = self._masked_router_logits(features)
        route_weights = F.softmax(route_logits, dim=-1)
        domain_delta = (route_weights.unsqueeze(-1) * domain_expert_logits).sum(dim=1)
        delta = class_delta + domain_delta

        # Enhanced gate: add domain one-hot + uncertainty
        domain_features = F.one_hot(domain_ids, num_classes=self.num_domains).float()
        uncertainty = _clip_uncertainty_features(clip_logits)
        gate_features = torch.cat(
            [features, clip_logits, source_prompt_logits, domain_features, uncertainty],
            dim=-1,
        )
        gate = self.gate(gate_features) * self.gate_scale()
        final_logits = source_prompt_logits + gate * delta
        return final_logits, {
            "delta": delta,
            "class_delta": class_delta,
            "domain_delta": domain_delta,
            "domain_expert_logits": domain_expert_logits,
            "route_logits": route_logits,
            "route_weights": route_weights,
            "gate": gate,
            "gate_scale": self.gate_scale().detach(),
        }



class TextFeatureResidualPromptDG(nn.Module):
    """Prompt/text-feature constrained residual experts (v2).

    Improvements over v1:
    - Uses shared _clip_uncertainty_features and _build_mlp utilities
    - Gate receives domain one-hot + CLIP uncertainty for better gating
    - Gate scale is learnable, so prompt correction stays adaptable across datasets
    - Deeper router/gate MLPs (configurable num_layers)
    """

    def __init__(
        self,
        vanilla_text_features: torch.Tensor,
        domain_text_features: torch.Tensor,
        source_domain_ids: list[int],
        hidden_dim: int = 256,
        dropout: float = 0.1,
        gate_bias_init: float = -2.0,
        gate_max: float = 0.35,
        num_layers: int = 2,
    ):
        super().__init__()
        num_domains, num_classes, feature_dim = domain_text_features.shape
        self.num_classes = num_classes
        self.num_domains = num_domains
        self.feature_dim = feature_dim
        self.gate_scale_raw = nn.Parameter(torch.tensor(_inverse_softplus(gate_max), dtype=torch.float32))
        self.register_buffer("vanilla_text_features", F.normalize(vanilla_text_features.float(), dim=-1))
        self.register_buffer("domain_text_features", F.normalize(domain_text_features.float(), dim=-1))
        self.register_buffer("source_domain_ids", torch.tensor(source_domain_ids, dtype=torch.long))
        self.class_prompt_offset = nn.Parameter(torch.zeros(num_classes, feature_dim))
        self.domain_prompt_offset = nn.Parameter(torch.zeros(num_domains, num_classes, feature_dim))
        nn.init.normal_(self.class_prompt_offset, std=0.002)
        nn.init.normal_(self.domain_prompt_offset, std=0.002)

        self.router = _build_mlp(feature_dim, hidden_dim, num_domains, dropout, num_layers)

        # Enhanced gate: also sees domain one-hot + uncertainty
        # gate input = features(feature_dim) + clip_logits(num_classes) + source_prompt_logits(num_classes)
        #             + domain_onehot(num_domains) + uncertainty(2)
        gate_input_dim = feature_dim + num_classes * 2 + num_domains + 2
        self.gate = _build_mlp(gate_input_dim, hidden_dim, 1, dropout, num_layers)
        self.gate = nn.Sequential(
            *list(self.gate.children())[:-1],
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        final_linear = self.gate[-2]
        if isinstance(final_linear, nn.Linear):
            nn.init.constant_(final_linear.bias, gate_bias_init)

    def gate_scale(self) -> torch.Tensor:
        return F.softplus(self.gate_scale_raw) + 1e-6

    def _masked_router_logits(self, features: torch.Tensor) -> torch.Tensor:
        route_logits = self.router(features)
        mask = torch.full_like(route_logits, -1e4)
        mask[:, self.source_domain_ids.to(features.device)] = 0.0
        return route_logits + mask

    def _prompt_features(self):
        class_features = F.normalize(self.vanilla_text_features + self.class_prompt_offset, dim=-1)
        domain_features = F.normalize(self.domain_text_features + self.domain_prompt_offset, dim=-1)
        return class_features, domain_features

    def forward(
        self,
        features: torch.Tensor,
        domain_ids: torch.Tensor,
        clip_logits: torch.Tensor,
        source_prompt_logits: torch.Tensor,
    ):
        class_features, domain_features = self._prompt_features()
        class_delta_weights = class_features - self.vanilla_text_features
        domain_delta_weights = domain_features - self.vanilla_text_features.unsqueeze(0)

        class_delta = features @ class_delta_weights.T
        domain_expert_logits = torch.einsum("bd,mcd->bmc", features, domain_delta_weights)
        route_logits = self._masked_router_logits(features)
        route_weights = F.softmax(route_logits, dim=-1)
        domain_delta = (route_weights.unsqueeze(-1) * domain_expert_logits).sum(dim=1)
        delta = class_delta + domain_delta

        # Enhanced gate: add domain one-hot + uncertainty
        domain_features = F.one_hot(domain_ids, num_classes=self.num_domains).float()
        uncertainty = _clip_uncertainty_features(clip_logits)
        gate_features = torch.cat(
            [features, clip_logits, source_prompt_logits, domain_features, uncertainty],
            dim=-1,
        )
        gate = self.gate(gate_features) * self.gate_scale()
        final_logits = source_prompt_logits + gate * delta
        prompt_l2 = self.class_prompt_offset.pow(2).mean() + self.domain_prompt_offset.pow(2).mean()
        return final_logits, {
            "delta": delta,
            "class_delta": class_delta,
            "domain_delta": domain_delta,
            "domain_expert_logits": domain_expert_logits,
            "route_logits": route_logits,
            "route_weights": route_weights,
            "gate": gate,
            "prompt_l2": prompt_l2,
            "gate_scale": self.gate_scale().detach(),
        }

