from __future__ import annotations

import clip
import torch
import torch.nn.functional as F

from .prompts import DOMAIN_TEMPLATES, PACS_DOMAINS, VANILLA_TEMPLATE, class_tokens, source_domain_templates


@torch.no_grad()
def encode_text_features(model, prompts: list[str], device: torch.device) -> torch.Tensor:
    tokens = clip.tokenize(prompts).to(device)
    features = model.encode_text(tokens).float()
    return F.normalize(features, dim=-1)


@torch.no_grad()
def build_classifier_weights(model, class_names: list[str], templates: list[str], device: torch.device):
    weights = []
    for class_name in class_tokens(class_names):
        prompts = [template.format(class_name) for template in templates]
        text_features = encode_text_features(model, prompts, device)
        weight = F.normalize(text_features.mean(dim=0), dim=0)
        weights.append(weight)
    return torch.stack(weights, dim=0)


@torch.no_grad()
def build_vanilla_and_source_weights(model, class_names, target_domain, device):
    vanilla = build_classifier_weights(model, class_names, [VANILLA_TEMPLATE], device)
    source_prompt = build_classifier_weights(model, class_names, source_domain_templates(target_domain), device)
    return vanilla, source_prompt


@torch.no_grad()
def build_domain_classifier_weights(model, class_names, device):
    return torch.stack(
        [
            build_classifier_weights(model, class_names, DOMAIN_TEMPLATES[domain], device)
            for domain in PACS_DOMAINS
        ],
        dim=0,
    )
