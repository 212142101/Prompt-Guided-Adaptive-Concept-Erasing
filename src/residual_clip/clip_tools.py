from __future__ import annotations

import clip
import torch
import torch.nn.functional as F

from .prompts import (
    DEFAULT_GENERAL_TEMPLATES,
    DEFAULT_VANILLA_TEMPLATES,
    DOMAIN_TEMPLATES,
    PACS_DOMAINS,
    VANILLA_TEMPLATE,
    class_tokens,
    source_domain_templates,
)
from .prompt_selection import build_selected_source_templates, vanilla_templates_for_spec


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
def build_vanilla_and_source_weights(
    model,
    class_names,
    target_domain,
    device,
    spec=None,
    prompt_bank: str = "auto",
    prompt_selection=None,
):
    if spec is not None and spec.vanilla_templates:
        vanilla_templates = vanilla_templates_for_spec(spec)
    elif spec is not None:
        vanilla_templates = DEFAULT_VANILLA_TEMPLATES
    elif DEFAULT_VANILLA_TEMPLATES:
        vanilla_templates = DEFAULT_VANILLA_TEMPLATES
    else:
        vanilla_templates = [VANILLA_TEMPLATE]
    if spec is None:
        source_templates = list(vanilla_templates) + source_domain_templates(target_domain)
    else:
        _, source_templates = build_selected_source_templates(spec, target_domain, prompt_bank, prompt_selection)
    vanilla = build_classifier_weights(model, class_names, vanilla_templates, device)
    source_prompt = build_classifier_weights(model, class_names, source_templates, device)
    return vanilla, source_prompt


@torch.no_grad()
def build_domain_classifier_weights(model, class_names, device, spec=None):
    domains = spec.domains if spec is not None else PACS_DOMAINS
    templates = spec.domain_templates if spec is not None else DOMAIN_TEMPLATES
    return torch.stack(
        [
            build_classifier_weights(model, class_names, templates[domain], device)
            for domain in domains
        ],
        dim=0,
    )
