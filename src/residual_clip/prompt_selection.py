from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass

import torch

from .datasets import DatasetSpec
from .prompts import DEFAULT_GENERAL_TEMPLATES, DEFAULT_VANILLA_TEMPLATES


@dataclass(frozen=True)
class PromptBank:
    name: str
    templates: list[str]


@dataclass(frozen=True)
class PromptSelection:
    selected: str
    scores: dict[str, dict[str, float]]
    source_domains: list[str]
    metric: str

    def to_json(self) -> dict:
        return asdict(self)


def vanilla_templates_for_spec(spec: DatasetSpec) -> list[str]:
    if spec.vanilla_templates:
        return list(spec.vanilla_templates)
    return list(DEFAULT_VANILLA_TEMPLATES)


def general_templates_for_spec(spec: DatasetSpec) -> list[str]:
    if spec.general_templates is not None:
        return list(spec.general_templates)
    return list(DEFAULT_GENERAL_TEMPLATES)


def prompt_banks_for_target(spec: DatasetSpec, target_domain: str) -> dict[str, PromptBank]:
    vanilla = vanilla_templates_for_spec(spec)
    general = general_templates_for_spec(spec)
    source_templates = [
        template
        for domain in spec.domains
        if domain != target_domain
        for template in spec.domain_templates[domain]
    ]
    return {
        "vanilla": PromptBank("vanilla", [spec.vanilla_template]),
        "vanilla_ensemble": PromptBank("vanilla_ensemble", vanilla),
        "vanilla_plus_source": PromptBank("vanilla_plus_source", vanilla + source_templates),
        "general_plus_source": PromptBank("general_plus_source", general + source_templates),
        "source_only": PromptBank("source_only", source_templates),
    }


def build_selected_source_templates(
    spec: DatasetSpec,
    target_domain: str,
    prompt_bank: str = "auto",
    selection: PromptSelection | dict | None = None,
) -> tuple[str, list[str]]:
    banks = prompt_banks_for_target(spec, target_domain)
    selected = prompt_bank
    if selected == "auto":
        if selection is None:
            selected = "vanilla_ensemble"
        elif isinstance(selection, PromptSelection):
            selected = selection.selected
        else:
            selected = str(selection["selected"])
    if selected not in banks:
        raise ValueError(f"Unknown prompt bank {selected!r}. Available: {sorted(banks)}")
    return selected, banks[selected].templates


def summarize_scores(domain_scores: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    summary = {}
    for name, values in domain_scores.items():
        tensor = torch.tensor(values, dtype=torch.float32)
        summary[name] = {
            "mean": float(tensor.mean().item()),
            "worst": float(tensor.min().item()),
        }
    return summary


def choose_prompt_bank(scores: dict[str, dict[str, float]], metric: str = "mean") -> str:
    if metric not in {"mean", "worst"}:
        raise ValueError("--prompt_selection_metric must be mean or worst")
    return max(scores, key=lambda name: (scores[name][metric], scores[name]["worst"], scores[name]["mean"]))


def source_heldout_domains(spec: DatasetSpec, target_domain: str) -> list[str]:
    return [domain for domain in spec.domains if domain != target_domain]
