"""Residual CLIP DG prototype — v2 enhanced.

Improvements over v1:
- Deeper residual/gate MLPs (configurable num_layers)
- Enhanced gate with domain embedding + CLIP uncertainty features
- CORAL feature alignment loss for domain-invariant features
- Unified training/eval scripts replacing 3 separate ones
- Visualization tools (gate distribution, confusion matrices, t-SNE)
- Unit tests
- Learning rate scheduling + warmup
"""

from .config import ExperimentConfig
from .model import ExpertResidualPromptDG, ResidualPromptDG, TextFeatureResidualPromptDG
from .training import coral_loss, residual_loss, expert_residual_loss

__all__ = [
    "ExperimentConfig",
    "ExpertResidualPromptDG",
    "ResidualPromptDG",
    "TextFeatureResidualPromptDG",
    "coral_loss",
    "residual_loss",
    "expert_residual_loss",
]
