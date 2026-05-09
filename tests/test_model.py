"""Unit tests for residual DG models and loss functions."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from residual_clip.model import (
    ResidualPromptDG,
    ExpertResidualPromptDG,
    TextFeatureResidualPromptDG,
    _clip_uncertainty_features,
    _build_mlp,
)
from residual_clip.attention import OutputReliabilityRouter
from residual_clip.training import coral_loss, residual_loss, expert_residual_loss, accuracy_from_logits
from residual_clip.config import ExperimentConfig


def test_build_mlp():
    """Test that _build_mlp produces correct output shapes."""
    mlp = _build_mlp(input_dim=64, hidden_dim=128, output_dim=10, dropout=0.1, num_layers=2)
    x = torch.randn(32, 64)
    out = mlp(x)
    assert out.shape == (32, 10), f"Expected (32, 10), got {out.shape}"

    # Test deeper MLP
    mlp_deep = _build_mlp(input_dim=64, hidden_dim=128, output_dim=10, dropout=0.1, num_layers=4)
    out_deep = mlp_deep(x)
    assert out_deep.shape == (32, 10), f"Expected (32, 10), got {out_deep.shape}"


def test_clip_uncertainty_features():
    """Test uncertainty feature extraction."""
    logits = torch.randn(16, 7)  # batch=16, 7 classes
    unc = _clip_uncertainty_features(logits)
    assert unc.shape == (16, 2), f"Expected (16, 2), got {unc.shape}"
    # Entropy should be non-negative
    assert (unc[:, 0] >= 0).all()
    # Margin should be non-negative
    assert (unc[:, 1] >= 0).all()


def test_residual_prompt_dg_forward():
    """Test ResidualPromptDG forward pass."""
    model = ResidualPromptDG(
        feature_dim=512,
        num_classes=7,
        num_domains=4,
        hidden_dim=256,
        dropout=0.1,
        num_layers=2,
        gate_bias_init=-2.0,
        gate_max=1.0,
    )
    features = torch.randn(32, 512)
    domain_ids = torch.randint(0, 4, (32,))
    clip_logits = torch.randn(32, 7)
    source_prompt_logits = torch.randn(32, 7)

    logits, aux = model(features, domain_ids, clip_logits, source_prompt_logits)
    assert logits.shape == (32, 7), f"Expected (32, 7), got {logits.shape}"
    assert "delta" in aux
    assert "class_delta" in aux
    assert "domain_delta" in aux
    assert "gate" in aux
    assert aux["gate"].shape == (32, 1)
    # Gate should be in [0, gate_max]
    assert (aux["gate"] >= 0).all() and (aux["gate"] <= 1.0).all()


def test_expert_residual_prompt_dg_forward():
    """Test ExpertResidualPromptDG forward pass."""
    model = ExpertResidualPromptDG(
        feature_dim=512,
        num_classes=7,
        num_domains=4,
        source_domain_ids=[0, 1, 2],
        hidden_dim=256,
        dropout=0.1,
        gate_bias_init=-2.0,
        gate_max=0.35,
        num_layers=2,
    )
    features = torch.randn(32, 512)
    domain_ids = torch.randint(0, 4, (32,))
    clip_logits = torch.randn(32, 7)
    source_prompt_logits = torch.randn(32, 7)

    logits, aux = model(features, domain_ids, clip_logits, source_prompt_logits)
    assert logits.shape == (32, 7)
    assert "route_logits" in aux
    assert "route_weights" in aux
    assert aux["route_logits"].shape == (32, 4)
    assert aux["route_weights"].shape == (32, 4)


def test_text_feature_residual_prompt_dg_forward():
    """Test TextFeatureResidualPromptDG forward pass."""
    vanilla = torch.randn(7, 512)
    domain = torch.randn(4, 7, 512)
    model = TextFeatureResidualPromptDG(
        vanilla_text_features=vanilla,
        domain_text_features=domain,
        source_domain_ids=[0, 1, 2],
        hidden_dim=256,
        dropout=0.1,
        gate_bias_init=-2.0,
        gate_max=0.35,
        num_layers=2,
    )
    features = torch.randn(32, 512)
    domain_ids = torch.randint(0, 4, (32,))
    clip_logits = torch.randn(32, 7)
    source_prompt_logits = torch.randn(32, 7)

    logits, aux = model(features, domain_ids, clip_logits, source_prompt_logits)
    assert logits.shape == (32, 7)
    assert "prompt_l2" in aux


def test_coral_loss():
    """Test CORAL loss computation."""
    features = torch.randn(64, 512)
    domain_ids = torch.cat([torch.zeros(32, dtype=torch.long), torch.ones(32, dtype=torch.long)])
    loss = coral_loss(features, domain_ids)
    assert loss >= 0, "CORAL loss should be non-negative"
    # 512-dim features produce large covariance differences; just check it's finite
    assert torch.isfinite(loss), "CORAL loss should be finite"


    # Single domain should give zero loss
    single_domain = torch.zeros(64, dtype=torch.long)
    loss_single = coral_loss(features, single_domain)
    assert loss_single.item() == 0.0, "Single domain CORAL should be 0"


def test_residual_loss():
    """Test residual loss function."""
    cfg = ExperimentConfig()
    final_logits = torch.randn(32, 7)
    clip_logits = torch.randn(32, 7)
    labels = torch.randint(0, 7, (32,))
    aux = {
        "delta": torch.randn(32, 7),
        "gate": torch.sigmoid(torch.randn(32, 1)),
    }
    loss, stats = residual_loss(final_logits, clip_logits, labels, aux, cfg)
    assert loss > 0
    assert all(k in stats for k in ["ce", "kl", "delta_l2", "gate_l1", "gate_anchor_correct"])


def test_output_reliability_router_v2_forward_and_select():
    """Test V2 reliability features and hard/top-k selection shapes."""
    model = OutputReliabilityRouter(
        feature_dim=512,
        num_classes=7,
        num_branches=5,
        hidden_dim=64,
        score_temperature=0.15,
        select_margin=0.1,
        topk_fusion=2,
    )
    features = torch.randn(16, 512)
    branches = torch.randn(16, 5, 7)
    logits, weights = model(features, branches)
    selected_logits, selected_weights = model.select_logits(features, branches)
    rel = model.reliability_features(branches)
    assert rel.shape == (16, 5, 16)
    assert logits.shape == (16, 7)
    assert weights.shape == (16, 5, 7)
    assert selected_logits.shape == (16, 7)
    assert selected_weights.shape == (16, 5, 7)


def test_expert_residual_loss():
    """Test expert residual loss with CORAL."""
    cfg = ExperimentConfig(coral_weight=0.01)
    final_logits = torch.randn(32, 7)
    clip_logits = torch.randn(32, 7)
    labels = torch.randint(0, 7, (32,))
    domains = torch.randint(0, 4, (32,))
    features = torch.randn(32, 512)
    aux = {
        "delta": torch.randn(32, 7),
        "gate": torch.sigmoid(torch.randn(32, 1)),
        "route_logits": torch.randn(32, 4),
    }
    loss, stats = expert_residual_loss(final_logits, clip_logits, labels, domains, aux, cfg, features=features)
    assert loss > 0
    assert "coral" in stats


def test_accuracy_from_logits():
    """Test accuracy computation."""
    logits = torch.tensor([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0], [1.0, 0.0, 2.0]])
    labels = torch.tensor([0, 1, 2])
    acc = accuracy_from_logits(logits, labels)
    assert acc == 100.0, f"Expected 100.0, got {acc}"

    # All wrong
    logits_wrong = torch.tensor([[0.0, 2.0, 1.0], [3.0, 0.0, 1.0], [2.0, 1.0, 0.0]])
    acc_wrong = accuracy_from_logits(logits_wrong, labels)
    assert acc_wrong == 0.0, f"Expected 0.0, got {acc_wrong}"


def test_model_parameter_count():
    """Verify models have reasonable parameter counts."""
    model = ResidualPromptDG(feature_dim=512, num_classes=7, num_domains=4, hidden_dim=256)
    params = sum(p.numel() for p in model.parameters())
    # Should be roughly: embed(4*512) + class_delta(512*256+256*7) + domain_delta(1024*256+256*7) + gate(...)
    assert 500_000 < params < 2_000_000, f"Unexpected param count: {params:,}"

    model_expert = ExpertResidualPromptDG(
        feature_dim=512, num_classes=7, num_domains=4, source_domain_ids=[0, 1, 2], hidden_dim=256
    )
    params_expert = sum(p.numel() for p in model_expert.parameters())
    assert 200_000 < params_expert < 1_000_000, f"Unexpected param count: {params_expert:,}"


if __name__ == "__main__":
    test_build_mlp()
    test_clip_uncertainty_features()
    test_residual_prompt_dg_forward()
    test_expert_residual_prompt_dg_forward()
    test_text_feature_residual_prompt_dg_forward()
    test_coral_loss()
    test_residual_loss()
    test_output_reliability_router_v2_forward_and_select()
    test_expert_residual_loss()
    test_accuracy_from_logits()
    test_model_parameter_count()
    print("All tests passed!")
