#!/usr/bin/env python
"""Visualization tools for residual DG models.

Generates:
1. Gate distribution histogram
2. Per-class accuracy comparison (CLIP vs residual)
3. Confusion matrices for CLIP and residual
4. t-SNE of features colored by domain and by correctness

Usage:
    python scripts/visualize.py --target_domain sketch --model_type expert
    python scripts/visualize.py --target_domain sketch --model_type residual --output_dir viz_output
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from residual_clip.config import ExperimentConfig
from residual_clip.data import build_feature_loader
from residual_clip.io import load_classifier_weights, load_target_cache, run_dir as build_run_dir
from residual_clip.model import ExpertResidualPromptDG, ResidualPromptDG, TextFeatureResidualPromptDG
from residual_clip.prompts import PACS_DOMAINS
from residual_clip.training import collect_predictions
from residual_clip.utils import ensure_dir


MODEL_REGISTRY = {
    "residual": ResidualPromptDG,
    "expert": ExpertResidualPromptDG,
    "text": TextFeatureResidualPromptDG,
}


def build_model(cfg, metadata, payload, device):
    feature_dim = payload["features"].shape[1]
    num_classes = len(metadata["class_names"])
    source_domains = metadata["source_domains"]
    source_domain_ids = [PACS_DOMAINS.index(d) for d in source_domains]

    if cfg.model_type == "residual":
        model = ResidualPromptDG(
            feature_dim=feature_dim,
            num_classes=num_classes,
            num_domains=len(PACS_DOMAINS),
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
            num_layers=cfg.num_layers,
            gate_bias_init=cfg.gate_bias_init,
            gate_max=cfg.gate_max,
        )
    elif cfg.model_type == "expert":
        model = ExpertResidualPromptDG(
            feature_dim=feature_dim,
            num_classes=num_classes,
            num_domains=len(PACS_DOMAINS),
            source_domain_ids=source_domain_ids,
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
            gate_bias_init=cfg.gate_bias_init,
            gate_max=cfg.gate_max,
            num_layers=cfg.num_layers,
        )
    elif cfg.model_type == "text":
        weights = load_classifier_weights(cfg.cache_root, cfg.dataset, cfg.target_domain, cfg.clip_type)
        model = TextFeatureResidualPromptDG(
            vanilla_text_features=weights["vanilla"],
            domain_text_features=weights["domain"],
            source_domain_ids=source_domain_ids,
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
            gate_bias_init=cfg.gate_bias_init,
            gate_max=cfg.gate_max,
            num_layers=cfg.num_layers,
        )
    else:
        raise ValueError(f"Unknown model_type: {cfg.model_type}")
    return model.to(device)


def plot_gate_distribution(gates: torch.Tensor, output_dir: Path):
    """Plot histogram of gate values."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        gates = gates.flatten().cpu().numpy()
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(gates, bins=50, alpha=0.7, color="steelblue", edgecolor="white")
        ax.axvline(gates.mean(), color="red", linestyle="--", label=f"Mean: {gates.mean():.4f}")
        ax.axvline(gates.median(), color="green", linestyle="--", label=f"Median: {gates.median():.4f}")
        ax.set_xlabel("Gate value")
        ax.set_ylabel("Count")
        ax.set_title("Gate Distribution")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "gate_distribution.png", dpi=150)
        plt.close(fig)
        print(f"  Saved: {output_dir / 'gate_distribution.png'}")
    except ImportError:
        print("  matplotlib not available, skipping gate distribution plot")


def plot_per_class_accuracy(preds: dict, class_names: list[str], output_dir: Path):
    """Plot per-class accuracy comparison between CLIP and residual."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        labels = preds["labels"].cpu().numpy()
        clip_preds = preds["clip"].cpu().numpy()
        residual_preds = preds["residual"].cpu().numpy()

        num_classes = len(class_names)
        clip_acc = np.array([(clip_preds[labels == c] == c).mean() * 100 for c in range(num_classes)])
        residual_acc = np.array([(residual_preds[labels == c] == c).mean() * 100 for c in range(num_classes)])

        x = np.arange(num_classes)
        width = 0.35
        fig, ax = plt.subplots(figsize=(max(10, num_classes * 1.2), 5))
        bars1 = ax.bar(x - width / 2, clip_acc, width, label="Vanilla CLIP", color="lightcoral")
        bars2 = ax.bar(x + width / 2, residual_acc, width, label="Residual", color="steelblue")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Per-Class Accuracy: CLIP vs Residual")
        ax.set_xticks(x)
        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.legend()
        ax.set_ylim(0, 105)
        for bar in bars1:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=7)
        for bar in bars2:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=7)
        fig.tight_layout()
        fig.savefig(output_dir / "per_class_accuracy.png", dpi=150)
        plt.close(fig)
        print(f"  Saved: {output_dir / 'per_class_accuracy.png'}")
    except ImportError:
        print("  matplotlib not available, skipping per-class accuracy plot")


def plot_confusion_matrix(preds: dict, class_names: list[str], output_dir: Path):
    """Plot confusion matrices for CLIP and residual."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        from sklearn.metrics import confusion_matrix

        labels = preds["labels"].cpu().numpy()
        num_classes = len(class_names)

        for name, pred_key in [("CLIP", "clip"), ("Residual", "residual")]:
            preds_np = preds[pred_key].cpu().numpy()
            cm = confusion_matrix(labels, preds_np, labels=range(num_classes))
            cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True).clip(min=1)

            fig, ax = plt.subplots(figsize=(max(8, num_classes * 0.8), max(8, num_classes * 0.8)))
            im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(num_classes))
            ax.set_yticks(range(num_classes))
            ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
            ax.set_yticklabels(class_names, fontsize=8)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            ax.set_title(f"Confusion Matrix: {name}")

            for i in range(num_classes):
                for j in range(num_classes):
                    val = cm_norm[i, j]
                    color = "white" if val > 0.5 else "black"
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6, color=color)

            fig.colorbar(im, ax=ax, fraction=0.046)
            fig.tight_layout()
            fig.savefig(output_dir / f"confusion_{name.lower()}.png", dpi=150)
            plt.close(fig)
            print(f"  Saved: {output_dir / f'confusion_{name.lower()}.png'}")
    except ImportError:
        print("  matplotlib not available, skipping confusion matrix")


def plot_tsne(features: torch.Tensor, labels: torch.Tensor, domains: torch.Tensor,
              preds: dict, class_names: list[str], output_dir: Path):
    """Plot t-SNE of features colored by domain and by correctness."""
    try:
        from sklearn.manifold import TSNE
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        # Subsample if too many points
        n = features.shape[0]
        max_points = 2000
        if n > max_points:
            idx = torch.randperm(n)[:max_points]
            features_2d = features[idx].cpu().numpy()
            domains_np = domains[idx].cpu().numpy()
            labels_np = labels[idx].cpu().numpy()
            clip_ok = (preds["clip"][idx] == labels[idx]).cpu().numpy()
            residual_ok = (preds["residual"][idx] == labels[idx]).cpu().numpy()
        else:
            features_2d = features.cpu().numpy()
            domains_np = domains.cpu().numpy()
            labels_np = labels.cpu().numpy()
            clip_ok = (preds["clip"] == labels).cpu().numpy()
            residual_ok = (preds["residual"] == labels).cpu().numpy()

        print(f"  Running t-SNE on {features_2d.shape[0]} points...")
        tsne = TSNE(n_components=2, random_state=0, perplexity=min(30, features_2d.shape[0] - 1))
        emb = tsne.fit_transform(features_2d)

        domain_names = PACS_DOMAINS
        domain_colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"]

        # By domain
        fig, ax = plt.subplots(figsize=(8, 6))
        for d_idx in range(len(domain_names)):
            mask = domains_np == d_idx
            if mask.sum() == 0:
                continue
            ax.scatter(emb[mask, 0], emb[mask, 1], c=domain_colors[d_idx],
                       label=domain_names[d_idx], s=10, alpha=0.6)
        ax.set_title("t-SNE: Features by Domain")
        ax.legend(markerscale=3)
        fig.tight_layout()
        fig.savefig(output_dir / "tsne_by_domain.png", dpi=150)
        plt.close(fig)
        print(f"  Saved: {output_dir / 'tsne_by_domain.png'}")

        # By correctness (CLIP vs residual)
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        for ax, (name, ok) in zip(axes, [("CLIP", clip_ok), ("Residual", residual_ok)]):
            ax.scatter(emb[~ok, 0], emb[~ok, 1], c="red", label="Wrong", s=10, alpha=0.4)
            ax.scatter(emb[ok, 0], emb[ok, 1], c="blue", label="Correct", s=10, alpha=0.4)
            ax.set_title(f"t-SNE: {name} Correctness")
            ax.legend(markerscale=3)
        fig.tight_layout()
        fig.savefig(output_dir / "tsne_by_correctness.png", dpi=150)
        plt.close(fig)
        print(f"  Saved: {output_dir / 'tsne_by_correctness.png'}")
    except ImportError:
        print("  sklearn or matplotlib not available, skipping t-SNE")


def main():
    parser = argparse.ArgumentParser(description="Visualize residual DG results")
    parser.add_argument("--target_domain", default=ExperimentConfig.target_domain, choices=PACS_DOMAINS)
    parser.add_argument("--cache_root", default=ExperimentConfig.cache_root)
    parser.add_argument("--output_root", default=ExperimentConfig.output_root)
    parser.add_argument("--clip_type", default=ExperimentConfig.clip_type)
    parser.add_argument("--model_type", default=ExperimentConfig.model_type, choices=list(MODEL_REGISTRY))
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--batch_size", type=int, default=ExperimentConfig.train_batch_size)
    parser.add_argument("--hidden_dim", type=int, default=ExperimentConfig.hidden_dim)
    parser.add_argument("--num_layers", type=int, default=ExperimentConfig.num_layers)
    parser.add_argument("--dropout", type=float, default=ExperimentConfig.dropout)
    parser.add_argument("--gate_bias_init", type=float, default=ExperimentConfig.gate_bias_init)
    parser.add_argument("--gate_max", type=float, default=ExperimentConfig.gate_max)
    parser.add_argument("--device", default=ExperimentConfig.device)
    parser.add_argument("--output_dir", default="viz_output")
    parser.add_argument("--skip_tsne", action="store_true", help="Skip t-SNE (slow for large datasets)")
    args = parser.parse_args()

    cfg = ExperimentConfig(**{
        k: v for k, v in vars(args).items()
        if k in ExperimentConfig.__dataclass_fields__
    })

    _, metadata, payload = load_target_cache(cfg.cache_root, cfg.dataset, cfg.target_domain, cfg.clip_type)
    loader = build_feature_loader(payload, args.batch_size, shuffle=False)
    device = torch.device(args.device)

    model = build_model(cfg, metadata, payload, device)
    ckpt = Path(args.checkpoint) if args.checkpoint else (
        build_run_dir(args.output_root, cfg.dataset, cfg.target_domain, cfg.clip_type, tag=cfg.model_type) / "best.pt"
    )
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=device))
        print(f"Loaded checkpoint: {ckpt}")
    else:
        print(f"Warning: checkpoint not found at {ckpt}, using untrained model")

    preds = collect_predictions(model, loader, device)
    class_names = metadata["class_names"]

    output_dir = ensure_dir(Path(args.output_dir))
    print(f"\nGenerating visualizations in {output_dir}...")

    plot_gate_distribution(preds["gate"], output_dir)
    plot_per_class_accuracy(preds, class_names, output_dir)
    plot_confusion_matrix(preds, class_names, output_dir)

    if not args.skip_tsne:
        # Collect features from the loader
        all_features = []
        all_labels = []
        all_domains = []
        for batch in loader:
            all_features.append(batch[0])
            all_labels.append(batch[1])
            all_domains.append(batch[2])
        features = torch.cat(all_features)
        labels = torch.cat(all_labels)
        domains = torch.cat(all_domains)
        plot_tsne(features, labels, domains, preds, class_names, output_dir)

    print(f"\nAll visualizations saved to {output_dir}")


if __name__ == "__main__":
    main()
