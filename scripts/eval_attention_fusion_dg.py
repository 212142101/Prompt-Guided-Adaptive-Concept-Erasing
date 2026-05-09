#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from residual_clip.attention import BranchAttentionFusion
from residual_clip.branches import BranchLogitDataset
from residual_clip.config import ExperimentConfig
from residual_clip.io import load_metadata, run_dir as build_run_dir
from residual_clip.utils import accuracy_from_logits


def print_acc(name, logits_or_preds, labels, is_preds=False):
    preds = logits_or_preds if is_preds else logits_or_preds.argmax(dim=-1)
    correct = int((preds == labels).sum().item())
    total = int(labels.numel())
    print(f"{name}: {correct / total * 100:.3f}% ({correct}/{total})")
    return preds == labels


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_domain", default=ExperimentConfig.target_domain)
    parser.add_argument("--output_root", default=ExperimentConfig.output_root)
    parser.add_argument("--clip_type", default=ExperimentConfig.clip_type)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--branch_payload", default="")
    parser.add_argument("--batch_size", type=int, default=ExperimentConfig.train_batch_size)
    parser.add_argument("--hidden_dim", type=int, default=ExperimentConfig.hidden_dim)
    parser.add_argument("--device", default=ExperimentConfig.device)
    args = parser.parse_args()
    run_dir = build_run_dir(args.output_root, "PACS", args.target_domain, args.clip_type, tag="attention_fusion")
    ckpt = Path(args.checkpoint) if args.checkpoint else run_dir / "best.pt"
    branch_path = Path(args.branch_payload) if args.branch_payload else run_dir / "target_branches.pt"
    payload = torch.load(branch_path, map_location="cpu")
    metadata = load_metadata(run_dir / "config.json")["metadata"]
    labels = payload["labels"]
    dataset = BranchLogitDataset(payload)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    device = torch.device(args.device)
    model = BranchAttentionFusion(
        feature_dim=payload["features"].shape[1],
        num_classes=len(metadata["class_names"]),
        num_branches=payload["branches"].shape[1],
        hidden_dim=args.hidden_dim,
    ).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    preds = []
    weights = []
    for batch in loader:
        features, _, branches = batch[:3]
        logits, w = model(features.to(device), branches.to(device))
        preds.append(logits.cpu().argmax(dim=-1))
        weights.append(w.cpu())
    pred = torch.cat(preds)
    weights = torch.cat(weights)
    print(f"target_domain={args.target_domain}")
    print(f"checkpoint={ckpt}")
    names = ["Vanilla CLIP", "Source-prompt CLIP", "Free expert", "Text-feature expert"]
    oks = []
    for idx, name in enumerate(names):
        oks.append(print_acc(name, payload["branches"][:, idx, :], labels))
    attn_ok = print_acc("Attention fusion", pred, labels, is_preds=True)
    any_ok = oks[0] | oks[1] | oks[2] | oks[3]
    total = labels.numel()
    print("\nOracle diagnostics")
    print(f"Any branch oracle: {int(any_ok.sum()) / total * 100:.3f}% ({int(any_ok.sum())}/{total})")
    print(f"Attention-only correct beyond vanilla CLIP: {int((attn_ok & ~oks[0]).sum())}")
    print(f"Vanilla CLIP-only correct beyond attention: {int((oks[0] & ~attn_ok).sum())}")
    print(f"All branches wrong: {int((~any_ok).sum())}")
    print("Mean branch weights:")
    for name, value in zip(names, weights.mean(dim=(0, 2)).tolist()):
        print(f"  {name}: {value:.4f}")


if __name__ == "__main__":
    main()
