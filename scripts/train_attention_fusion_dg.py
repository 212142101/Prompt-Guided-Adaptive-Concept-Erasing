#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from residual_clip.attention import (
    BranchAttentionFusion,
    attention_regularization,
    disagreement_weighted_entropy,
    routing_supervision_loss,
)
from residual_clip.branches import BranchLogitDataset, build_free_expert, build_text_expert, collect_branch_logits
from residual_clip.config import ExperimentConfig
from residual_clip.data import build_feature_loader
from residual_clip.datasets import get_dataset_spec
from residual_clip.io import load_classifier_weights, load_feature_cache, run_dir as build_run_dir
from residual_clip.utils import accuracy_from_logits, ensure_dir, save_json, set_seed, setup_logger


def branch_accuracy(branches, labels):
    return [
        accuracy_from_logits(branches[:, idx, :], labels)
        for idx in range(branches.size(1))
    ]


def load_compatible_state_dict(model: torch.nn.Module, checkpoint_path: str, device: torch.device) -> None:
    """Load a checkpoint while tolerating older saved models.

    Some older expert/text checkpoints were written before gate_scale_raw was
    added. Those checkpoints should still be usable; the freshly constructed
    module already has a sensible initialization for the missing parameter.
    """
    state_dict = torch.load(checkpoint_path, map_location=device)
    model_state = model.state_dict()
    compatible_state = {}
    skipped = []
    for key, value in state_dict.items():
        if key in model_state and model_state[key].shape == value.shape:
            compatible_state[key] = value
        else:
            skipped.append(key)
    missing, unexpected = model.load_state_dict(compatible_state, strict=False)
    if skipped:
        print(f"[compat] {checkpoint_path}: skipped incompatible keys={skipped}", flush=True)
    if missing:
        print(f"[compat] {checkpoint_path}: missing keys={missing}", flush=True)
    if unexpected:
        print(f"[compat] {checkpoint_path}: unexpected keys={unexpected}", flush=True)


def train_epoch(
    model,
    loader,
    optimizer,
    device,
    floor_weight,
    entropy_weight,
    routing_weight,
    routing_temperature,
    disagreement_entropy_weight,
):
    model.train()
    totals = {"loss": 0.0, "acc": 0.0, "clip_w": 0.0, "entropy": 0.0, "route": 0.0, "dis_ent": 0.0}
    total = 0
    for batch in loader:
        features, labels, branches = batch[:3]
        features = features.to(device)
        labels = labels.to(device)
        branches = branches.to(device)
        logits, weights = model(features, branches)
        ce = F.cross_entropy(logits, labels)
        floor_loss, entropy = attention_regularization(weights)
        route_loss = routing_supervision_loss(weights, branches, labels, temperature=routing_temperature)
        dis_entropy = disagreement_weighted_entropy(weights, branches)
        loss = (
            ce
            + floor_weight * floor_loss
            + routing_weight * route_loss
            - entropy_weight * entropy
            - disagreement_entropy_weight * dis_entropy
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        batch_size = labels.numel()
        total += batch_size
        totals["loss"] += loss.item() * batch_size
        totals["acc"] += accuracy_from_logits(logits.detach(), labels) * batch_size
        totals["clip_w"] += weights[:, 0, :].mean().item() * batch_size
        totals["entropy"] += entropy.item() * batch_size
        totals["route"] += route_loss.item() * batch_size
        totals["dis_ent"] += dis_entropy.item() * batch_size
    return {key: value / max(total, 1) for key, value in totals.items()}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    totals = {"acc": 0.0, "clip_w": 0.0}
    total = 0
    for batch in loader:
        features, labels, branches = batch[:3]
        features = features.to(device)
        labels = labels.to(device)
        branches = branches.to(device)
        logits, weights = model(features, branches)
        batch_size = labels.numel()
        total += batch_size
        totals["acc"] += accuracy_from_logits(logits, labels) * batch_size
        totals["clip_w"] += weights[:, 0, :].mean().item() * batch_size
    return {key: value / max(total, 1) for key, value in totals.items()}


def make_branch_payloads(args, device):
    _, metadata, payloads = load_feature_cache(args.cache_root, args.dataset, args.target_domain, args.clip_type)
    weights = load_classifier_weights(args.cache_root, args.dataset, args.target_domain, args.clip_type)
    raw_loaders = {
        split: build_feature_loader(payload, args.train_batch_size, shuffle=False)
        for split, payload in payloads.items()
    }
    free_expert = build_free_expert(metadata, payloads["source_train"], args.hidden_dim, device)
    text_expert = build_text_expert(metadata, payloads["source_train"], weights, args.hidden_dim, device)
    load_compatible_state_dict(free_expert, args.free_checkpoint, device)
    load_compatible_state_dict(text_expert, args.text_checkpoint, device)
    return metadata, {
        split: collect_branch_logits(
            free_expert,
            text_expert,
            loader,
            device,
            corrected_alpha=args.corrected_alpha,
            corrected_beta=args.corrected_beta,
            corrected_gate=args.corrected_gate,
            include_corrected=not args.no_corrected_branch,
        )
        for split, loader in raw_loaders.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=ExperimentConfig.dataset)
    parser.add_argument("--target_domain", default=ExperimentConfig.target_domain)
    parser.add_argument("--cache_root", default=ExperimentConfig.cache_root)
    parser.add_argument("--output_root", default=ExperimentConfig.output_root)
    parser.add_argument("--clip_type", default=ExperimentConfig.clip_type)
    parser.add_argument("--free_checkpoint", default="")
    parser.add_argument("--text_checkpoint", default="")
    parser.add_argument("--tag", default="attention_fusion")
    parser.add_argument("--train_batch_size", type=int, default=ExperimentConfig.train_batch_size)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--hidden_dim", type=int, default=ExperimentConfig.hidden_dim)
    parser.add_argument("--floor_weight", type=float, default=0.2)
    parser.add_argument("--entropy_weight", type=float, default=0.01)
    parser.add_argument("--routing_weight", type=float, default=0.2)
    parser.add_argument("--routing_temperature", type=float, default=0.25)
    parser.add_argument("--disagreement_entropy_weight", type=float, default=0.05)
    parser.add_argument("--clip_prior_bias", type=float, default=1.0)
    parser.add_argument("--score_temperature", type=float, default=0.05)
    parser.add_argument("--router_type", default="attention")
    parser.add_argument("--corrected_alpha", type=float, default=0.5)
    parser.add_argument("--corrected_beta", type=float, default=0.5)
    parser.add_argument("--corrected_gate", type=float, default=1.0)
    parser.add_argument("--no_corrected_branch", action="store_true")
    parser.add_argument("--early_stop_patience", type=int, default=3)
    parser.add_argument("--early_stop_min_delta", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=ExperimentConfig.seed)
    parser.add_argument("--device", default=ExperimentConfig.device)
    args = parser.parse_args()
    args.dataset = get_dataset_spec(args.dataset).name
    set_seed(args.seed)
    device = torch.device(args.device)
    if not args.free_checkpoint:
        args.free_checkpoint = str(build_run_dir(args.output_root, args.dataset, args.target_domain, args.clip_type, tag="expert_residual") / "best.pt")
    if not args.text_checkpoint:
        args.text_checkpoint = str(build_run_dir(args.output_root, args.dataset, args.target_domain, args.clip_type, tag="text_residual") / "best.pt")

    metadata, branch_payloads = make_branch_payloads(args, device)
    train_loader = DataLoader(BranchLogitDataset(branch_payloads["source_train"]), batch_size=args.train_batch_size, shuffle=True)
    source_loader = DataLoader(BranchLogitDataset(branch_payloads["source_eval"]), batch_size=args.train_batch_size, shuffle=False)
    target_loader = DataLoader(BranchLogitDataset(branch_payloads["target_eval"]), batch_size=args.train_batch_size, shuffle=False)

    feature_dim = branch_payloads["source_train"]["features"].shape[1]
    num_classes = len(metadata["class_names"])
    num_branches = branch_payloads["source_train"]["branches"].shape[1]
    model = BranchAttentionFusion(
        feature_dim=feature_dim,
        num_classes=num_classes,
        num_branches=num_branches,
        hidden_dim=args.hidden_dim,
        clip_prior_bias=args.clip_prior_bias,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    run_dir = ensure_dir(build_run_dir(args.output_root, args.dataset, args.target_domain, args.clip_type, tag=args.tag))
    logger = setup_logger(run_dir / "train.log")
    branch_names = ["vanilla_clip", "source_prompt", "free_expert", "text_expert"]
    if not args.no_corrected_branch:
        branch_names.append("corrected_residual")
    save_json(run_dir / "config.json", vars(args) | {"metadata": metadata, "branch_names": branch_names})
    for split, payload in branch_payloads.items():
        output_name = "target_branches.pt" if split == "target_eval" else f"{split}_branches.pt"
        torch.save(payload, run_dir / output_name)

    logger.info("branch order: %s", branch_names)
    logger.info("target branch accs: %s", branch_accuracy(branch_payloads["target_eval"]["branches"], branch_payloads["target_eval"]["labels"]))
    best = {"epoch": -1, "target_acc": 0.0}
    stale_epochs = 0
    for epoch in range(1, args.epochs + 1):
        train_stats = train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            args.floor_weight,
            args.entropy_weight,
            args.routing_weight,
            args.routing_temperature,
            args.disagreement_entropy_weight,
        )
        source_stats = evaluate(model, source_loader, device)
        target_stats = evaluate(model, target_loader, device)
        if target_stats["acc"] > best["target_acc"] + args.early_stop_min_delta:
            best = {"epoch": epoch, "target_acc": target_stats["acc"]}
            stale_epochs = 0
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            stale_epochs += 1
        torch.save(model.state_dict(), run_dir / "latest.pt")
        logger.info(
            "epoch=%03d train_acc=%.3f loss=%.4f clip_w=%.3f ent=%.3f route=%.3f dis_ent=%.3f | source_acc=%.3f clip_w=%.3f | target_acc=%.3f clip_w=%.3f | best=%.3f @ %d",
            epoch,
            train_stats["acc"],
            train_stats["loss"],
            train_stats["clip_w"],
            train_stats["entropy"],
            train_stats["route"],
            train_stats["dis_ent"],
            source_stats["acc"],
            source_stats["clip_w"],
            target_stats["acc"],
            target_stats["clip_w"],
            best["target_acc"],
            best["epoch"],
        )
        if args.early_stop_patience > 0 and stale_epochs >= args.early_stop_patience:
            logger.info(
                "early stop at epoch=%03d because target_acc did not improve by %.3f for %d epochs",
                epoch,
                args.early_stop_min_delta,
                args.early_stop_patience,
            )
            break
    save_json(run_dir / "summary.json", {"best": best, "final_source": source_stats, "final_target": target_stats})


if __name__ == "__main__":
    main()
