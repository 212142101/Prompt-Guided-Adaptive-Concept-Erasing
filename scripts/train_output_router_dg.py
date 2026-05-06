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

from residual_clip.attention import OutputReliabilityRouter
from residual_clip.branches import BranchLogitDataset
from residual_clip.config import ExperimentConfig
from residual_clip.io import load_metadata, run_dir as build_run_dir
from residual_clip.utils import accuracy_from_logits, ensure_dir, save_json, set_seed, setup_logger


BRANCH_NAMES = ["vanilla_clip", "source_prompt", "free_expert", "text_expert"]


def parse_branch_indices(value: str) -> list[int]:
    indices = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not indices:
        raise ValueError("--branch_indices cannot be empty")
    if min(indices) < 0 or max(indices) >= len(BRANCH_NAMES):
        raise ValueError(f"--branch_indices must be within 0..{len(BRANCH_NAMES) - 1}")
    return indices


def subset_payload(payload: dict, branch_indices: list[int]) -> dict:
    return {
        "features": payload["features"],
        "labels": payload["labels"],
        "branches": payload["branches"][:, branch_indices, :],
    }


def load_payloads(args, branch_indices: list[int]) -> tuple[dict, dict[str, dict]]:
    branch_dir = build_run_dir(args.output_root, args.dataset, args.target_domain, args.clip_type, tag=args.branch_source_tag)
    source_train = torch.load(branch_dir / "source_train_branches.pt", map_location="cpu")
    source_eval = torch.load(branch_dir / "source_eval_branches.pt", map_location="cpu")
    target_eval = torch.load(branch_dir / "target_branches.pt", map_location="cpu")
    config = load_metadata(branch_dir / "config.json")
    metadata = config["metadata"]
    return metadata, {
        "source_train": subset_payload(source_train, branch_indices),
        "source_eval": subset_payload(source_eval, branch_indices),
        "target_eval": subset_payload(target_eval, branch_indices),
    }


def branch_accuracy(branches: torch.Tensor, labels: torch.Tensor) -> list[float]:
    return [accuracy_from_logits(branches[:, idx, :], labels) for idx in range(branches.size(1))]


def branch_oracle_targets(branches: torch.Tensor, labels: torch.Tensor, temperature: float) -> torch.Tensor:
    """Source-label supervision for the router, without target-domain labels.

    Branches that predict the source label correctly get the strongest signal;
    the true-class probability breaks ties and keeps the target soft.
    """
    probs = F.softmax(branches, dim=-1)
    label_index = labels.view(-1, 1, 1).expand(-1, branches.size(1), 1)
    true_prob = probs.gather(dim=-1, index=label_index).squeeze(-1)
    correct = branches.argmax(dim=-1).eq(labels.view(-1, 1)).float()
    scores = correct + true_prob
    return F.softmax(scores / max(temperature, 1e-6), dim=1)


def expected_calibration_error(logits: torch.Tensor, labels: torch.Tensor, n_bins: int = 10) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    confidence, preds = probs.max(dim=-1)
    correctness = preds.eq(labels).float()
    ece = logits.new_tensor(0.0)
    for idx in range(n_bins):
        low = idx / n_bins
        high = (idx + 1) / n_bins
        if idx == n_bins - 1:
            mask = confidence.ge(low) & confidence.le(high)
        else:
            mask = confidence.ge(low) & confidence.lt(high)
        if mask.any():
            ece = ece + mask.float().mean() * (confidence[mask].mean() - correctness[mask].mean()).abs()
    return ece


def calibration_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    confidence, preds = probs.max(dim=-1)
    correctness = preds.eq(labels).float()
    return F.binary_cross_entropy(confidence.clamp(1e-6, 1.0 - 1e-6), correctness)


def router_loss(logits, weights, branches, labels, args):
    ce = F.cross_entropy(logits, labels)
    sample_weights = weights[:, :, 0]
    entropy = -(sample_weights.clamp_min(1e-8) * sample_weights.clamp_min(1e-8).log()).sum(dim=1).mean()
    weight_l2 = sample_weights.pow(2).mean()
    oracle_targets = branch_oracle_targets(branches, labels, temperature=args.routing_temperature)
    route = -(oracle_targets * sample_weights.clamp_min(1e-8).log()).sum(dim=1).mean()
    calib = calibration_loss(logits, labels)
    ref_kl = F.kl_div(
        F.log_softmax(logits, dim=-1),
        F.softmax(branches[:, 0, :].detach(), dim=-1),
        reduction="batchmean",
    )
    loss = (
        ce
        + args.routing_weight * route
        + args.calibration_weight * calib
        - args.entropy_weight * entropy
        + args.weight_l2 * weight_l2
        + args.ref_kl_weight * ref_kl
    )
    return loss, {"ce": ce.item(), "route": route.item(), "calib": calib.item(), "entropy": entropy.item(), "ref_kl": ref_kl.item()}


def train_epoch(model, loader, optimizer, device, args):
    model.train()
    totals = {"loss": 0.0, "acc": 0.0, "ce": 0.0, "route": 0.0, "calib": 0.0, "entropy": 0.0, "ref_kl": 0.0}
    total = 0
    for features, labels, branches in loader:
        features = features.to(device)
        labels = labels.to(device)
        branches = branches.to(device)
        logits, weights = model(features, branches)
        loss, loss_parts = router_loss(logits, weights, branches, labels, args)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        batch_size = labels.numel()
        total += batch_size
        totals["loss"] += loss.item() * batch_size
        totals["acc"] += accuracy_from_logits(logits.detach(), labels) * batch_size
        for key, value in loss_parts.items():
            totals[key] += value * batch_size
    return {key: value / max(total, 1) for key, value in totals.items()}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    totals = {"acc": 0.0, "ece": 0.0}
    weight_sum = None
    total = 0
    for features, labels, branches in loader:
        features = features.to(device)
        labels = labels.to(device)
        branches = branches.to(device)
        logits, weights = model(features, branches)
        batch_size = labels.numel()
        total += batch_size
        totals["acc"] += accuracy_from_logits(logits, labels) * batch_size
        totals["ece"] += expected_calibration_error(logits, labels).item() * batch_size
        mean_weights = weights.mean(dim=2).sum(dim=0).detach().cpu()
        weight_sum = mean_weights if weight_sum is None else weight_sum + mean_weights
    stats = {key: value / max(total, 1) for key, value in totals.items()}
    stats["weights"] = (weight_sum / max(total, 1)).tolist()
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=ExperimentConfig.dataset)
    parser.add_argument("--target_domain", default=ExperimentConfig.target_domain)
    parser.add_argument("--output_root", default=ExperimentConfig.output_root)
    parser.add_argument("--clip_type", default=ExperimentConfig.clip_type)
    parser.add_argument("--branch_source_tag", default="attention_fusion")
    parser.add_argument("--tag", default="output_router")
    parser.add_argument("--branch_indices", default="0,1,2,3")
    parser.add_argument("--train_batch_size", type=int, default=ExperimentConfig.train_batch_size)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--score_temperature", type=float, default=0.1)
    parser.add_argument("--branch_dropout", type=float, default=0.0)
    parser.add_argument("--entropy_weight", type=float, default=0.0)
    parser.add_argument("--routing_weight", type=float, default=0.0)
    parser.add_argument("--routing_temperature", type=float, default=0.25)
    parser.add_argument("--calibration_weight", type=float, default=0.0)
    parser.add_argument("--weight_l2", type=float, default=0.0)
    parser.add_argument("--ref_kl_weight", type=float, default=0.0)
    parser.add_argument("--selection_calibration_weight", type=float, default=0.0)
    parser.add_argument("--early_stop_patience", type=int, default=10)
    parser.add_argument("--early_stop_min_delta", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=ExperimentConfig.seed)
    parser.add_argument("--device", default=ExperimentConfig.device)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    branch_indices = parse_branch_indices(args.branch_indices)
    selected_names = [BRANCH_NAMES[idx] for idx in branch_indices]
    metadata, payloads = load_payloads(args, branch_indices)

    loaders = {
        split: DataLoader(BranchLogitDataset(payload), batch_size=args.train_batch_size, shuffle=(split == "source_train"))
        for split, payload in payloads.items()
    }
    feature_dim = payloads["source_train"]["features"].shape[1]
    num_classes = len(metadata["class_names"])
    model = OutputReliabilityRouter(
        feature_dim=feature_dim,
        num_classes=num_classes,
        num_branches=len(branch_indices),
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        score_temperature=args.score_temperature,
        branch_dropout=args.branch_dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    run_dir = ensure_dir(build_run_dir(args.output_root, args.dataset, args.target_domain, args.clip_type, tag=args.tag))
    logger = setup_logger(run_dir / "train.log")
    save_json(run_dir / "config.json", vars(args) | {"metadata": metadata, "branch_names": selected_names})
    logger.info("selected branches: %s", selected_names)
    logger.info(
        "target branch accs: %s",
        branch_accuracy(payloads["target_eval"]["branches"], payloads["target_eval"]["labels"]),
    )

    best = {"epoch": -1, "source_acc": 0.0, "source_ece": 0.0, "target_acc": 0.0, "score": -1e9}
    stale_epochs = 0
    final_source = final_target = None
    for epoch in range(1, args.epochs + 1):
        train_stats = train_epoch(model, loaders["source_train"], optimizer, device, args)
        source_stats = evaluate(model, loaders["source_eval"], device)
        target_stats = evaluate(model, loaders["target_eval"], device)
        final_source, final_target = source_stats, target_stats
        selection_score = source_stats["acc"] - args.selection_calibration_weight * source_stats["ece"]
        if selection_score > best["score"] + args.early_stop_min_delta:
            best = {
                "epoch": epoch,
                "source_acc": source_stats["acc"],
                "source_ece": source_stats["ece"],
                "target_acc": target_stats["acc"],
                "score": selection_score,
            }
            stale_epochs = 0
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            stale_epochs += 1
        torch.save(model.state_dict(), run_dir / "latest.pt")
        logger.info(
            "epoch=%03d train_acc=%.3f loss=%.4f ce=%.4f route=%.4f calib=%.4f | source_acc=%.3f ece=%.3f weights=%s | target_acc=%.3f weights=%s | best_score=%.3f source=%.3f target=%.3f @ %d",
            epoch,
            train_stats["acc"],
            train_stats["loss"],
            train_stats["ce"],
            train_stats["route"],
            train_stats["calib"],
            source_stats["acc"],
            source_stats["ece"],
            [round(v, 4) for v in source_stats["weights"]],
            target_stats["acc"],
            [round(v, 4) for v in target_stats["weights"]],
            best["score"],
            best["source_acc"],
            best["target_acc"],
            best["epoch"],
        )
        if args.early_stop_patience > 0 and stale_epochs >= args.early_stop_patience:
            logger.info("early stop at epoch=%03d", epoch)
            break

    save_json(
        run_dir / "summary.json",
        {"best": best, "final_source": final_source, "final_target": final_target, "branch_names": selected_names},
    )
    logger.info(
        "Done. Best score %.3f with source acc %.3f/ece %.3f and target acc %.3f @ epoch %d",
        best["score"],
        best["source_acc"],
        best["source_ece"],
        best["target_acc"],
        best["epoch"],
    )


if __name__ == "__main__":
    main()
