#!/usr/bin/env python
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from residual_clip.attention import OutputReliabilityRouter
from residual_clip.config import ExperimentConfig
from residual_clip.io import run_dir as build_run_dir
from residual_clip.utils import accuracy_from_logits, ensure_dir, save_json, set_seed, setup_logger

from train_output_router_dg import (
    BRANCH_NAMES,
    branch_accuracy,
    branch_prior_from_accuracy,
    hard_select_logits,
    load_payloads,
    parse_branch_indices,
    reliability_router_loss,
    router_loss,
    selection_score,
)


def require_domains(payloads: dict[str, dict]) -> None:
    missing = [name for name, payload in payloads.items() if "domains" not in payload]
    if missing:
        joined = ", ".join(missing)
        raise SystemExit(
            f"branch payloads are missing domain ids for: {joined}. "
            "Regenerate branch logits with the current train_attention_fusion_dg.py, "
            "or use a --branch_source_tag whose *_branches.pt files contain 'domains'."
        )


def indices_by_domain(domains: torch.Tensor) -> dict[int, torch.Tensor]:
    return {int(domain.item()): torch.where(domains.eq(domain))[0] for domain in domains.unique(sorted=True)}


def sample_from_pool(pool: torch.Tensor, batch_size: int, device: torch.device) -> torch.Tensor:
    if pool.numel() == 0:
        raise ValueError("cannot sample from an empty domain pool")
    picks = torch.randint(pool.numel(), (batch_size,), device=device)
    return pool.to(device)[picks]


def batch_from_indices(payload: dict, indices: torch.Tensor, device: torch.device):
    cpu_indices = indices.detach().cpu()
    return (
        payload["features"][cpu_indices].float().to(device),
        payload["labels"][cpu_indices].long().to(device),
        payload["branches"][cpu_indices].float().to(device),
        payload["domains"][cpu_indices].long().to(device),
    )


def combine_loss(model, features, labels, branches, domains, args):
    if args.objective == "reliability":
        logits, weights = hard_select_logits(model, features, branches)
        loss, parts = reliability_router_loss(model, features, branches, labels, domains, args)
    else:
        logits, weights = model(features, branches)
        loss, parts = router_loss(model, features, logits, weights, branches, labels, domains, args)
    return loss, logits, weights, parts


def average_parts(left: dict, right: dict, query_weight: float) -> dict:
    out = {}
    denom = 1.0 + query_weight
    for key in sorted(set(left) | set(right)):
        out[key] = (left.get(key, 0.0) + query_weight * right.get(key, 0.0)) / denom
    return out


def train_meta_epoch(model, payload: dict, optimizer, device: torch.device, args):
    model.train()
    domain_map = indices_by_domain(payload["domains"])
    domain_ids = sorted(domain_map)
    if len(domain_ids) < 2:
        raise SystemExit("meta-router needs at least two source domains for leave-one-domain episodes")

    all_indices = torch.arange(payload["labels"].numel())
    steps = args.steps_per_epoch
    if steps <= 0:
        steps = math.ceil(payload["labels"].numel() / max(args.support_batch_size, 1))

    totals = {"loss": 0.0, "support_acc": 0.0, "query_acc": 0.0, "ce": 0.0, "route": 0.0, "calib": 0.0, "rank": 0.0}
    for step in range(steps):
        heldout_domain = domain_ids[step % len(domain_ids)] if args.episode_order == "cycle" else domain_ids[torch.randint(len(domain_ids), (1,)).item()]
        query_pool = domain_map[heldout_domain]
        support_mask = payload["domains"].ne(heldout_domain)
        support_pool = all_indices[support_mask]

        support_idx = sample_from_pool(support_pool, args.support_batch_size, device)
        query_idx = sample_from_pool(query_pool, args.query_batch_size, device)

        support = batch_from_indices(payload, support_idx, device)
        query = batch_from_indices(payload, query_idx, device)

        support_loss, support_logits, _, support_parts = combine_loss(model, support[0], support[1], support[2], support[3], args)
        query_loss, query_logits, _, query_parts = combine_loss(model, query[0], query[1], query[2], query[3], args)
        loss = support_loss + args.meta_query_weight * query_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        parts = average_parts(support_parts, query_parts, args.meta_query_weight)
        totals["loss"] += loss.item()
        totals["support_acc"] += accuracy_from_logits(support_logits.detach(), support[1])
        totals["query_acc"] += accuracy_from_logits(query_logits.detach(), query[1])
        totals["ce"] += parts.get("ce", 0.0)
        totals["route"] += parts.get("route", 0.0)
        totals["calib"] += parts.get("calib", 0.0)
        totals["rank"] += parts.get("rank", 0.0)

    return {key: value / max(steps, 1) for key, value in totals.items()}


@torch.no_grad()
def evaluate_payload(model, payload: dict, device: torch.device, args):
    model.eval()
    totals = {"acc": 0.0, "ece": 0.0}
    domain_correct: dict[int, float] = {}
    domain_total: dict[int, int] = {}
    weight_sum = None
    total = 0
    batch_size = args.eval_batch_size
    for start in range(0, payload["labels"].numel(), batch_size):
        stop = min(start + batch_size, payload["labels"].numel())
        indices = torch.arange(start, stop)
        features, labels, branches, domains = batch_from_indices(payload, indices, device)
        if args.objective == "reliability":
            logits, weights = hard_select_logits(model, features, branches)
        else:
            logits, weights = model(features, branches)
        preds = logits.argmax(dim=-1)
        n = labels.numel()
        total += n
        totals["acc"] += accuracy_from_logits(logits, labels) * n
        totals["ece"] += expected_calibration_error(logits, labels).item() * n
        for domain_id in domains.unique().tolist():
            mask = domains.eq(domain_id)
            domain_correct[int(domain_id)] = domain_correct.get(int(domain_id), 0.0) + preds[mask].eq(labels[mask]).float().sum().item()
            domain_total[int(domain_id)] = domain_total.get(int(domain_id), 0) + int(mask.sum().item())
        mean_weights = weights.mean(dim=2).sum(dim=0).detach().cpu()
        weight_sum = mean_weights if weight_sum is None else weight_sum + mean_weights

    stats = {key: value / max(total, 1) for key, value in totals.items()}
    stats["weights"] = (weight_sum / max(total, 1)).tolist() if weight_sum is not None else []
    if domain_total:
        per_domain = {str(k): domain_correct[k] / max(domain_total[k], 1) * 100.0 for k in sorted(domain_total)}
        stats["domain_acc"] = per_domain
        stats["balanced_acc"] = sum(per_domain.values()) / len(per_domain)
        stats["worst_domain_acc"] = min(per_domain.values())
    return stats


def expected_calibration_error(logits: torch.Tensor, labels: torch.Tensor, n_bins: int = 10) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    confidence, preds = probs.max(dim=-1)
    correctness = preds.eq(labels).float()
    ece = logits.new_tensor(0.0)
    for idx in range(n_bins):
        low = idx / n_bins
        high = (idx + 1) / n_bins
        mask = confidence.ge(low) & (confidence.le(high) if idx == n_bins - 1 else confidence.lt(high))
        if mask.any():
            ece = ece + mask.float().mean() * (confidence[mask].mean() - correctness[mask].mean()).abs()
    return ece


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=ExperimentConfig.dataset)
    parser.add_argument("--target_domain", default=ExperimentConfig.target_domain)
    parser.add_argument("--output_root", default=ExperimentConfig.output_root)
    parser.add_argument("--clip_type", default=ExperimentConfig.clip_type)
    parser.add_argument("--branch_source_tag", default="attention_fusion")
    parser.add_argument("--tag", default="meta_output_router")
    parser.add_argument("--branch_indices", default="0,1,2,3")
    parser.add_argument("--support_batch_size", type=int, default=512)
    parser.add_argument("--query_batch_size", type=int, default=256)
    parser.add_argument("--eval_batch_size", type=int, default=1024)
    parser.add_argument("--steps_per_epoch", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--score_temperature", type=float, default=0.15)
    parser.add_argument("--branch_dropout", type=float, default=0.1)
    parser.add_argument("--select_margin", type=float, default=0.0)
    parser.add_argument("--topk_fusion", type=int, default=1)
    parser.add_argument("--ranking_weight", type=float, default=0.25)
    parser.add_argument("--ranking_margin", type=float, default=0.25)
    parser.add_argument("--episode_order", choices=["cycle", "random"], default="cycle")
    parser.add_argument("--meta_query_weight", type=float, default=1.0)
    parser.add_argument("--objective", choices=["fusion", "reliability"], default="fusion")
    parser.add_argument("--ce_weight", type=float, default=1.0)
    parser.add_argument("--reliability_weight", type=float, default=1.0)
    parser.add_argument("--domain_balance_weight", type=float, default=1.0)
    parser.add_argument("--routing_weight", type=float, default=1.0)
    parser.add_argument("--routing_temperature", type=float, default=0.15)
    parser.add_argument("--calibration_weight", type=float, default=0.0)
    parser.add_argument("--weight_l2", type=float, default=0.0)
    parser.add_argument("--ref_kl_weight", type=float, default=0.0)
    parser.add_argument("--entropy_weight", type=float, default=0.0)
    parser.add_argument("--selection_calibration_weight", type=float, default=0.0)
    parser.add_argument("--selection_metric", choices=["acc", "balanced_acc", "worst_domain_acc"], default="balanced_acc")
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
    require_domains(payloads)
    branch_prior = branch_prior_from_accuracy(payloads["source_eval"]["branches"], payloads["source_eval"]["labels"], clip_penalty=0.4)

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
        select_margin=args.select_margin,
        topk_fusion=args.topk_fusion,
        branch_prior=branch_prior,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    run_dir = ensure_dir(build_run_dir(args.output_root, args.dataset, args.target_domain, args.clip_type, tag=args.tag))
    logger = setup_logger(run_dir / "train.log")
    domain_ids = sorted(indices_by_domain(payloads["source_train"]["domains"]))
    config = vars(args) | {"metadata": metadata, "branch_names": selected_names, "meta_domain_ids": domain_ids}
    save_json(run_dir / "config.json", config)
    logger.info("selected branches: %s", selected_names)
    logger.info("source meta domain ids: %s", domain_ids)
    logger.info("target branch accs: %s", branch_accuracy(payloads["target_eval"]["branches"], payloads["target_eval"]["labels"]))

    best = {"epoch": -1, "source_acc": 0.0, "source_ece": 0.0, "target_acc": 0.0, "score": -1e9}
    stale_epochs = 0
    final_source = final_target = None
    for epoch in range(1, args.epochs + 1):
        train_stats = train_meta_epoch(model, payloads["source_train"], optimizer, device, args)
        source_stats = evaluate_payload(model, payloads["source_eval"], device, args)
        target_stats = evaluate_payload(model, payloads["target_eval"], device, args)
        final_source, final_target = source_stats, target_stats
        score = selection_score(source_stats, args)
        if score > best["score"] + args.early_stop_min_delta:
            best = {
                "epoch": epoch,
                "source_acc": source_stats["acc"],
                "source_ece": source_stats["ece"],
                "target_acc": target_stats["acc"],
                "score": score,
                "selection_metric": args.selection_metric,
                "source_balanced_acc": source_stats.get("balanced_acc"),
                "source_worst_domain_acc": source_stats.get("worst_domain_acc"),
            }
            stale_epochs = 0
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            stale_epochs += 1
        torch.save(model.state_dict(), run_dir / "latest.pt")
        logger.info(
            "epoch=%03d support_acc=%.3f query_acc=%.3f loss=%.4f ce=%.4f route=%.4f calib=%.4f rank=%.4f | source_acc=%.3f bal=%.3f worst=%.3f weights=%s | target_acc=%.3f weights=%s | best_score=%.3f source=%.3f target=%.3f @ %d",
            epoch,
            train_stats["support_acc"],
            train_stats["query_acc"],
            train_stats["loss"],
            train_stats["ce"],
            train_stats["route"],
            train_stats["calib"],
            train_stats["rank"],
            source_stats["acc"],
            source_stats.get("balanced_acc", source_stats["acc"]),
            source_stats.get("worst_domain_acc", source_stats["acc"]),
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
        {
            "best": best,
            "final_source": final_source,
            "final_target": final_target,
            "branch_names": selected_names,
            "meta_domain_ids": domain_ids,
        },
    )
    logger.info("Done. Best score %.3f with source acc %.3f/ece %.3f and target acc %.3f @ epoch %d", best["score"], best["source_acc"], best["source_ece"], best["target_acc"], best["epoch"])


if __name__ == "__main__":
    main()
