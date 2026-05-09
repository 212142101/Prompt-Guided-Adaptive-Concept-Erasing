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


BRANCH_NAMES = ["vanilla_clip", "source_prompt", "free_expert", "text_expert", "corrected_residual"]


def parse_branch_indices(value: str) -> list[int]:
    indices = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not indices:
        raise ValueError("--branch_indices cannot be empty")
    if min(indices) < 0 or max(indices) >= len(BRANCH_NAMES):
        raise ValueError(f"--branch_indices must be within 0..{len(BRANCH_NAMES) - 1}")
    return indices


def subset_payload(payload: dict, branch_indices: list[int]) -> dict:
    subset = {
        "features": payload["features"],
        "labels": payload["labels"],
        "branches": payload["branches"][:, branch_indices, :],
    }
    if "domains" in payload:
        subset["domains"] = payload["domains"]
    return subset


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


def branch_prior_from_accuracy(branches: torch.Tensor, labels: torch.Tensor, clip_penalty: float = 0.4) -> torch.Tensor:
    acc = torch.tensor(branch_accuracy(branches, labels), dtype=torch.float32)
    acc = acc.clamp(0.05, 0.95)
    prior = torch.log(acc / (1.0 - acc))
    if prior.numel() > 0:
        prior[0] = prior[0] - clip_penalty
    return prior - prior.mean()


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


def domain_balanced_weights(domains: torch.Tensor | None, reference: torch.Tensor, strength: float) -> torch.Tensor:
    weights = torch.ones_like(reference, dtype=torch.float)
    if domains is None or strength <= 0:
        return weights
    for domain_id in domains.unique():
        mask = domains.eq(domain_id)
        weights[mask] = 1.0 / mask.float().mean().clamp_min(1e-6)
    weights = weights / weights.mean().clamp_min(1e-6)
    return (1.0 - strength) + strength * weights


def calibration_loss(logits: torch.Tensor, labels: torch.Tensor, sample_weights: torch.Tensor | None = None) -> torch.Tensor:
    probs = F.softmax(logits, dim=-1)
    confidence, preds = probs.max(dim=-1)
    correctness = preds.eq(labels).float()
    loss = F.binary_cross_entropy(confidence.clamp(1e-6, 1.0 - 1e-6), correctness, reduction="none")
    if sample_weights is not None:
        loss = loss * sample_weights
    return loss.mean()


def branch_ranking_loss(
    scores: torch.Tensor,
    branches: torch.Tensor,
    labels: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
    margin: float = 0.25,
) -> torch.Tensor:
    correct = branches.argmax(dim=-1).eq(labels.view(-1, 1))
    valid = correct.any(dim=1) & (~correct).any(dim=1)
    if not valid.any():
        return scores.new_tensor(0.0)
    best_correct = scores.masked_fill(~correct, -1e4).max(dim=1).values
    best_incorrect = scores.masked_fill(correct, -1e4).max(dim=1).values
    loss = F.relu(margin - (best_correct - best_incorrect))
    if sample_weights is not None:
        loss = loss * sample_weights
    return loss[valid].mean()


def unpack_batch(batch, device):
    if len(batch) == 4:
        features, labels, branches, domains = batch
        return features.to(device), labels.to(device), branches.to(device), domains.to(device)
    features, labels, branches = batch
    return features.to(device), labels.to(device), branches.to(device), None


def router_loss(model, features, logits, weights, branches, labels, domains, args):
    sample_balance = domain_balanced_weights(domains, labels, args.domain_balance_weight)
    ce = (F.cross_entropy(logits, labels, reduction="none") * sample_balance).mean()
    sample_weights = weights[:, :, 0]
    entropy = -(sample_weights.clamp_min(1e-8) * sample_weights.clamp_min(1e-8).log()).sum(dim=1).mean()
    weight_l2 = sample_weights.pow(2).mean()
    oracle_targets = branch_oracle_targets(branches, labels, temperature=args.routing_temperature)
    route_per_sample = -(oracle_targets * sample_weights.clamp_min(1e-8).log()).sum(dim=1)
    route = (route_per_sample * sample_balance).mean()
    calib = calibration_loss(logits, labels, sample_balance)
    ref_kl = F.kl_div(
        F.log_softmax(logits, dim=-1),
        F.softmax(branches[:, 0, :].detach(), dim=-1),
        reduction="batchmean",
    )
    ranking = branch_ranking_loss(model.score_branches(features, branches), branches, labels, sample_balance, margin=args.ranking_margin)
    loss = (
        args.ce_weight * ce
        + args.routing_weight * route
        + args.calibration_weight * calib
        + args.ranking_weight * ranking
        - args.entropy_weight * entropy
        + args.weight_l2 * weight_l2
        + args.ref_kl_weight * ref_kl
    )
    return loss, {
        "ce": ce.item(),
        "route": route.item(),
        "calib": calib.item(),
        "rank": ranking.item(),
        "entropy": entropy.item(),
        "ref_kl": ref_kl.item(),
    }


def reliability_router_loss(model, features, branches, labels, domains, args):
    scores = model.score_branches(features, branches)
    branch_correct = branches.argmax(dim=-1).eq(labels.view(-1, 1)).float()
    sample_balance = domain_balanced_weights(domains, labels, args.domain_balance_weight).view(-1, 1)
    positive_rate = branch_correct.mean().clamp(1e-4, 1.0 - 1e-4)
    positive_weight = ((1.0 - positive_rate) / positive_rate).clamp(0.25, 4.0)
    bce = F.binary_cross_entropy_with_logits(
        scores,
        branch_correct,
        pos_weight=torch.full_like(scores, positive_weight),
        reduction="none",
    )
    bce = (bce * sample_balance).mean()
    target = branch_oracle_targets(branches, labels, temperature=args.routing_temperature)
    route = -(target * F.log_softmax(scores / max(args.score_temperature, 1e-6), dim=1)).sum(dim=1, keepdim=True)
    route = (route * sample_balance).mean()
    ranking = branch_ranking_loss(scores, branches, labels, sample_balance.squeeze(1), margin=args.ranking_margin)
    loss = args.reliability_weight * bce + args.routing_weight * route + args.ranking_weight * ranking
    return loss, {"ce": 0.0, "route": route.item(), "calib": bce.item(), "rank": ranking.item(), "entropy": 0.0, "ref_kl": 0.0}


def reliability_fusion_logits(model, features, branches, args):
    return model.reliability_fusion_logits(
        features,
        branches,
        confidence_weight=args.reliability_confidence_weight,
        margin_weight=args.reliability_margin_weight,
        entropy_weight=args.reliability_entropy_weight,
        agreement_weight=args.reliability_agreement_weight,
        clip_rescue_max=args.clip_rescue_max,
        clip_rescue_threshold=args.clip_rescue_threshold,
        clip_rescue_scale=args.clip_rescue_scale,
    )


def reliability_fusion_loss(model, features, logits, branches, labels, domains, args):
    base_loss, parts = reliability_router_loss(model, features, branches, labels, domains, args)
    sample_balance = domain_balanced_weights(domains, labels, args.domain_balance_weight)
    ce = (F.cross_entropy(logits, labels, reduction="none") * sample_balance).mean()
    parts["ce"] = ce.item()
    return base_loss + args.ce_weight * ce, parts


def hard_select_logits(model, features, branches):
    if hasattr(model, "select_logits"):
        return model.select_logits(features, branches)
    scores = model.score_branches(features, branches)
    selected = scores.argmax(dim=1)
    logits = branches[torch.arange(branches.size(0), device=branches.device), selected]
    weights = F.one_hot(selected, num_classes=branches.size(1)).float()
    weights = weights.unsqueeze(-1).expand(-1, -1, branches.size(-1))
    return logits, weights


def train_epoch(model, loader, optimizer, device, args):
    model.train()
    totals = {"loss": 0.0, "acc": 0.0, "ce": 0.0, "route": 0.0, "calib": 0.0, "rank": 0.0, "entropy": 0.0, "ref_kl": 0.0}
    total = 0
    for batch in loader:
        features, labels, branches, domains = unpack_batch(batch, device)
        if args.objective == "reliability":
            logits, weights = hard_select_logits(model, features, branches)
            loss, loss_parts = reliability_router_loss(model, features, branches, labels, domains, args)
        elif args.objective == "reliability_fusion":
            logits, weights = reliability_fusion_logits(model, features, branches, args)
            loss, loss_parts = reliability_fusion_loss(model, features, logits, branches, labels, domains, args)
        else:
            logits, weights = model(features, branches)
            loss, loss_parts = router_loss(model, features, logits, weights, branches, labels, domains, args)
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
def evaluate(model, loader, device, args):
    model.eval()
    totals = {"acc": 0.0, "ece": 0.0, "oracle_acc": 0.0}
    domain_correct: dict[int, float] = {}
    domain_total: dict[int, int] = {}
    weight_sum = None
    total = 0
    for batch in loader:
        features, labels, branches, domains = unpack_batch(batch, device)
        if args.objective == "reliability":
            logits, weights = hard_select_logits(model, features, branches)
        elif args.objective == "reliability_fusion":
            logits, weights = reliability_fusion_logits(model, features, branches, args)
        else:
            logits, weights = model(features, branches)
        preds = logits.argmax(dim=-1)
        oracle_correct = branches.argmax(dim=-1).eq(labels.view(-1, 1)).any(dim=1)
        batch_size = labels.numel()
        total += batch_size
        totals["acc"] += accuracy_from_logits(logits, labels) * batch_size
        totals["ece"] += expected_calibration_error(logits, labels).item() * batch_size
        totals["oracle_acc"] += oracle_correct.float().mean().item() * 100.0 * batch_size
        if domains is not None:
            for domain_id in domains.unique().tolist():
                mask = domains.eq(domain_id)
                domain_correct[int(domain_id)] = domain_correct.get(int(domain_id), 0.0) + preds[mask].eq(labels[mask]).float().sum().item()
                domain_total[int(domain_id)] = domain_total.get(int(domain_id), 0) + int(mask.sum().item())
        mean_weights = weights.mean(dim=2).sum(dim=0).detach().cpu()
        weight_sum = mean_weights if weight_sum is None else weight_sum + mean_weights
    stats = {key: value / max(total, 1) for key, value in totals.items()}
    stats["oracle_gap"] = stats["oracle_acc"] - stats["acc"]
    stats["weights"] = (weight_sum / max(total, 1)).tolist()
    if domain_total:
        per_domain = {str(k): domain_correct[k] / max(domain_total[k], 1) * 100.0 for k in sorted(domain_total)}
        stats["domain_acc"] = per_domain
        stats["balanced_acc"] = sum(per_domain.values()) / len(per_domain)
        stats["worst_domain_acc"] = min(per_domain.values())
    return stats


def selection_score(stats: dict, args) -> float:
    if args.selection_metric == "balanced_acc" and "balanced_acc" in stats:
        base = stats["balanced_acc"]
    elif args.selection_metric == "worst_domain_acc" and "worst_domain_acc" in stats:
        base = stats["worst_domain_acc"]
    else:
        base = stats["acc"]
    return base - args.selection_calibration_weight * stats["ece"] - args.selection_oracle_gap_weight * stats.get("oracle_gap", 0.0)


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
    parser.add_argument("--select_margin", type=float, default=0.0)
    parser.add_argument("--topk_fusion", type=int, default=1)
    parser.add_argument("--ranking_weight", type=float, default=0.25)
    parser.add_argument("--ranking_margin", type=float, default=0.25)
    parser.add_argument("--entropy_weight", type=float, default=0.0)
    parser.add_argument("--objective", choices=["fusion", "reliability", "reliability_fusion"], default="fusion")
    parser.add_argument("--ce_weight", type=float, default=1.0)
    parser.add_argument("--reliability_weight", type=float, default=1.0)
    parser.add_argument("--domain_balance_weight", type=float, default=1.0)
    parser.add_argument("--routing_weight", type=float, default=1.0)
    parser.add_argument("--routing_temperature", type=float, default=0.25)
    parser.add_argument("--calibration_weight", type=float, default=0.0)
    parser.add_argument("--weight_l2", type=float, default=0.0)
    parser.add_argument("--ref_kl_weight", type=float, default=0.0)
    parser.add_argument("--selection_calibration_weight", type=float, default=0.0)
    parser.add_argument("--selection_oracle_gap_weight", type=float, default=0.0)
    parser.add_argument("--reliability_confidence_weight", type=float, default=0.5)
    parser.add_argument("--reliability_margin_weight", type=float, default=0.5)
    parser.add_argument("--reliability_entropy_weight", type=float, default=0.5)
    parser.add_argument("--reliability_agreement_weight", type=float, default=0.25)
    parser.add_argument("--clip_rescue_max", type=float, default=0.0)
    parser.add_argument("--clip_rescue_threshold", type=float, default=0.2)
    parser.add_argument("--clip_rescue_scale", type=float, default=8.0)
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
    branch_prior = branch_prior_from_accuracy(payloads["source_eval"]["branches"], payloads["source_eval"]["labels"], clip_penalty=0.4)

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
        select_margin=args.select_margin,
        topk_fusion=args.topk_fusion,
        branch_prior=branch_prior,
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
        source_stats = evaluate(model, loaders["source_eval"], device, args)
        target_stats = evaluate(model, loaders["target_eval"], device, args)
        final_source, final_target = source_stats, target_stats
        score = selection_score(source_stats, args)
        if score > best["score"] + args.early_stop_min_delta:
            best = {
                "epoch": epoch,
                "source_acc": source_stats["acc"],
                "source_ece": source_stats["ece"],
                "source_oracle_acc": source_stats["oracle_acc"],
                "source_oracle_gap": source_stats["oracle_gap"],
                "target_acc": target_stats["acc"],
                "target_oracle_acc": target_stats["oracle_acc"],
                "target_oracle_gap": target_stats["oracle_gap"],
                "score": score,
                "selection_metric": args.selection_metric,
            }
            if "balanced_acc" in source_stats:
                best["source_balanced_acc"] = source_stats["balanced_acc"]
                best["source_worst_domain_acc"] = source_stats["worst_domain_acc"]
            stale_epochs = 0
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            stale_epochs += 1
        torch.save(model.state_dict(), run_dir / "latest.pt")
        logger.info(
            "epoch=%03d train_acc=%.3f loss=%.4f ce=%.4f route=%.4f calib=%.4f rank=%.4f | source_acc=%.3f oracle_gap=%.3f ece=%.3f weights=%s | target_acc=%.3f oracle_gap=%.3f weights=%s | best_score=%.3f source=%.3f target=%.3f @ %d",
            epoch,
            train_stats["acc"],
            train_stats["loss"],
            train_stats["ce"],
            train_stats["route"],
            train_stats["calib"],
            train_stats["rank"],
            source_stats["acc"],
            source_stats["oracle_gap"],
            source_stats["ece"],
            [round(v, 4) for v in source_stats["weights"]],
            target_stats["acc"],
            target_stats["oracle_gap"],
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
