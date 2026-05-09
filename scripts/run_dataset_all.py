#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from residual_clip.datasets import get_dataset_spec
from residual_clip.io import cache_dir, run_dir


def run_command(args: list[str], log_handle) -> None:
    print(" ".join(args), flush=True)
    log_handle.write(" ".join(args) + "\n")
    log_handle.flush()
    process = subprocess.Popen(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        log_handle.write(line)
        log_handle.flush()
    rc = process.wait()
    if rc != 0:
        raise RuntimeError(f"command failed with exit code {rc}: {' '.join(args)}")


def maybe_run(args: list[str], done_path: Path, log_handle, force: bool) -> None:
    if done_path.exists() and not force:
        msg = f"skip existing: {done_path}\n"
        print(msg, end="", flush=True)
        log_handle.write(msg)
        log_handle.flush()
        return
    run_command(args, log_handle)


def load_summary(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def branch_oracle_accuracy(branch_path: Path, branch_indices: list[int]) -> float:
    payload = torch.load(branch_path, map_location="cpu")
    labels = payload["labels"].long()
    branches = payload["branches"][:, branch_indices, :]
    correct = branches.argmax(dim=-1).eq(labels.view(-1, 1)).any(dim=1)
    return correct.float().mean().item() * 100.0


def accuracy_from_branch(branches: torch.Tensor, labels: torch.Tensor, branch_index: int) -> float:
    preds = branches[:, branch_index, :].argmax(dim=-1)
    return preds.eq(labels).float().mean().item() * 100.0


def payload_has_branch(branch_path: Path, branch_index: int) -> bool:
    if not branch_path.exists():
        return False
    payload = torch.load(branch_path, map_location="cpu")
    return payload["branches"].shape[1] > branch_index


def router_summary_matches(summary_path: Path, expected_branches: int) -> bool:
    if not summary_path.exists():
        return False
    summary = load_summary(summary_path)
    return len(summary.get("branch_names", [])) == expected_branches


def run_config_value(run_root: Path, key: str, value) -> bool:
    config_path = run_root / "config.json"
    if not config_path.exists():
        return False
    return load_summary(config_path).get(key) == value


def pipeline_for_domain(args, domain: str, gpu: str) -> None:
    python = sys.executable
    clip_key = args.clip_type.replace("/", "-")
    logs_root = ROOT / args.output_root / f"_{args.dataset.lower()}_all_logs"
    logs_root.mkdir(parents=True, exist_ok=True)
    log_path = logs_root / f"{domain}.log"
    device = f"cuda:{gpu}" if gpu != "cpu" else "cpu"

    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"dataset={args.dataset} target={domain} device={device} clip={args.clip_type}\n")
        selection_path = cache_dir(args.cache_root, args.dataset, domain, args.clip_type) / "prompt_selection.json"
        if args.prompt_bank == "auto":
            maybe_run(
                [
                    python,
                    "scripts/select_prompt_bank.py",
                    "--dataset",
                    args.dataset,
                    "--target_domain",
                    domain,
                    "--data_root",
                    args.data_root,
                    "--split_root",
                    args.split_root,
                    "--device",
                    device,
                    "--cache_root",
                    args.cache_root,
                    "--clip_type",
                    args.clip_type,
                    "--batch_size",
                    str(args.batch_size),
                    "--prompt_selection_metric",
                    args.prompt_selection_metric,
                ],
                selection_path,
                log,
                args.force,
            )
        maybe_run(
            [
                python,
                "scripts/cache_clip_features.py",
                "--dataset",
                args.dataset,
                "--target_domain",
                domain,
                "--data_root",
                args.data_root,
                "--split_root",
                args.split_root,
                "--device",
                device,
                "--cache_root",
                args.cache_root,
                "--clip_type",
                args.clip_type,
                "--batch_size",
                str(args.batch_size),
                "--prompt_bank",
                args.prompt_bank,
            ],
            cache_dir(args.cache_root, args.dataset, domain, args.clip_type) / "target_eval.pt",
            log,
            args.force,
        )

        expert_root = run_dir(args.output_root, args.dataset, domain, args.clip_type, tag=args.expert_tag)
        expert_force = args.force or not run_config_value(expert_root, "residual_anchor", "source_prompt")
        maybe_run(
            [
                python,
                "scripts/train_dg.py",
                "--dataset",
                args.dataset,
                "--target_domain",
                domain,
                "--model_type",
                "expert",
                "--tag",
                args.expert_tag,
                "--device",
                device,
                "--cache_root",
                args.cache_root,
                "--output_root",
                args.output_root,
                "--clip_type",
                args.clip_type,
                "--epochs",
                str(args.expert_epochs),
                "--train_batch_size",
                str(args.train_batch_size),
                "--early_stop_patience",
                str(args.early_stop_patience),
                "--lr",
                str(args.expert_lr),
            ],
            expert_root / "best.pt",
            log,
            expert_force,
        )

        text_root = run_dir(args.output_root, args.dataset, domain, args.clip_type, tag=args.text_tag)
        text_force = args.force or not run_config_value(text_root, "residual_anchor", "source_prompt")
        maybe_run(
            [
                python,
                "scripts/train_dg.py",
                "--dataset",
                args.dataset,
                "--target_domain",
                domain,
                "--model_type",
                "text",
                "--tag",
                args.text_tag,
                "--device",
                device,
                "--cache_root",
                args.cache_root,
                "--output_root",
                args.output_root,
                "--clip_type",
                args.clip_type,
                "--epochs",
                str(args.text_epochs),
                "--train_batch_size",
                str(args.train_batch_size),
                "--early_stop_patience",
                str(args.early_stop_patience),
                "--lr",
                str(args.text_lr),
            ],
            text_root / "best.pt",
            log,
            text_force,
        )

        branch_root = run_dir(args.output_root, args.dataset, domain, args.clip_type, tag=args.branch_tag)
        branch_done = branch_root / "target_branches.pt"
        branch_force = args.force or expert_force or text_force or (args.use_corrected_branch and not payload_has_branch(branch_done, 4))
        branch_cmd = [
            python,
            "scripts/train_attention_fusion_dg.py",
            "--dataset",
            args.dataset,
            "--target_domain",
            domain,
            "--device",
            device,
            "--cache_root",
            args.cache_root,
            "--output_root",
            args.output_root,
            "--clip_type",
            args.clip_type,
            "--free_checkpoint",
            str(expert_root / "best.pt"),
            "--text_checkpoint",
            str(text_root / "best.pt"),
            "--tag",
            args.branch_tag,
            "--epochs",
            "1",
            "--train_batch_size",
            str(args.train_batch_size),
            "--floor_weight",
            "0.0",
            "--entropy_weight",
            "0.0",
            "--clip_prior_bias",
            "0.0",
            "--score_temperature",
            "0.05",
            "--routing_weight",
            "0.0",
            "--disagreement_entropy_weight",
            "0.0",
            "--router_type",
            "confidence",
            "--corrected_alpha",
            str(args.corrected_alpha),
            "--corrected_beta",
            str(args.corrected_beta),
            "--corrected_gate",
            str(args.corrected_gate),
        ]
        if not args.use_corrected_branch:
            branch_cmd.append("--no_corrected_branch")
        maybe_run(
            branch_cmd,
            branch_done,
            log,
            branch_force,
        )

        all_indices = "0,1,2,3,4" if args.use_corrected_branch else "0,1,2,3"
        no_clip_indices = "1,2,3,4" if args.use_corrected_branch else "1,2,3"
        for tag, branch_indices in [
            (args.router_all4_tag, all_indices),
            (args.router_no_clip_tag, no_clip_indices),
        ]:
            router_root = run_dir(args.output_root, args.dataset, domain, args.clip_type, tag=tag)
            expected_branches = len([item for item in branch_indices.split(",") if item])
            router_summary = router_root / "summary.json"
            router_script = "scripts/train_meta_router_dg.py" if args.router_trainer == "meta" else "scripts/train_output_router_dg.py"
            batch_arg = "--support_batch_size" if args.router_trainer == "meta" else "--train_batch_size"
            router_cmd = [
                python,
                router_script,
                "--dataset",
                args.dataset,
                "--target_domain",
                domain,
                "--device",
                device,
                "--output_root",
                args.output_root,
                "--clip_type",
                args.clip_type,
                "--branch_source_tag",
                args.branch_tag,
                "--tag",
                tag,
                "--branch_indices",
                branch_indices,
                "--epochs",
                str(args.router_epochs),
                batch_arg,
                str(args.train_batch_size),
                "--score_temperature",
                str(args.router_score_temperature),
                "--branch_dropout",
                str(args.router_branch_dropout),
                "--select_margin",
                str(args.router_select_margin),
                "--topk_fusion",
                str(args.router_topk_fusion),
                "--objective",
                args.router_objective,
                "--routing_weight",
                str(args.router_routing_weight),
                "--ranking_weight",
                str(args.router_ranking_weight),
                "--domain_balance_weight",
                str(args.router_domain_balance_weight),
                "--routing_temperature",
                str(args.router_routing_temperature),
                "--entropy_weight",
                str(args.router_entropy_weight),
                "--selection_metric",
                args.router_selection_metric,
                "--early_stop_patience",
                str(args.router_early_stop_patience),
            ]
            if args.router_trainer == "meta":
                router_cmd += [
                    "--query_batch_size",
                    str(args.router_query_batch_size),
                    "--meta_query_weight",
                    str(args.router_meta_query_weight),
                    "--steps_per_epoch",
                    str(args.router_steps_per_epoch),
                ]
            else:
                router_cmd += [
                    "--selection_oracle_gap_weight",
                    str(args.router_selection_oracle_gap_weight),
                    "--reliability_confidence_weight",
                    str(args.router_reliability_confidence_weight),
                    "--reliability_margin_weight",
                    str(args.router_reliability_margin_weight),
                    "--reliability_entropy_weight",
                    str(args.router_reliability_entropy_weight),
                    "--reliability_agreement_weight",
                    str(args.router_reliability_agreement_weight),
                    "--clip_rescue_max",
                    str(args.router_clip_rescue_max if branch_indices.startswith("0,") else 0.0),
                    "--clip_rescue_threshold",
                    str(args.router_clip_rescue_threshold),
                    "--clip_rescue_scale",
                    str(args.router_clip_rescue_scale),
                ]
            maybe_run(
                router_cmd,
                router_summary,
                log,
                args.force or branch_force or not router_summary_matches(router_summary, expected_branches),
            )

    print(f"{args.dataset} {domain} finished. log: {log_path}", flush=True)


def collect_table(args, domains: list[str]) -> list[dict]:
    rows = []
    for domain in domains:
        expert_dir = run_dir(args.output_root, args.dataset, domain, args.clip_type, tag=args.expert_tag)
        text_dir = run_dir(args.output_root, args.dataset, domain, args.clip_type, tag=args.text_tag)
        all4_dir = run_dir(args.output_root, args.dataset, domain, args.clip_type, tag=args.router_all4_tag)
        no_clip_dir = run_dir(args.output_root, args.dataset, domain, args.clip_type, tag=args.router_no_clip_tag)
        branch_dir = run_dir(args.output_root, args.dataset, domain, args.clip_type, tag=args.branch_tag)
        expert = load_summary(expert_dir / "summary.json")
        text = load_summary(text_dir / "summary.json")
        all4 = load_summary(all4_dir / "summary.json")
        no_clip = load_summary(no_clip_dir / "summary.json")
        branch_path = branch_dir / "target_branches.pt"
        branch_payload = torch.load(branch_path, map_location="cpu")
        branches = branch_payload["branches"]
        labels = branch_payload["labels"].long()
        all_indices = list(range(branches.shape[1]))
        no_clip_indices = list(range(1, branches.shape[1]))
        corrected_acc = accuracy_from_branch(branches, labels, 4) if branches.shape[1] > 4 else None
        rows.append(
            {
                "target_domain": domain,
                "clip": expert["final_target"]["clip"],
                "source_prompt": expert["final_target"]["source_prompt"],
                "free_expert": expert["best"]["target_residual"],
                "text_expert": text["best"]["target_residual"],
                "corrected_residual": corrected_acc,
                "router_all4": all4["best"]["target_acc"],
                "router_no_clip": no_clip["best"]["target_acc"],
                "oracle_all4": branch_oracle_accuracy(branch_path, all_indices),
                "oracle_no_clip": branch_oracle_accuracy(branch_path, no_clip_indices),
                "free_epoch": expert["best"]["epoch"],
                "text_epoch": text["best"]["epoch"],
                "router_all4_epoch": all4["best"]["epoch"],
                "router_no_clip_epoch": no_clip["best"]["epoch"],
            }
        )
    return rows


def print_table(rows: list[dict]) -> None:
    print("target\tclip\tsource_prompt\tfree_expert\ttext_expert\tcorrected\trouter_all\trouter_no_clip\toracle_all\toracle_no_clip")
    for row in rows:
        corrected = row["corrected_residual"]
        corrected_text = "nan" if corrected is None else f"{corrected:.3f}"
        print(
            f"{row['target_domain']}\t{row['clip']:.3f}\t{row['source_prompt']:.3f}\t"
            f"{row['free_expert']:.3f}\t{row['text_expert']:.3f}\t"
            f"{corrected_text}\t"
            f"{row['router_all4']:.3f}\t{row['router_no_clip']:.3f}\t"
            f"{row['oracle_all4']:.3f}\t{row['oracle_no_clip']:.3f}"
        )
    if rows:
        keys = [
            "clip",
            "source_prompt",
            "free_expert",
            "text_expert",
            "corrected_residual",
            "router_all4",
            "router_no_clip",
            "oracle_all4",
            "oracle_no_clip",
        ]
        macro = {
            key: sum(row[key] for row in rows if row[key] is not None) / max(sum(row[key] is not None for row in rows), 1)
            for key in keys
        }
        print(
            f"macro\t{macro['clip']:.3f}\t{macro['source_prompt']:.3f}\t"
            f"{macro['free_expert']:.3f}\t{macro['text_expert']:.3f}\t"
            f"{macro['corrected_residual']:.3f}\t"
            f"{macro['router_all4']:.3f}\t{macro['router_no_clip']:.3f}\t"
            f"{macro['oracle_all4']:.3f}\t{macro['oracle_no_clip']:.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="VLCS")
    parser.add_argument("--target_domain", default="all")
    parser.add_argument("--data_root", default="")
    parser.add_argument("--split_root", default="")
    parser.add_argument("--cache_root", default="feature_cache")
    parser.add_argument("--output_root", default="runs")
    parser.add_argument("--clip_type", default="ViT-B/16")
    parser.add_argument("--devices", default="0,1,2,3")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--prompt_bank", default="auto")
    parser.add_argument("--prompt_selection_metric", choices=["mean", "worst"], default="worst")
    parser.add_argument("--train_batch_size", type=int, default=512)
    parser.add_argument("--expert_epochs", type=int, default=80)
    parser.add_argument("--text_epochs", type=int, default=80)
    parser.add_argument("--expert_lr", type=float, default=1e-3)
    parser.add_argument("--text_lr", type=float, default=1e-3)
    parser.add_argument("--router_epochs", type=int, default=80)
    parser.add_argument("--router_trainer", choices=["output", "meta"], default="output")
    parser.add_argument("--early_stop_patience", type=int, default=0)
    parser.add_argument("--router_early_stop_patience", type=int, default=10)
    parser.add_argument("--router_query_batch_size", type=int, default=256)
    parser.add_argument("--router_meta_query_weight", type=float, default=1.0)
    parser.add_argument("--router_steps_per_epoch", type=int, default=0)
    parser.add_argument("--router_score_temperature", type=float, default=0.15)
    parser.add_argument("--router_branch_dropout", type=float, default=0.1)
    parser.add_argument("--router_select_margin", type=float, default=0.0)
    parser.add_argument("--router_topk_fusion", type=int, default=1)
    parser.add_argument("--router_objective", choices=["fusion", "reliability", "reliability_fusion"], default="reliability_fusion")
    parser.add_argument("--router_routing_weight", type=float, default=1.0)
    parser.add_argument("--router_ranking_weight", type=float, default=0.25)
    parser.add_argument("--router_domain_balance_weight", type=float, default=1.0)
    parser.add_argument("--router_routing_temperature", type=float, default=0.15)
    parser.add_argument("--router_entropy_weight", type=float, default=0.0)
    parser.add_argument("--router_selection_oracle_gap_weight", type=float, default=0.0)
    parser.add_argument("--router_reliability_confidence_weight", type=float, default=0.3)
    parser.add_argument("--router_reliability_margin_weight", type=float, default=0.8)
    parser.add_argument("--router_reliability_entropy_weight", type=float, default=0.4)
    parser.add_argument("--router_reliability_agreement_weight", type=float, default=0.6)
    parser.add_argument("--router_clip_rescue_max", type=float, default=0.0)
    parser.add_argument("--router_clip_rescue_threshold", type=float, default=0.2)
    parser.add_argument("--router_clip_rescue_scale", type=float, default=8.0)
    parser.add_argument(
        "--router_selection_metric",
        choices=["acc", "balanced_acc", "worst_domain_acc"],
        default="balanced_acc",
    )
    parser.add_argument("--expert_tag", default="expert_residual")
    parser.add_argument("--text_tag", default="text_residual")
    parser.add_argument("--branch_tag", default="attention_fusion")
    parser.add_argument("--router_all4_tag", default="output_router_hard_all4")
    parser.add_argument("--router_no_clip_tag", default="output_router_hard_no_clip")
    parser.add_argument("--corrected_alpha", type=float, default=0.5)
    parser.add_argument("--corrected_beta", type=float, default=0.5)
    parser.add_argument("--corrected_gate", type=float, default=1.0)
    parser.add_argument("--use_corrected_branch", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    spec = get_dataset_spec(args.dataset)
    args.dataset = spec.name
    if not args.data_root:
        args.data_root = spec.data_root
    if not args.split_root:
        args.split_root = spec.split_root
    domains = spec.domains if args.target_domain == "all" else [args.target_domain]
    devices = [item.strip() for item in args.devices.split(",") if item.strip()]
    if not devices:
        raise SystemExit("--devices cannot be empty")

    if len(domains) == 1:
        pipeline_for_domain(args, domains[0], devices[0])
    else:
        processes = []
        for idx, domain in enumerate(domains):
            gpu = devices[idx % len(devices)]
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--dataset",
                args.dataset,
                "--target_domain",
                domain,
                "--data_root",
                args.data_root,
                "--split_root",
                args.split_root,
                "--cache_root",
                args.cache_root,
                "--output_root",
                args.output_root,
                "--clip_type",
                args.clip_type,
                "--devices",
                gpu,
                "--batch_size",
                str(args.batch_size),
                "--prompt_bank",
                args.prompt_bank,
                "--prompt_selection_metric",
                args.prompt_selection_metric,
                "--train_batch_size",
                str(args.train_batch_size),
                "--expert_epochs",
                str(args.expert_epochs),
                "--text_epochs",
                str(args.text_epochs),
                "--expert_lr",
                str(args.expert_lr),
                "--text_lr",
                str(args.text_lr),
                "--router_epochs",
                str(args.router_epochs),
                "--router_trainer",
                args.router_trainer,
                "--early_stop_patience",
                str(args.early_stop_patience),
                "--router_early_stop_patience",
                str(args.router_early_stop_patience),
                "--router_query_batch_size",
                str(args.router_query_batch_size),
                "--router_meta_query_weight",
                str(args.router_meta_query_weight),
                "--router_steps_per_epoch",
                str(args.router_steps_per_epoch),
                "--router_score_temperature",
                str(args.router_score_temperature),
                "--router_branch_dropout",
                str(args.router_branch_dropout),
                "--router_select_margin",
                str(args.router_select_margin),
                "--router_topk_fusion",
                str(args.router_topk_fusion),
                "--router_objective",
                args.router_objective,
                "--router_routing_weight",
                str(args.router_routing_weight),
                "--router_ranking_weight",
                str(args.router_ranking_weight),
                "--router_domain_balance_weight",
                str(args.router_domain_balance_weight),
                "--router_routing_temperature",
                str(args.router_routing_temperature),
                "--router_entropy_weight",
                str(args.router_entropy_weight),
                "--router_selection_oracle_gap_weight",
                str(args.router_selection_oracle_gap_weight),
                "--router_reliability_confidence_weight",
                str(args.router_reliability_confidence_weight),
                "--router_reliability_margin_weight",
                str(args.router_reliability_margin_weight),
                "--router_reliability_entropy_weight",
                str(args.router_reliability_entropy_weight),
                "--router_reliability_agreement_weight",
                str(args.router_reliability_agreement_weight),
                "--router_clip_rescue_max",
                str(args.router_clip_rescue_max),
                "--router_clip_rescue_threshold",
                str(args.router_clip_rescue_threshold),
                "--router_clip_rescue_scale",
                str(args.router_clip_rescue_scale),
                "--router_selection_metric",
                args.router_selection_metric,
                "--expert_tag",
                args.expert_tag,
                "--text_tag",
                args.text_tag,
                "--branch_tag",
                args.branch_tag,
                "--router_all4_tag",
                args.router_all4_tag,
                "--router_no_clip_tag",
                args.router_no_clip_tag,
                "--corrected_alpha",
                str(args.corrected_alpha),
                "--corrected_beta",
                str(args.corrected_beta),
                "--corrected_gate",
                str(args.corrected_gate),
            ]
            if not args.use_corrected_branch:
                cmd.append("--no-use_corrected_branch")
            if args.force:
                cmd.append("--force")
            print("launch", domain, "on", gpu, flush=True)
            processes.append(subprocess.Popen(cmd, cwd=ROOT))
        failures = [process.wait() for process in processes]
        if any(code != 0 for code in failures):
            raise SystemExit(f"at least one domain failed: {failures}")

    rows = collect_table(args, domains)
    clip_key = args.clip_type.replace("/", "-")
    summary_path = Path(args.output_root) / f"{args.dataset}_all_{clip_key}_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)
    print(f"\n{args.dataset} summary")
    print_table(rows)
    print(f"\nsummary saved: {summary_path}")


if __name__ == "__main__":
    main()
