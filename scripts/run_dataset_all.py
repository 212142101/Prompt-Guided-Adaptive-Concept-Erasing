#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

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


def pipeline_for_domain(args, domain: str, gpu: str) -> None:
    python = sys.executable
    clip_key = args.clip_type.replace("/", "-")
    logs_root = ROOT / args.output_root / f"_{args.dataset.lower()}_all_logs"
    logs_root.mkdir(parents=True, exist_ok=True)
    log_path = logs_root / f"{domain}.log"
    device = f"cuda:{gpu}" if gpu != "cpu" else "cpu"

    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"dataset={args.dataset} target={domain} device={device} clip={args.clip_type}\n")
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
                "--batch_size",
                str(args.batch_size),
            ],
            cache_dir(args.cache_root, args.dataset, domain, args.clip_type) / "target_eval.pt",
            log,
            args.force,
        )

        expert_root = run_dir(args.output_root, args.dataset, domain, args.clip_type, tag=args.expert_tag)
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
                "--epochs",
                str(args.expert_epochs),
                "--train_batch_size",
                str(args.train_batch_size),
                "--early_stop_patience",
                str(args.early_stop_patience),
            ],
            expert_root / "best.pt",
            log,
            args.force,
        )

        text_root = run_dir(args.output_root, args.dataset, domain, args.clip_type, tag=args.text_tag)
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
                "--epochs",
                str(args.text_epochs),
                "--train_batch_size",
                str(args.train_batch_size),
                "--early_stop_patience",
                str(args.early_stop_patience),
            ],
            text_root / "best.pt",
            log,
            args.force,
        )

        branch_root = run_dir(args.output_root, args.dataset, domain, args.clip_type, tag=args.branch_tag)
        maybe_run(
            [
                python,
                "scripts/train_attention_fusion_dg.py",
                "--dataset",
                args.dataset,
                "--target_domain",
                domain,
                "--device",
                device,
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
            ],
            branch_root / "target_branches.pt",
            log,
            args.force,
        )

        for tag, branch_indices in [
            (args.router_all4_tag, "0,1,2,3"),
            (args.router_no_clip_tag, "1,2,3"),
        ]:
            router_root = run_dir(args.output_root, args.dataset, domain, args.clip_type, tag=tag)
            maybe_run(
                [
                    python,
                    "scripts/train_output_router_dg.py",
                    "--dataset",
                    args.dataset,
                    "--target_domain",
                    domain,
                    "--device",
                    device,
                    "--branch_source_tag",
                    args.branch_tag,
                    "--tag",
                    tag,
                    "--branch_indices",
                    branch_indices,
                    "--epochs",
                    str(args.router_epochs),
                    "--train_batch_size",
                    str(args.train_batch_size),
                    "--early_stop_patience",
                    str(args.router_early_stop_patience),
                ],
                router_root / "summary.json",
                log,
                args.force,
            )

    print(f"{args.dataset} {domain} finished. log: {log_path}", flush=True)


def collect_table(args, domains: list[str]) -> list[dict]:
    rows = []
    for domain in domains:
        expert_dir = run_dir(args.output_root, args.dataset, domain, args.clip_type, tag=args.expert_tag)
        text_dir = run_dir(args.output_root, args.dataset, domain, args.clip_type, tag=args.text_tag)
        all4_dir = run_dir(args.output_root, args.dataset, domain, args.clip_type, tag=args.router_all4_tag)
        no_clip_dir = run_dir(args.output_root, args.dataset, domain, args.clip_type, tag=args.router_no_clip_tag)
        expert = load_summary(expert_dir / "summary.json")
        text = load_summary(text_dir / "summary.json")
        all4 = load_summary(all4_dir / "summary.json")
        no_clip = load_summary(no_clip_dir / "summary.json")
        rows.append(
            {
                "target_domain": domain,
                "clip": expert["final_target"]["clip"],
                "source_prompt": expert["final_target"]["source_prompt"],
                "free_expert": expert["best"]["target_residual"],
                "text_expert": text["best"]["target_residual"],
                "router_all4": all4["best"]["target_acc"],
                "router_no_clip": no_clip["best"]["target_acc"],
                "free_epoch": expert["best"]["epoch"],
                "text_epoch": text["best"]["epoch"],
                "router_all4_epoch": all4["best"]["epoch"],
                "router_no_clip_epoch": no_clip["best"]["epoch"],
            }
        )
    return rows


def print_table(rows: list[dict]) -> None:
    print("target\tclip\tsource_prompt\tfree_expert\ttext_expert\trouter_all4\trouter_no_clip")
    for row in rows:
        print(
            f"{row['target_domain']}\t{row['clip']:.3f}\t{row['source_prompt']:.3f}\t"
            f"{row['free_expert']:.3f}\t{row['text_expert']:.3f}\t"
            f"{row['router_all4']:.3f}\t{row['router_no_clip']:.3f}"
        )
    if rows:
        keys = ["clip", "source_prompt", "free_expert", "text_expert", "router_all4", "router_no_clip"]
        macro = {key: sum(row[key] for row in rows) / len(rows) for key in keys}
        print(
            f"macro\t{macro['clip']:.3f}\t{macro['source_prompt']:.3f}\t"
            f"{macro['free_expert']:.3f}\t{macro['text_expert']:.3f}\t"
            f"{macro['router_all4']:.3f}\t{macro['router_no_clip']:.3f}"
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
    parser.add_argument("--train_batch_size", type=int, default=512)
    parser.add_argument("--expert_epochs", type=int, default=80)
    parser.add_argument("--text_epochs", type=int, default=80)
    parser.add_argument("--router_epochs", type=int, default=80)
    parser.add_argument("--early_stop_patience", type=int, default=8)
    parser.add_argument("--router_early_stop_patience", type=int, default=10)
    parser.add_argument("--expert_tag", default="expert_residual")
    parser.add_argument("--text_tag", default="text_residual")
    parser.add_argument("--branch_tag", default="attention_fusion")
    parser.add_argument("--router_all4_tag", default="output_router_hard_all4")
    parser.add_argument("--router_no_clip_tag", default="output_router_hard_no_clip")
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
                "--train_batch_size",
                str(args.train_batch_size),
                "--expert_epochs",
                str(args.expert_epochs),
                "--text_epochs",
                str(args.text_epochs),
                "--router_epochs",
                str(args.router_epochs),
                "--early_stop_patience",
                str(args.early_stop_patience),
                "--router_early_stop_patience",
                str(args.router_early_stop_patience),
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
            ]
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
