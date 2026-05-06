#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from residual_clip.io import cache_dir, run_dir
from residual_clip.prompts import PACS_DOMAINS


def run_command(args: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(" ".join(args), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        rc = process.wait()
    if rc != 0:
        raise SystemExit(f"command failed with exit code {rc}: {' '.join(args)}")


def maybe_run(args: list[str], done_path: Path, log_path: Path, force: bool) -> None:
    if done_path.exists() and not force:
        print(f"skip existing: {done_path}", flush=True)
        return
    run_command(args, log_path)


def load_summary(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def collect_table(output_root: Path, clip_type: str) -> list[dict]:
    rows = []
    for domain in PACS_DOMAINS:
        expert_dir = run_dir(output_root, "PACS", domain, clip_type, tag="expert_residual")
        text_dir = run_dir(output_root, "PACS", domain, clip_type, tag="text_residual")
        attn_dir = run_dir(output_root, "PACS", domain, clip_type, tag="attention_fusion")
        expert = load_summary(expert_dir / "summary.json")
        text = load_summary(text_dir / "summary.json")
        attn = load_summary(attn_dir / "summary.json")
        rows.append(
            {
                "target_domain": domain,
                "clip": expert["final_target"]["clip"],
                "source_prompt": expert["final_target"]["source_prompt"],
                "free_expert": expert["best"]["target_residual"],
                "text_expert": text["best"]["target_residual"],
                "attention_fusion": attn["best"]["target_acc"],
                "attention_best_epoch": attn["best"]["epoch"],
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--target_domain", default="all", choices=PACS_DOMAINS + ["all"])
    parser.add_argument("--cache_root", default="feature_cache")
    parser.add_argument("--output_root", default="runs")
    parser.add_argument("--clip_type", default="ViT-B/16")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--train_batch_size", type=int, default=512)
    parser.add_argument("--expert_epochs", type=int, default=50)
    parser.add_argument("--text_epochs", type=int, default=50)
    parser.add_argument("--attention_epochs", type=int, default=10)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    targets = PACS_DOMAINS if args.target_domain == "all" else [args.target_domain]
    python = sys.executable
    logs_root = ROOT / args.output_root / "_pacs_all_logs"
    clip_key = args.clip_type.replace("/", "-")

    for domain in targets:
        print(f"\n=== PACS target: {domain} ===", flush=True)
        cache_root = cache_dir(args.cache_root, "PACS", domain, args.clip_type)
        maybe_run(
            [
                python,
                "scripts/cache_clip_features.py",
                "--target_domain",
                domain,
                "--device",
                args.device,
                "--batch_size",
                str(args.batch_size),
            ],
            cache_root / "target_eval.pt",
            logs_root / f"{domain}_cache.log",
            args.force,
        )

        expert_root = run_dir(args.output_root, "PACS", domain, args.clip_type, tag="expert_residual")
        maybe_run(
            [
                python,
                "scripts/train_dg.py",
                "--target_domain",
                domain,
                "--model_type",
                "expert",
                "--device",
                args.device,
                "--epochs",
                str(args.expert_epochs),
                "--train_batch_size",
                str(args.train_batch_size),
            ],
            expert_root / "best.pt",
            logs_root / f"{domain}_expert.log",
            args.force,
        )

        text_root = run_dir(args.output_root, "PACS", domain, args.clip_type, tag="text_residual")
        maybe_run(
            [
                python,
                "scripts/train_dg.py",
                "--target_domain",
                domain,
                "--model_type",
                "text",
                "--device",
                args.device,
                "--epochs",
                str(args.text_epochs),
                "--train_batch_size",
                str(args.train_batch_size),
            ],
            text_root / "best.pt",
            logs_root / f"{domain}_text.log",
            args.force,
        )

        attn_root = run_dir(args.output_root, "PACS", domain, args.clip_type, tag="attention_fusion")
        maybe_run(
            [
                python,
                "scripts/train_attention_fusion_dg.py",
                "--target_domain",
                domain,
                "--device",
                args.device,
                "--epochs",
                str(args.attention_epochs),
                "--train_batch_size",
                str(args.train_batch_size),
                "--floor_weight",
                "2.0",
                "--entropy_weight",
                "0.05",
                "--clip_prior_bias",
                "2.0",
                "--routing_weight",
                "0.3",
                "--routing_temperature",
                "0.25",
                "--disagreement_entropy_weight",
                "0.1",
            ],
            attn_root / "best.pt",
            logs_root / f"{domain}_attention.log",
            args.force,
        )

    rows = collect_table(Path(args.output_root), args.clip_type)
    summary_path = Path(args.output_root) / f"PACS_all_{clip_key}_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)

    print("\nPACS summary")
    header = "target\tclip\tsource_prompt\tfree_expert\ttext_expert\tattention\tattn_epoch"
    print(header)
    for row in rows:
        print(
            f"{row['target_domain']}\t{row['clip']:.3f}\t{row['source_prompt']:.3f}\t"
            f"{row['free_expert']:.3f}\t{row['text_expert']:.3f}\t"
            f"{row['attention_fusion']:.3f}\t{row['attention_best_epoch']}"
        )
    print(f"\nsummary saved: {summary_path}")


if __name__ == "__main__":
    main()
