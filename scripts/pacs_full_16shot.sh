#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

TARGETS=(art_painting cartoon photo sketch)

for tgt in "${TARGETS[@]}"; do
  echo "[PGA-CE-16shot] Running PACS target=${tgt}"
  "$PYTHON_BIN" -m src.run \
    --dataset PACS \
    --data_root /home/data/dg_dataset/pacs/images/kfold \
    --split_root /home/data/dg_dataset/pacs/splits \
    --target_domain "$tgt" \
    --output_root "$ROOT_DIR/logs" \
    --epochs 100 \
    --batch_size 32 \
    --clip_type ViT-L/14 \
    --seed 0 \
    --num_shots 16
done
