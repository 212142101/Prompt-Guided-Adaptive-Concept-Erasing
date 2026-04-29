#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_ID="${GPU_ID:-2}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-32}"
SEED="${SEED:-0}"

RUN_LOG="$ROOT_DIR/logs/PACS/PACS_full_prompt_domain_experts_gpu${GPU_ID}.run.log"
PID_FILE="$ROOT_DIR/logs/PACS/PACS_full_prompt_domain_experts_gpu${GPU_ID}.pid"
TARGETS=(art_painting cartoon photo sketch)

mkdir -p "$(dirname "$RUN_LOG")"

if [[ "${1:-}" != "--worker" ]]; then
  : > "$RUN_LOG"
  echo "Launched PACS full prompt-domain-experts run at $(date)" >> "$RUN_LOG"
  setsid -f bash "$0" --worker >/dev/null 2>&1 &
  echo "Background full run launched."
  echo "GPU: $GPU_ID"
  echo "Run log: $RUN_LOG"
  echo "PID file: $PID_FILE"
  exit 0
fi

shift || true
echo $$ > "$PID_FILE"
echo "Worker started at $(date)" >> "$RUN_LOG"
echo "CUDA_VISIBLE_DEVICES=$GPU_ID" >> "$RUN_LOG"

for tgt in "${TARGETS[@]}"; do
  echo "[PGA-Experts] Running PACS target=${tgt} at $(date)" >> "$RUN_LOG"
  CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" -m src.run \
    --dataset PACS \
    --data_root /home/data/dg_dataset/pacs/images/kfold \
    --split_root /home/data/dg_dataset/pacs/splits \
    --target_domain "$tgt" \
    --output_root "$ROOT_DIR/logs" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --clip_type ViT-L/14 \
    --seed "$SEED"
done

echo "Worker finished at $(date)" >> "$RUN_LOG"
