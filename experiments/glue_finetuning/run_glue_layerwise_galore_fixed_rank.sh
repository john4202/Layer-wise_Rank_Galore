#!/usr/bin/env bash
set -euo pipefail

SEED=31
TASK_NAME=mnli
LEARNING_RATE=1e-5
NUM_EPOCHS=9
LAYER_RANKS=(16 14 13 11 9 8 7 5 4 4 3 2)

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
TRAIN_SCRIPT=./run_glue_layerwise_galore_fixed_rank.py
if [[ ! -f "$TRAIN_SCRIPT" ]]; then
  printf 'Training script not found: %s\n' "$TRAIN_SCRIPT" >&2
  exit 1
fi

OUTPUT_ROOT="/content/drive/MyDrive/CS475/outputs/RankByDepth/FixedRank/$TASK_NAME/$LEARNING_RATE/$SEED"
mkdir -p "$OUTPUT_ROOT"
OUTPUT_DIR="$(mktemp -d "$OUTPUT_ROOT/fixed_ranks_XXXXXX")"
LOG_FILE="$OUTPUT_DIR/training.log"
WANDB_PROJECT="Layerwise_GaLore_GLUE_epoch${NUM_EPOCHS}_seed${SEED}"
WANDB_RUN_NAME="Layerwise_epoch${NUM_EPOCHS}_${OUTPUT_DIR##*/}_seed${SEED}"

printf 'Running %s\nRanks for layers 0-11: %s\nOutput: %s\nLog: %s\n' \
  "$WANDB_RUN_NAME" "${LAYER_RANKS[*]}" "$OUTPUT_DIR" "$LOG_FILE"

python -u "$TRAIN_SCRIPT" \
  --model_name_or_path roberta-base \
  --task_name "$TASK_NAME" \
  --max_length 128 \
  --per_device_train_batch_size 16 \
  --gradient_accumulation_steps 1 \
  --num_train_epochs "$NUM_EPOCHS" \
  --output_dir "$OUTPUT_DIR" \
  --seed "$SEED" \
  --optimizer galore_adamw \
  --learning_rate "$LEARNING_RATE" \
  --beta1 0.9 \
  --beta2 0.999 \
  --eps 1e-6 \
  --weight_decay 0.00 \
  --galore_ranks_by_layer "${LAYER_RANKS[@]}" \
  --galore_scale 4.0 \
  --update_proj_gap 500 \
  --with_tracking \
  --report_to wandb \
  --wandb_project "$WANDB_PROJECT" \
  --wandb_run_name "$WANDB_RUN_NAME" 2>&1 | tee "$LOG_FILE"
