#!/bin/bash
set -euo pipefail

CONFIG=${1:?Usage: ./scripts/run_single_multiseed.sh <config.yaml>}
SEEDS_ENV=${SEEDS:-"13 42 123 202 999"}
read -ra SEEDS <<< "${SEEDS_ENV}"
TRAIN_CSV=${TRAIN_CSV:-}
VAL_CSV=${VAL_CSV:-}

export TORCH_HOME="${TORCH_HOME:-$TORCH_HOME}"
export PYTHONUNBUFFERED=1

BASE_NAME=$(basename "$CONFIG" .yaml)

for SEED in "${SEEDS[@]}"; do
  echo "Running seed $SEED for ${BASE_NAME}"
  ARGS=(--config "$CONFIG" --seed "$SEED" --run_name "${BASE_NAME}_s${SEED}")
  if [ -n "${TRAIN_CSV}" ]; then
    ARGS+=(--train_csv "${TRAIN_CSV}")
  fi
  if [ -n "${VAL_CSV}" ]; then
    ARGS+=(--val_csv "${VAL_CSV}")
  fi
  python3 -m src.train "${ARGS[@]}"
  echo "Finished seed $SEED"
  echo "----------------------------------------"
  sleep 2
done
