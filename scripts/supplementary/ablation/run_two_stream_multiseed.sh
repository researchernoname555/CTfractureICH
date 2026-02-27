#!/bin/bash
set -euo pipefail

CONFIG=${1:-configs/two_stream_best_v2.yaml}
SEEDS=(13 42 123 202 999)

export TORCH_HOME="${TORCH_HOME:-$TORCH_HOME}"
export PYTHONUNBUFFERED=1

cd $PROJECT_ROOT
source $VENV_PATH/bin/activate

BASE_NAME=$(basename "$CONFIG" .yaml)

for SEED in "${SEEDS[@]}"; do
  echo "Running seed $SEED"
  python3 -m src.train_two_stream --config "$CONFIG" --seed "$SEED" --run_name "${BASE_NAME}_s${SEED}"
  echo "Finished seed $SEED"
  echo "----------------------------------------"
  sleep 2
 done

# Ensemble results
python3 scripts/ensemble_two_stream.py --prefix "outputs/${BASE_NAME}_s" --out "outputs/ensemble_${BASE_NAME}.csv"
