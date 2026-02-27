#!/bin/bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 <config.yaml> [seeds...]"
  exit 1
fi

CONFIG=$1
shift
SEEDS=("${@:-42 123 777}")

for seed in "${SEEDS[@]}"; do
  echo "==> Running $CONFIG with seed $seed"
  python3 -m src.train --config "$CONFIG" --seed "$seed" --run_name "$(basename "$CONFIG" .yaml)_seed${seed}"
  echo ""
done
