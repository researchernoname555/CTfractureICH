#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$PROJECT_ROOT"

OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
SEEDS="${SEEDS:-42}"

mkdir -p "$OUTPUT_DIR"

echo "[main] PROJECT_ROOT=$PROJECT_ROOT"
echo "[main] OUTPUT_DIR=$OUTPUT_DIR"
echo "[main] SEEDS=$SEEDS"

for cfg in configs/main/*.yaml; do
  [ -f "$cfg" ] || continue
  base_name="$(python3 - <<PY
import yaml
cfg = yaml.safe_load(open("$cfg"))
print(cfg.get("run_name", "run"))
PY
)"

  for seed in $SEEDS; do
    run_name="${base_name}_s${seed}"
    echo "[train] cfg=$cfg seed=$seed run_name=$run_name"
    OUTPUT_DIR="$OUTPUT_DIR" python3 -m src.train --config "$cfg" --seed "$seed" --run_name "$run_name"
  done
done

echo "[main] training complete"
