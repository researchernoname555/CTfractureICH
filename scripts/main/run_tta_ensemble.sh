#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$PROJECT_ROOT"

OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
TTA_OUT="${TTA_OUT:-outputs_tta}"
TOP_K="${TOP_K:-3}"
TMP_CFG_DIR="$TTA_OUT/tmp_configs"

mkdir -p "$TTA_OUT" "$TMP_CFG_DIR"

echo "[tta] OUTPUT_DIR=$OUTPUT_DIR"
echo "[tta] TTA_OUT=$TTA_OUT"
echo "[tta] TOP_K=$TOP_K"

for cfg in configs/main/*.yaml; do
  [ -f "$cfg" ] || continue
  prefix="$(python3 - <<PY
import yaml
cfg = yaml.safe_load(open("$cfg"))
print(cfg.get("run_name", "run"))
PY
)"
  threshold="$(python3 - <<PY
import yaml
cfg = yaml.safe_load(open("$cfg"))
print(cfg.get("metrics", {}).get("threshold", 0.5))
PY
)"

  shopt -s nullglob
  runs=( "$OUTPUT_DIR/${prefix}"_* )
  shopt -u nullglob
  if [ "${#runs[@]}" -eq 0 ]; then
    echo "[tta] no runs for $prefix"
    continue
  fi

  for run in "${runs[@]}"; do
    [ -d "$run" ] || continue
    [ -f "$run/best.pt" ] || continue
    [ -f "$run/config.yaml" ] || continue

    run_name="$(basename "$run")"
    stage="$TTA_OUT/$run_name"
    mkdir -p "$stage"

    cp -f "$run/best.pt" "$stage/best.pt"
    cp -f "$run/config.yaml" "$stage/config.yaml"
    [ -f "$run/val_split.csv" ] && cp -f "$run/val_split.csv" "$stage/val_split.csv"
    [ -f "$run/test_split_used.csv" ] && cp -f "$run/test_split_used.csv" "$stage/test_split_used.csv"

    tmp_cfg="$TMP_CFG_DIR/${run_name}_tta.yaml"
    python3 - <<PY
import yaml
cfg = yaml.safe_load(open("$run/config.yaml"))
cfg.setdefault("output", {})["dir"] = "$stage"
yaml.safe_dump(cfg, open("$tmp_cfg", "w"))
PY

    python3 -m src.infer --weights "$stage/best.pt" --config "$tmp_cfg" --split val --tta
    python3 -m src.infer --weights "$stage/best.pt" --config "$tmp_cfg" --split test --tta
  done

  python3 scripts/main/ensemble_single.py \
    --outputs "$TTA_OUT" \
    --prefix "$prefix" \
    --top_k "$TOP_K" \
    --threshold "$threshold" \
    --out_dir "$TTA_OUT/ensemble_${prefix}_tta"
done

echo "[tta] done"
