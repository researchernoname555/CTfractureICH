#!/bin/bash
set -euo pipefail

# Run TTA inference + top-k ensemble for RAW / PPC-SEG / ICH-PCC (slice-level focus)
# Usage (example):
#   sbatch --partition=gpu --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=24:00:00 \
#     --output logs/tta_ensemble_%j.out \
#     --wrap "cd $PROJECT_ROOT && \
#             source $VENV_PATH/bin/activate && \
#             export TORCH_HOME=$TORCH_HOME && \
#             OUT_TTA=outputs_tta_$(date +%Y%m%d_%H%M%S) \
#             TOP_K=3 \
#             ./scripts/supplementary/legacy/cluster_legacy/run_tta_ensemble_compare.sh"

export PYTHONUNBUFFERED=1
export PYTHONPATH="$(pwd)"
export TORCH_HOME="${TORCH_HOME:-$TORCH_HOME}"

OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
OUT_TTA="${OUT_TTA:-outputs_tta_$(date +%Y%m%d_%H%M%S)}"
TOP_K="${TOP_K:-3}"

PREFIXES=(
  "benchmark_resnet50_2p5d_raw_splitv2"
  "benchmark_resnet50_2p5d_ppc_splitv2"
  "benchmark_resnet50_2p5d_ich_splitv2"
)

mkdir -p "${OUT_TTA}" outputs/tmp_configs

echo "==> TTA outputs: ${OUT_TTA}"
echo "==> Using OUTPUT_DIR=${OUTPUT_DIR}"
echo "==> TOP_K=${TOP_K}"

for prefix in "${PREFIXES[@]}"; do
  echo "==> TTA inference for ${prefix}"
  shopt -s nullglob
  runs=( "${OUTPUT_DIR}/${prefix}"_s* )
  shopt -u nullglob
  if [ "${#runs[@]}" -eq 0 ]; then
    echo "WARNING: no runs found for ${prefix} in ${OUTPUT_DIR}"
    continue
  fi

  for run in "${runs[@]}"; do
    [ -d "${run}" ] || continue
    if [ ! -f "${run}/best.pt" ]; then
      echo "SKIP (missing best.pt): ${run}"
      continue
    fi
    if [ ! -f "${run}/config.yaml" ]; then
      echo "SKIP (missing config.yaml): ${run}"
      continue
    fi

    run_name="$(basename "${run}")"
    out_run="${OUT_TTA}/${run_name}"
    mkdir -p "${out_run}"

    tmp_cfg="outputs/tmp_configs/${run_name}_tta.yaml"
    python3 - <<PY
import yaml
cfg = yaml.safe_load(open("${run}/config.yaml"))
cfg.setdefault("output", {})["dir"] = "${out_run}"
yaml.safe_dump(cfg, open("${tmp_cfg}","w"))
print("Wrote", "${tmp_cfg}")
PY

    python3 -m src.infer --weights "${run}/best.pt" --config "${tmp_cfg}" --split val --tta
    python3 -m src.infer --weights "${run}/best.pt" --config "${tmp_cfg}" --split test --tta

    # Copy metrics/config for ensemble selection
    [ -f "${run}/metrics.json" ] && cp -f "${run}/metrics.json" "${out_run}/metrics.json"
    cp -f "${run}/config.yaml" "${out_run}/config.yaml" || true
  done

  echo "==> Ensemble top-${TOP_K} for ${prefix}"
  python3 scripts/ensemble_single.py \
    --outputs "${OUT_TTA}" \
    --prefix "${prefix}" \
    --top_k "${TOP_K}" \
    --out_dir "${OUT_TTA}/ensemble_${prefix}_tta"
done

echo "==> Writing summary CSV"
python3 - <<'PY'
from pathlib import Path
import json
import pandas as pd

out_tta = Path(__import__("os").environ.get("OUT_TTA", "outputs_tta"))
rows = []
for p in out_tta.glob("ensemble_*_tta/metrics.json"):
    metrics = json.loads(p.read_text())
    name = p.parent.name
    rows.append({
        "ensemble": name,
        "best_threshold": metrics.get("best_threshold"),
        "val_f2": metrics.get("val", {}).get("f2"),
        "val_recall": metrics.get("val", {}).get("recall"),
        "val_pr_auc": metrics.get("val", {}).get("pr_auc"),
        "val_roc_auc": metrics.get("val", {}).get("roc_auc"),
        "test_f2": metrics.get("test", {}).get("f2"),
        "test_recall": metrics.get("test", {}).get("recall"),
        "test_pr_auc": metrics.get("test", {}).get("pr_auc"),
        "test_roc_auc": metrics.get("test", {}).get("roc_auc"),
    })
if rows:
    df = pd.DataFrame(rows)
    out_csv = out_tta / "tta_ensemble_summary.csv"
    df.to_csv(out_csv, index=False)
    print("Saved", out_csv)
else:
    print("No ensemble metrics found")
PY

echo "==> Done"
