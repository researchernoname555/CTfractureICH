#!/bin/bash
set -euo pipefail

# Full MICCAI experiment runner (two-stream + ablations + CV + stats)
# Usage:
#   sbatch --partition=gpu --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=120:00:00 \
#     --output logs/full_miccai_%j.out \
#     --wrap "cd $PROJECT_ROOT && \
#             source $VENV_PATH/bin/activate && \
#             export TORCH_HOME=$TORCH_HOME && \
#             ./scripts/supplementary/legacy/cluster_legacy/run_full_miccai.sh"

export TORCH_HOME="${TORCH_HOME:-$TORCH_HOME}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$(pwd)"

echo "==> Step 1: Two-stream best (multi-seed)"
./scripts/run_two_stream_multiseed.sh configs/two_stream_best_v2.yaml

echo "==> Step 1a: Ensure predictions (val/test) for all two-stream seeds"
for RUN in outputs/two_stream_best_v2_s*; do
  if [ ! -d "${RUN}" ]; then
    continue
  fi
  if [ ! -f "${RUN}/predictions_val.csv" ] || [ ! -f "${RUN}/predictions_test.csv" ]; then
    echo "Fixing missing predictions in ${RUN}"
    python3 -m src.infer_two_stream --weights "${RUN}/best.pt" --config "${RUN}/config.yaml" --split val || true
    python3 -m src.infer_two_stream --weights "${RUN}/best.pt" --config "${RUN}/config.yaml" --split test || true
  fi
done

echo "==> Step 1b: Two-stream 2D (single run)"
RUN_2D=$(ls -td outputs/two_stream_best_v2_2d_* 2>/dev/null | head -n 1 || true)
if [ -z "${RUN_2D}" ]; then
  python3 -m src.train_two_stream --config configs/two_stream_best_v2_2d.yaml
  RUN_2D=$(ls -td outputs/two_stream_best_v2_2d_* 2>/dev/null | head -n 1 || true)
fi

echo "==> Step 2: Fusion ablations"
./scripts/run_two_stream_fusion_ablation.sh

echo "==> Step 3: 5-fold stratified CV (two-stream)"
python3 scripts/run_cv_two_stream.py --config configs/two_stream_best_v2.yaml --folds 5 --seed 42 --stratified
python3 scripts/summarize_cv.py --outputs outputs --prefix cv_two_stream_fold --out outputs/cv_two_stream_summary.csv

echo "==> Step 4: Statistical tests (set RUN_A/RUN_B or auto-pick best two-stream vs baseline)"
# Auto-pick best two-stream run by patient-level val f2
RUN_A=$(python3 - <<'PY'
import json
from pathlib import Path
best = None
best_f2 = -1
for r in Path("outputs").glob("two_stream_best_v2_s*"):
    mpath = r / "metrics.json"
    if not mpath.exists():
        continue
    m = json.loads(mpath.read_text())
    f2 = m.get("patient_level", {}).get("val", {}).get("max", {}).get("f2")
    if f2 is None:
        f2 = m.get("val", {}).get("f2")
    if f2 is None:
        continue
    if f2 > best_f2:
        best_f2 = f2
        best = r
print(best)
PY
)

# Baseline: ResNet50-2.5D + baseline windowing (no bleeding)
RUN_B="${BASELINE_RUN:-}"
if [ -z "${RUN_B}" ]; then
  RUN_B=$(ls -td outputs/benchmark_resnet50_2p5d_* 2>/dev/null | grep -v "_crop" | head -n 1 || true)
fi

if [ -z "${RUN_B}" ] || [ ! -d "${RUN_B}" ]; then
  echo "==> Baseline not found. Training benchmark_resnet50_2p5d..."
  python3 -m src.train --config configs/benchmark_resnet50_2p5d.yaml
  RUN_B=$(ls -td outputs/benchmark_resnet50_2p5d_* 2>/dev/null | grep -v "_crop" | head -n 1 || true)
fi

if [ -n "${RUN_B}" ] && [ ! -f "${RUN_B}/predictions_test.csv" ]; then
  echo "==> Generating baseline predictions_test.csv"
  mkdir -p outputs/tmp_configs
  BASE_CFG="outputs/tmp_configs/$(basename "${RUN_B}")_pred.yaml"
  python3 - <<PY
import yaml
cfg = yaml.safe_load(open("${RUN_B}/config.yaml"))
cfg.setdefault("output", {})["dir"] = "${RUN_B}"
yaml.safe_dump(cfg, open("${BASE_CFG}", "w"))
print("Wrote", "${BASE_CFG}")
PY
  python3 -m src.infer --weights "${RUN_B}/best.pt" --config "${BASE_CFG}" --split test
fi

if [ -n "${RUN_A}" ] && [ -n "${RUN_B}" ]; then
  python3 scripts/statistical_tests.py \
    --pred_a "${RUN_A}/predictions_test.csv" \
    --pred_b "${RUN_B}/predictions_test.csv" \
    --threshold_from "${RUN_A}/predictions_val.csv" \
    --threshold_metric f2 \
    --threshold_patient \
    --bootstrap 2000 \
    --bootstrap_by patient \
    --patient_agg max \
    --out outputs/stat_tests.json

  python3 scripts/miccai_summary.py \
    --cv_summary outputs/cv_two_stream_summary.csv \
    --stat_json outputs/stat_tests.json \
    --out_csv outputs/miccai_summary.csv \
    --out_md outputs/miccai_summary.md
fi

echo "==> Step 5: Failure case analysis (FP/FN + GradCAM)"
if [ -n "${RUN_A}" ]; then
  # Always generate GradCAM overlays in a run-specific folder to avoid mixing
  OUT_DIR="outputs/gradcam_failure_$(basename "${RUN_A}")"
  TMP_CFG="outputs/tmp_configs/$(basename "${RUN_A}")_gradcam.yaml"
  mkdir -p outputs/tmp_configs
  python3 - <<PY
import yaml
cfg = yaml.safe_load(open("${RUN_A}/config.yaml"))
cfg.setdefault("output", {})["dir"] = "${OUT_DIR}"
yaml.safe_dump(cfg, open("${TMP_CFG}", "w"))
print("Wrote", "${TMP_CFG}")
PY
  python3 -m src.infer_two_stream \
    --weights "${RUN_A}/best.pt" \
    --config "${TMP_CFG}" \
    --split test \
    --save_gradcam --save_overlay
  python3 scripts/failure_case_analysis.py \
    --predictions "${RUN_A}/predictions_test.csv" \
    --threshold_from "${RUN_A}/predictions_val.csv" \
    --threshold_metric f2 \
    --overlays_root "${OUT_DIR}/gradcam_overlays" \
    --split test \
    --top_k 50 \
    --out_dir "outputs/failure_cases/$(basename "${RUN_A}")"
fi

echo "==> Step 6: Organize experiment table"
python3 scripts/organize_experiment_table.py --outputs outputs --out_csv outputs/experiment_table.csv --out_md outputs/experiment_table.md

echo "==> Done"
