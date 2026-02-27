#!/bin/bash
set -euo pipefail

# Full dataset comparison pipeline (RAW vs PPC-SEG vs ICH-PCC)
# - patient-level stratified v2 split
# - multi-seed training per dataset (ResNet50-2.5D)
# - 5-fold patient-level CV per dataset
# - pairwise statistical tests (patient + cluster bootstrap slice)
# - Grad-CAM (test+val), failure-case export, and clean bundle
#
# Usage:
# sbatch --partition=gpu --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=120:00:00 \
#   --output logs/dataset_compare_%j.out \
#   --wrap "cd $PROJECT_ROOT && \
#           source $VENV_PATH/bin/activate && \
#           export TORCH_HOME=$TORCH_HOME && \
#           ./scripts/supplementary/legacy/cluster_legacy/run_dataset_compare_full.sh"

export TORCH_HOME="${TORCH_HOME:-$TORCH_HOME}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$(pwd)"
# Optional: override run output root (e.g., a larger filesystem)
export OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_DIR_ROOT:-outputs}}"
OUTPUT_ROOT="${OUTPUT_DIR}"

INPUT_CSV="../hemorrhage_diagnosis_raw_ct.csv"
TRAIN_SPLIT="../train_split_rows_v2.csv"
TEST_SPLIT="../test_split_rows_v2.csv"
TEST_FROM_TRAIN="${TEST_FROM_TRAIN:-0}"

CFG_RAW="configs/benchmark_resnet50_2p5d_raw_splitv2.yaml"
CFG_PPC="configs/benchmark_resnet50_2p5d_ppc_splitv2.yaml"
CFG_ICH="configs/benchmark_resnet50_2p5d_ich_splitv2.yaml"

mkdir -p outputs/tmp_configs

echo "==> Step 1: Create patient-level stratified split v2"
SPLIT_ARGS=( \
  --input "${INPUT_CSV}" \
  --label_col Fracture_Yes_No \
  --patient_col PatientNumber \
  --root .. \
  --dataset_dirs dataset_windowing_img_overall,dataset_img_ppc_seg,dataset_img_ich_pcc \
  --test_size 0.2 \
  --seed 42 \
  --min_pos_test 3 \
  --min_neg_test 3 \
  --out_train "${TRAIN_SPLIT}" \
  --out_test "${TEST_SPLIT}" )
if [ "${TEST_FROM_TRAIN}" -eq 1 ]; then
  SPLIT_ARGS+=(--test_from_train)
  echo "NOTE: test split validated against train folder (test_use_train=1)."
fi
python3 scripts/make_patient_split.py "${SPLIT_ARGS[@]}"

echo "==> Step 2: Multi-seed training (RAW / PPC-SEG / ICH-PCC)"
bash ./scripts/run_single_multiseed.sh "${CFG_RAW}"
bash ./scripts/run_single_multiseed.sh "${CFG_PPC}"
bash ./scripts/run_single_multiseed.sh "${CFG_ICH}"

echo "==> Step 3: 5-fold patient-level CV (RAW / PPC-SEG / ICH-PCC)"
python3 scripts/run_cv_single.py --config "${CFG_RAW}" --folds 5 --seed 42 --stratified --tag raw
python3 scripts/summarize_cv.py --prefix cv_raw_fold --out outputs/cv_raw_summary.csv

python3 scripts/run_cv_single.py --config "${CFG_PPC}" --folds 5 --seed 42 --stratified --tag ppc
python3 scripts/summarize_cv.py --prefix cv_ppc_fold --out outputs/cv_ppc_summary.csv

python3 scripts/run_cv_single.py --config "${CFG_ICH}" --folds 5 --seed 42 --stratified --tag ich
python3 scripts/summarize_cv.py --prefix cv_ich_fold --out outputs/cv_ich_summary.csv

best_run() {
  local prefix=$1
  python3 - <<PY
import json
from pathlib import Path
import os
prefix = "${prefix}"
best=None
best_f2=-1
root = Path(os.environ.get("OUTPUT_DIR", "outputs"))
for r in root.glob(f"{prefix}_s*"):
    mpath=r/"metrics.json"
    if not mpath.exists():
        continue
    m=json.loads(mpath.read_text())
    f2=m.get("patient_level",{}).get("val",{}).get("max",{}).get("f2")
    if f2 is None:
        f2=m.get("val",{}).get("f2")
    if f2 is None:
        continue
    if f2>best_f2:
        best_f2=f2
        best=r
print(best if best else "")
PY
}

RUN_RAW=$(best_run "benchmark_resnet50_2p5d_raw_splitv2")
RUN_PPC=$(best_run "benchmark_resnet50_2p5d_ppc_splitv2")
RUN_ICH=$(best_run "benchmark_resnet50_2p5d_ich_splitv2")

if [ -z "${RUN_RAW}" ] || [ -z "${RUN_PPC}" ] || [ -z "${RUN_ICH}" ]; then
  echo "ERROR: Could not find best runs."
  echo "RUN_RAW=${RUN_RAW}"
  echo "RUN_PPC=${RUN_PPC}"
  echo "RUN_ICH=${RUN_ICH}"
  exit 1
fi

echo "RUN_RAW=${RUN_RAW}"
echo "RUN_PPC=${RUN_PPC}"
echo "RUN_ICH=${RUN_ICH}"

ensure_preds() {
  local RUN_DIR=$1
  if [ ! -f "${RUN_DIR}/predictions_test.csv" ] || [ ! -f "${RUN_DIR}/predictions_val.csv" ]; then
    local BASE_CFG="outputs/tmp_configs/$(basename "${RUN_DIR}")_pred.yaml"
    python3 - <<PY
import yaml
cfg = yaml.safe_load(open("${RUN_DIR}/config.yaml"))
cfg.setdefault("output", {})["dir"] = "${RUN_DIR}"
yaml.safe_dump(cfg, open("${BASE_CFG}", "w"))
print("Wrote", "${BASE_CFG}")
PY
    python3 -m src.infer --weights "${RUN_DIR}/best.pt" --config "${BASE_CFG}" --split test
    python3 -m src.infer --weights "${RUN_DIR}/best.pt" --config "${BASE_CFG}" --split val
  fi
}

echo "==> Step 4: Ensure predictions (test/val) for best runs"
ensure_preds "${RUN_RAW}"
ensure_preds "${RUN_PPC}"
ensure_preds "${RUN_ICH}"

run_pairwise_stats() {
  local RUN_A=$1
  local RUN_B=$2
  local NAME=$3

  echo "==> Step 4a: Patient-level stats (${NAME})"
  python3 scripts/statistical_tests.py \
    --pred_a "${RUN_A}/predictions_test.csv" \
    --pred_b "${RUN_B}/predictions_test.csv" \
    --threshold_from "${RUN_A}/predictions_val.csv" \
    --threshold_metric f2 \
    --threshold_patient \
    --bootstrap 2000 \
    --bootstrap_by patient \
    --patient_agg max \
    --out "outputs/stat_tests_${NAME}_patient.json"

  echo "==> Step 4b: Slice-level stats with patient-cluster bootstrap (${NAME})"
  python3 scripts/statistical_tests.py \
    --pred_a "${RUN_A}/predictions_test.csv" \
    --pred_b "${RUN_B}/predictions_test.csv" \
    --threshold_from "${RUN_A}/predictions_val.csv" \
    --threshold_metric f2 \
    --bootstrap 2000 \
    --bootstrap_by patient_cluster \
    --out "outputs/stat_tests_${NAME}_slice.json"
}

run_pairwise_stats "${RUN_RAW}" "${RUN_PPC}" "raw_vs_ppc"
run_pairwise_stats "${RUN_RAW}" "${RUN_ICH}" "raw_vs_ich"
run_pairwise_stats "${RUN_PPC}" "${RUN_ICH}" "ppc_vs_ich"

echo "==> Step 5: Generate dataset comparison report"
python3 scripts/generate_dataset_comparison_report.py --outputs outputs --out_dir outputs

EXPORT_DIR="${EXPORT_TAG:-outputs_dataset_compare_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${EXPORT_DIR}"

# Copy best runs and stats
rsync -a "${RUN_RAW}/" "${EXPORT_DIR}/$(basename "${RUN_RAW}")/"
rsync -a "${RUN_PPC}/" "${EXPORT_DIR}/$(basename "${RUN_PPC}")/"
rsync -a "${RUN_ICH}/" "${EXPORT_DIR}/$(basename "${RUN_ICH}")/"

cp -f outputs/stat_tests_*_patient.json outputs/stat_tests_*_slice.json "${EXPORT_DIR}/" 2>/dev/null || true
cp -f outputs/cv_*_summary.csv "${EXPORT_DIR}/" 2>/dev/null || true
cp -f outputs/dataset_compare_summary.csv outputs/dataset_compare_report.md "${EXPORT_DIR}/" 2>/dev/null || true

run_gradcam_bundle() {
  local TAG=$1
  local RUN_DIR=$2
  local OUT_DIR="${EXPORT_DIR}/gradcam_${TAG}_$(basename "${RUN_DIR}")"
  local TMP_CFG="outputs/tmp_configs/$(basename "${RUN_DIR}")_${TAG}_gradcam.yaml"

  python3 - <<PY
import yaml
cfg = yaml.safe_load(open("${RUN_DIR}/config.yaml"))
cfg.setdefault("output", {})["dir"] = "${OUT_DIR}"
yaml.safe_dump(cfg, open("${TMP_CFG}", "w"))
print("Wrote", "${TMP_CFG}")
PY

  python3 -m src.infer \
    --weights "${RUN_DIR}/best.pt" \
    --config "${TMP_CFG}" \
    --split test \
    --save_gradcam --save_overlay

  python3 -m src.infer \
    --weights "${RUN_DIR}/best.pt" \
    --config "${TMP_CFG}" \
    --split val \
    --save_gradcam --save_overlay

  # Export predictions to bundle
  cp -f "${OUT_DIR}/predictions_test.csv" "${EXPORT_DIR}/predictions_${TAG}_test.csv" || true
  cp -f "${OUT_DIR}/predictions_val.csv" "${EXPORT_DIR}/predictions_${TAG}_val.csv" || true

  # Copy overlays to top-level folders for quick browsing
  mkdir -p "${EXPORT_DIR}/overlays_test_flat_${TAG}" "${EXPORT_DIR}/overlays_val_flat_${TAG}"
  find "${OUT_DIR}/gradcam_overlays/test" -type f -name "*.jpg" -exec cp -f {} "${EXPORT_DIR}/overlays_test_flat_${TAG}/" \;
  find "${OUT_DIR}/gradcam_overlays/val" -type f -name "*.jpg" -exec cp -f {} "${EXPORT_DIR}/overlays_val_flat_${TAG}/" \;

  # Failure-case analysis
  python3 scripts/failure_case_analysis.py \
    --predictions "${OUT_DIR}/predictions_test.csv" \
    --threshold_from "${OUT_DIR}/predictions_val.csv" \
    --threshold_metric f2 \
    --overlays_root "${OUT_DIR}/gradcam_overlays" \
    --split test \
    --top_k 50 \
    --out_dir "${EXPORT_DIR}/failure_cases_${TAG}"
}

echo "==> Step 6: Grad-CAM + failure-case export (RAW / PPC-SEG / ICH-PCC)"
run_gradcam_bundle "raw" "${RUN_RAW}"
run_gradcam_bundle "ppc" "${RUN_PPC}"
run_gradcam_bundle "ich" "${RUN_ICH}"

echo "==> Done"
