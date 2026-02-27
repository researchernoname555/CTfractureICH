#!/bin/bash
set -euo pipefail

# Minimal rerun with patient-level stratified split (v2)
# - Generates train_split_rows_v2.csv / test_split_rows_v2.csv
# - Trains baseline (ResNet50-2.5D) and two-stream (ResNet50+PPC)
# - Runs Step 4 stats with patient-level + cluster bootstrap slice-level
# - Exports failure-case Grad-CAM into clean bundle
#
# Usage:
#   sbatch --partition=gpu --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=48:00:00 \
#     --output logs/splitv2_minimal_%j.out \
#     --wrap "cd $PROJECT_ROOT && \
#             source $VENV_PATH/bin/activate && \
#             export TORCH_HOME=$TORCH_HOME && \
#             ./scripts/supplementary/legacy/cluster_legacy/run_splitv2_minimal.sh"

export TORCH_HOME="${TORCH_HOME:-$TORCH_HOME}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$(pwd)"

INPUT_CSV="../hemorrhage_diagnosis_raw_ct.csv"
TRAIN_SPLIT="../train_split_rows_v2.csv"
TEST_SPLIT="../test_split_rows_v2.csv"

echo "==> Step 1: Create patient-level stratified split v2"
python3 scripts/make_patient_split.py \
  --input "${INPUT_CSV}" \
  --label_col Fracture_Yes_No \
  --patient_col PatientNumber \
  --test_size 0.2 \
  --seed 42 \
  --min_pos_test 3 \
  --min_neg_test 3 \
  --out_train "${TRAIN_SPLIT}" \
  --out_test "${TEST_SPLIT}"

echo "==> Step 2: Train baseline (ResNet50-2.5D, split v2)"
python3 -m src.train --config configs/benchmark_resnet50_2p5d_splitv2.yaml

echo "==> Step 3: Train two-stream (ResNet50+PPC, split v2) multi-seed"
./scripts/run_two_stream_multiseed.sh configs/two_stream_best_v2_splitv2.yaml

# pick best two-stream run by patient-level val f2
RUN_A=$(python3 - <<'PY'
import json
from pathlib import Path
best=None
best_f2=-1
for r in Path("outputs").glob("two_stream_best_v2_splitv2_s*"):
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
)

RUN_B=$(ls -td outputs/benchmark_resnet50_2p5d_splitv2_* 2>/dev/null | head -n 1 || true)

if [ -z "${RUN_A}" ] || [ -z "${RUN_B}" ]; then
  echo "ERROR: Could not find RUN_A or RUN_B."
  echo "RUN_A=${RUN_A}"
  echo "RUN_B=${RUN_B}"
  exit 1
fi

echo "RUN_A=${RUN_A}"
echo "RUN_B=${RUN_B}"

if [ ! -f "${RUN_B}/predictions_test.csv" ]; then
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

echo "==> Step 4a: Patient-level stats (AUC defined)"
python3 scripts/statistical_tests.py \
  --pred_a "${RUN_A}/predictions_test.csv" \
  --pred_b "${RUN_B}/predictions_test.csv" \
  --threshold_from "${RUN_A}/predictions_val.csv" \
  --threshold_metric f2 \
  --threshold_patient \
  --bootstrap 2000 \
  --bootstrap_by patient \
  --patient_agg max \
  --out outputs/stat_tests_patient.json

echo "==> Step 4b: Slice-level stats with patient-cluster bootstrap"
python3 scripts/statistical_tests.py \
  --pred_a "${RUN_A}/predictions_test.csv" \
  --pred_b "${RUN_B}/predictions_test.csv" \
  --threshold_from "${RUN_A}/predictions_val.csv" \
  --threshold_metric f2 \
  --bootstrap 2000 \
  --bootstrap_by patient_cluster \
  --out outputs/stat_tests_slice.json

echo "==> Step 5: Export clean report bundle"
EXPORT_DIR="outputs_splitv2_export_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${EXPORT_DIR}"
rsync -a "${RUN_A}/" "${EXPORT_DIR}/$(basename "${RUN_A}")/"
rsync -a "${RUN_B}/" "${EXPORT_DIR}/$(basename "${RUN_B}")/"
cp -f outputs/stat_tests_patient.json outputs/stat_tests_slice.json "${EXPORT_DIR}/"

echo "==> Step 5a: Failure-case Grad-CAM (export bundle)"
OUT_DIR="${EXPORT_DIR}/gradcam_failure_$(basename "${RUN_A}")"
TMP_CFG="outputs/tmp_configs/$(basename "${RUN_A}")_gradcam.yaml"
mkdir -p outputs/tmp_configs
python3 - <<PY
import yaml
cfg = yaml.safe_load(open("${RUN_A}/config.yaml"))
cfg.setdefault("output", {})["dir"] = "${OUT_DIR}"
yaml.safe_dump(cfg, open("${TMP_CFG}", "w"))
print("Wrote", "${TMP_CFG}")
PY

# Test Grad-CAM + predictions
python3 -m src.infer_two_stream \
  --weights "${RUN_A}/best.pt" \
  --config "${TMP_CFG}" \
  --split test \
  --save_gradcam --save_overlay

# Val Grad-CAM + predictions
python3 -m src.infer_two_stream \
  --weights "${RUN_A}/best.pt" \
  --config "${TMP_CFG}" \
  --split val \
  --save_gradcam --save_overlay

# Export predictions into bundle
cp -f "${OUT_DIR}/predictions_test.csv" "${EXPORT_DIR}/predictions_test.csv" || true
cp -f "${OUT_DIR}/predictions_val.csv" "${EXPORT_DIR}/predictions_val.csv" || true

# Copy overlays to top-level folders for quick browsing
mkdir -p "${EXPORT_DIR}/overlays_test_flat" "${EXPORT_DIR}/overlays_val_flat"
find "${OUT_DIR}/gradcam_overlays/test" -type f -name "*.jpg" -exec cp -f {} "${EXPORT_DIR}/overlays_test_flat/" \;
find "${OUT_DIR}/gradcam_overlays/val" -type f -name "*.jpg" -exec cp -f {} "${EXPORT_DIR}/overlays_val_flat/" \;

python3 scripts/failure_case_analysis.py \
  --predictions "${RUN_A}/predictions_test.csv" \
  --threshold_from "${RUN_A}/predictions_val.csv" \
  --threshold_metric f2 \
  --overlays_root "${OUT_DIR}/gradcam_overlays" \
  --split test \
  --top_k 50 \
  --out_dir "${EXPORT_DIR}/failure_cases/$(basename "${RUN_A}")"

python3 scripts/organize_experiment_table.py \
  --outputs "${EXPORT_DIR}" \
  --out_csv "${EXPORT_DIR}/experiment_table.csv" \
  --out_md "${EXPORT_DIR}/experiment_table.md"

python3 scripts/generate_final_summary.py --outputs "${EXPORT_DIR}"

echo "==> Done"
