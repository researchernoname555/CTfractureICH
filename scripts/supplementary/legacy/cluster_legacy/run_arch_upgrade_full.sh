#!/bin/bash
set -euo pipefail

# Run all upgrade loops (ConvNeXt‑Tiny + Swin‑T, 5-slice) on RAW/PPC/ICH
# Usage (example):
#   sbatch --partition=gpu --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=120:00:00 \
#     --output logs/arch_upgrade_%j.out \
#     --wrap "cd $PROJECT_ROOT && \
#             source $VENV_PATH/bin/activate && \
#             export TORCH_HOME=$TORCH_HOME && \
#             EXPORT_TAG=outputs_arch_upgrade_$(date +%Y%m%d_%H%M%S) \
#             ./scripts/supplementary/legacy/cluster_legacy/run_arch_upgrade_full.sh"

export PYTHONUNBUFFERED=1
export PYTHONPATH="$(pwd)"
export TORCH_HOME="${TORCH_HOME:-$TORCH_HOME}"

# Optional: override output root used by training scripts
export OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_DIR_ROOT:-outputs}}"

mkdir -p outputs/tmp_configs

TRAIN_CSV="../train_split_rows_v2_train.csv"
VAL_CSV="../val_split_rows_v2.csv"
DATASET_DIRS=("dataset_windowing_img_overall" "dataset_img_ppc_seg" "dataset_img_ich_pcc")
TRAIN_SPLIT="../train_split_rows_v2.csv"
TEST_SPLIT="../test_split_rows_v2.csv"
TEST_SIZE="${TEST_SIZE:-0.2}"
MIN_POS_TEST="${MIN_POS_TEST:-1}"
MIN_NEG_TEST="${MIN_NEG_TEST:-1}"
TEST_FROM_TRAIN="${TEST_FROM_TRAIN:-1}"

NEED_SPLIT=0
python3 - <<'PY' || NEED_SPLIT=1
import os
import sys
from pathlib import Path
import pandas as pd
from src.data.csv_index import filter_missing_samples

root = Path("..")
dataset_dirs = ["dataset_windowing_img_overall", "dataset_img_ppc_seg", "dataset_img_ich_pcc"]
test_from_train = bool(int(os.environ.get("TEST_FROM_TRAIN", "1")))
train_split = root / "train_split_rows_v2.csv"
test_split = root / "test_split_rows_v2.csv"

if not train_split.exists() or not test_split.exists():
    sys.exit(1)

test_df = pd.read_csv(test_split)
for d in dataset_dirs:
    split_root = "train" if test_from_train else "test"
    test_f, _ = filter_missing_samples(test_df, root / d / split_root)
    counts = test_f.groupby("PatientNumber")["Fracture_Yes_No"].max().value_counts().to_dict()
    if counts.get(1, 0) == 0 or counts.get(0, 0) == 0:
        sys.exit(1)
sys.exit(0)
PY
if [ "${NEED_SPLIT}" -ne 0 ]; then
  echo "==> Creating patient-level stratified split v2 (validated after filtering)"
  SPLIT_ARGS=( \
    --input ../hemorrhage_diagnosis_raw_ct.csv \
    --label_col Fracture_Yes_No \
    --patient_col PatientNumber \
    --root .. \
    --dataset_dirs dataset_windowing_img_overall,dataset_img_ppc_seg,dataset_img_ich_pcc \
    --test_size "${TEST_SIZE}" \
    --seed 42 \
    --min_pos_test "${MIN_POS_TEST}" \
    --min_neg_test "${MIN_NEG_TEST}" \
    --out_train "${TRAIN_SPLIT}" \
    --out_test "${TEST_SPLIT}" )
  if [ "${TEST_FROM_TRAIN}" -eq 1 ]; then
    SPLIT_ARGS+=(--test_from_train)
  fi
  python3 scripts/make_patient_split.py "${SPLIT_ARGS[@]}"
    --input ../hemorrhage_diagnosis_raw_ct.csv \
    --label_col Fracture_Yes_No \
    --patient_col PatientNumber \
    --root .. \
    --dataset_dirs dataset_windowing_img_overall,dataset_img_ppc_seg,dataset_img_ich_pcc \
    --test_size "${TEST_SIZE}" \
    --seed 42 \
    --min_pos_test "${MIN_POS_TEST}" \
    --min_neg_test "${MIN_NEG_TEST}" \
    --out_train "${TRAIN_SPLIT}" \
    --out_test "${TEST_SPLIT}"
  if [ "${TEST_FROM_TRAIN}" -eq 1 ]; then
    echo "NOTE: test split validated against train folder (test_use_train=1)."
  fi
else
  echo "==> Using existing train/test split (validated after filtering)"
fi

if [ ! -f "${TRAIN_CSV}" ] || [ ! -f "${VAL_CSV}" ]; then
  echo "==> Creating patient-level stratified val split (v2)"
  python3 - <<'PY'
import os
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedShuffleSplit
from src.data.csv_index import filter_missing_samples

root = Path("..")
dataset_dirs = ["dataset_windowing_img_overall", "dataset_img_ppc_seg", "dataset_img_ich_pcc"]
min_pos = int(os.environ.get("VAL_MIN_POS", "1"))
min_neg = int(os.environ.get("VAL_MIN_NEG", "1"))

df = pd.read_csv('../train_split_rows_v2.csv')
pat = df.groupby('PatientNumber')['Fracture_Yes_No'].max().reset_index()

for offset in range(200):
    seed = 42 + offset
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, val_idx = next(split.split(pat, pat['Fracture_Yes_No']))
    train_p = set(pat.iloc[train_idx]['PatientNumber'])
    val_p   = set(pat.iloc[val_idx]['PatientNumber'])
    train_df = df[df['PatientNumber'].isin(train_p)]
    val_df   = df[df['PatientNumber'].isin(val_p)]
    ok = True
    for d in dataset_dirs:
        val_f, _ = filter_missing_samples(val_df, root / d / "train")
        counts = val_f['Fracture_Yes_No'].value_counts().to_dict()
        pos = int(counts.get(1, 0))
        neg = int(counts.get(0, 0))
        if pos < min_pos or neg < min_neg:
            ok = False
            break
    if ok:
        train_df.to_csv('../train_split_rows_v2_train.csv', index=False)
        val_df.to_csv('../val_split_rows_v2.csv', index=False)
        print(f"Using seed {seed} | VAL class counts:", val_df['Fracture_Yes_No'].value_counts().to_dict())
        break
else:
    raise RuntimeError("Failed to create valid val split with both classes after filtering.")
PY
fi
export TRAIN_CSV="${TRAIN_CSV}"
export VAL_CSV="${VAL_CSV}"

CONFIGS=(
  "configs/benchmark_convnext_tiny_2p5d5_raw_splitv2.yaml"
  "configs/benchmark_convnext_tiny_2p5d5_ppc_splitv2.yaml"
  "configs/benchmark_convnext_tiny_2p5d5_ich_splitv2.yaml"
  "configs/benchmark_swin_t_2p5d5_raw_splitv2.yaml"
  "configs/benchmark_swin_t_2p5d5_ppc_splitv2.yaml"
  "configs/benchmark_swin_t_2p5d5_ich_splitv2.yaml"
)

SEEDS_ENV=${SEEDS:-"13 42 123 202 999"}

if [ "${SKIP_TRAIN:-0}" -eq 1 ]; then
  echo "==> Skipping training (SKIP_TRAIN=1)"
else
  echo "==> Running multi-seed training for all configs"
  for CFG in "${CONFIGS[@]}"; do
    echo "----> ${CFG}"
    SEEDS="${SEEDS_ENV}" bash ./scripts/run_single_multiseed.sh "${CFG}"
  done
fi

if [ "${DO_ENSEMBLE:-1}" -eq 1 ]; then
  echo "==> Generating predictions and top-k ensemble (optional)"
  ensure_preds_for_prefix() {
    local PREFIX=$1
    # Generate predictions for all runs of this prefix (needed for ensemble)
    for RUN_DIR in ${OUTPUT_DIR}/${PREFIX}_s*; do
      if [ -d "${RUN_DIR}" ]; then
        if [ ! -f "${RUN_DIR}/best.pt" ]; then
          echo "WARN: ${RUN_DIR} missing best.pt, skipping predictions"
          continue
        fi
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
      fi
    done
  }

  for CFG in "${CONFIGS[@]}"; do
    PREFIX=$(basename "${CFG}" .yaml)
    ensure_preds_for_prefix "${PREFIX}"
    python3 scripts/ensemble_single.py \
      --outputs "${OUTPUT_DIR}" \
      --prefix "${PREFIX}" \
      --top_k 3 \
      --threshold_patient \
      --out_dir "${OUTPUT_DIR}/ensemble_${PREFIX}"
  done
fi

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
    if not (r / "best.pt").exists():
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

if [ "${DO_GRADCAM:-1}" -eq 1 ]; then
  echo "==> Generating Grad-CAM + TTA for best runs"
  for CFG in "${CONFIGS[@]}"; do
    PREFIX=$(basename "${CFG}" .yaml)
    RUN_DIR=$(best_run "${PREFIX}")
    if [ -z "${RUN_DIR}" ]; then
      echo "WARN: no best run for ${PREFIX}, skipping Grad-CAM"
      continue
    fi
    if [ ! -f "${RUN_DIR}/best.pt" ]; then
      echo "WARN: ${RUN_DIR} missing best.pt, skipping Grad-CAM"
      continue
    fi
    OUT_DIR="${OUTPUT_DIR}/gradcam_${PREFIX}_tta"
    TMP_CFG="outputs/tmp_configs/$(basename "${RUN_DIR}")_tta_gradcam.yaml"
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
      --tta \
      --save_gradcam --save_overlay
    python3 -m src.infer \
      --weights "${RUN_DIR}/best.pt" \
      --config "${TMP_CFG}" \
      --split val \
      --tta \
      --save_gradcam --save_overlay

    # Copy overlays to flat folders for quick browsing
    mkdir -p "${OUTPUT_DIR}/overlays_test_flat_${PREFIX}_tta" "${OUTPUT_DIR}/overlays_val_flat_${PREFIX}_tta"
    find "${OUT_DIR}/gradcam_overlays/test" -type f -name "*.jpg" -exec cp -f {} "${OUTPUT_DIR}/overlays_test_flat_${PREFIX}_tta/" \;
    find "${OUT_DIR}/gradcam_overlays/val" -type f -name "*.jpg" -exec cp -f {} "${OUTPUT_DIR}/overlays_val_flat_${PREFIX}_tta/" \;
  done
fi

EXPORT_DIR="${EXPORT_TAG:-outputs_arch_upgrade_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${EXPORT_DIR}"

echo "==> Export bundle to ${EXPORT_DIR}"
for CFG in "${CONFIGS[@]}"; do
  PREFIX=$(basename "${CFG}" .yaml)
  # copy all runs
  for RUN_DIR in ${OUTPUT_DIR}/${PREFIX}_s*; do
    [ -d "${RUN_DIR}" ] || continue
    rsync -a "${RUN_DIR}/" "${EXPORT_DIR}/$(basename "${RUN_DIR}")/"
  done
  # copy ensemble if exists
  if [ -d "${OUTPUT_DIR}/ensemble_${PREFIX}" ]; then
    rsync -a "${OUTPUT_DIR}/ensemble_${PREFIX}/" "${EXPORT_DIR}/ensemble_${PREFIX}/"
  fi
  if [ -d "${OUTPUT_DIR}/gradcam_${PREFIX}_tta" ]; then
    rsync -a "${OUTPUT_DIR}/gradcam_${PREFIX}_tta/" "${EXPORT_DIR}/gradcam_${PREFIX}_tta/"
  fi
  if [ -d "${OUTPUT_DIR}/overlays_test_flat_${PREFIX}_tta" ]; then
    rsync -a "${OUTPUT_DIR}/overlays_test_flat_${PREFIX}_tta/" "${EXPORT_DIR}/overlays_test_flat_${PREFIX}_tta/"
  fi
  if [ -d "${OUTPUT_DIR}/overlays_val_flat_${PREFIX}_tta" ]; then
    rsync -a "${OUTPUT_DIR}/overlays_val_flat_${PREFIX}_tta/" "${EXPORT_DIR}/overlays_val_flat_${PREFIX}_tta/"
  fi
done

echo "==> Done"
