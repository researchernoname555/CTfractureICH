#!/bin/bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/require_slurm_job.sh"

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PROJECT_ROOT}"

export PYTHONUNBUFFERED=1
export PYTHONPATH="${PROJECT_ROOT}"
export TORCH_HOME="${TORCH_HOME:-$TORCH_HOME}"

OUTPUT_DIR="${OUTPUT_DIR:-outputs_newdataset_hard_$(date +%Y%m%d_%H%M%S)}"
OUT_TTA="${OUT_TTA:-${OUTPUT_DIR}_tta}"
TOP_K="${TOP_K:-3}"
SEEDS="${SEEDS:-13 42 123}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
HNM="${HNM:-0}"
HNM_REPEAT="${HNM_REPEAT:-2}"
GLOBAL_THR_LOCK="${GLOBAL_THR_LOCK:-0}"
GLOBAL_THR_FILE="${GLOBAL_THR_FILE:-${OUT_TTA}/global_threshold.json}"
VAL_MIN_POS="${VAL_MIN_POS:-2}"
VAL_MIN_NEG="${VAL_MIN_NEG:-2}"
VAL_SEED="${VAL_SEED:-42}"
COPY_STAGE_WEIGHTS="${COPY_STAGE_WEIGHTS:-0}"

CONFIGS=(
  configs/hard_swin_t_2p5d7_overall_newds.yaml
  configs/hard_convnext_tiny_2p5d7_skull_newds.yaml
  configs/hard_convnext_tiny_2p5d3_ich_newds.yaml
)

PREFIXES=(
  "hard_swin_t_2p5d9_overall_newds"
  "hard_convnext_tiny_2p5d9_skull_newds"
  "hard_convnext_tiny_2p5d3_ich_newds"
)

mkdir -p "${OUTPUT_DIR}" "${OUT_TTA}" outputs/tmp_configs

echo "==> OUTPUT_DIR=${OUTPUT_DIR}"
echo "==> OUT_TTA=${OUT_TTA}"
echo "==> SEEDS=${SEEDS}"
echo "==> HNM=${HNM} (repeat=${HNM_REPEAT})"
echo "==> GLOBAL_THR_LOCK=${GLOBAL_THR_LOCK}"

echo "==> Rebuilding val split (patient-level, filtered) for new dataset"
python3 - <<'PY'
import os
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedShuffleSplit
from src.data.csv_index import filter_missing_samples

root = Path(".")
train_split = root / "train_split_rows.csv"
if not train_split.exists():
    raise FileNotFoundError(train_split)

df = pd.read_csv(train_split)
pat = df.groupby("PatientNumber")["Fracture_Yes_No"].max().reset_index()

dataset_dirs = [
    root / "dataset/dataset_windowing_img_overall",
    root / "dataset/dataset_windowing_img_skull",
    root / "dataset/dataset_img_ich_brain_bone",
]

min_pos = int(os.environ.get("VAL_MIN_POS", "2"))
min_neg = int(os.environ.get("VAL_MIN_NEG", "2"))
seed = int(os.environ.get("VAL_SEED", "42"))

ok = False
for offset in range(200):
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed + offset)
    train_idx, val_idx = next(split.split(pat, pat["Fracture_Yes_No"]))
    train_p = set(pat.iloc[train_idx]["PatientNumber"])
    val_p = set(pat.iloc[val_idx]["PatientNumber"])
    train_df = df[df["PatientNumber"].isin(train_p)]
    val_df = df[df["PatientNumber"].isin(val_p)]

    ok = True
    for d in dataset_dirs:
        val_f, _ = filter_missing_samples(val_df, d / "train")
        counts = val_f.groupby("PatientNumber")["Fracture_Yes_No"].max().value_counts().to_dict()
        if counts.get(1, 0) < min_pos or counts.get(0, 0) < min_neg:
            ok = False
            break
    if ok:
        break

if not ok:
    raise RuntimeError(f"Failed to build val split with >= {min_pos} pos and >= {min_neg} neg after filtering.")

train_df.to_csv(root / "train_split_rows_newds_train.csv", index=False)
val_df.to_csv(root / "val_split_rows_newds.csv", index=False)
print("Wrote:", root / "train_split_rows_newds_train.csv")
print("Wrote:", root / "val_split_rows_newds.csv")
PY

if [ "${SKIP_TRAIN}" != "1" ]; then
  echo "==> Training hard-effort configs (3 seeds)"
  for cfg in "${CONFIGS[@]}"; do
    base_name="$(python3 - <<PY
import yaml
cfg = yaml.safe_load(open("${cfg}"))
print(cfg.get("run_name", "run"))
PY
)"
    for seed in ${SEEDS}; do
      run_name="${base_name}_s${seed}"
      echo "==> ${cfg} seed ${seed} -> ${run_name}"
      OUTPUT_DIR="${OUTPUT_DIR}" python3 -m src.train --config "${cfg}" --seed "${seed}" --run_name "${run_name}"
      if [ "${HNM}" = "1" ]; then
        shopt -s nullglob
        candidates=( "${OUTPUT_DIR}/${run_name}"_* )
        shopt -u nullglob
        run_dir="${candidates[0]:-}"
        if [ -z "${run_dir}" ]; then
          echo "WARNING: cannot find run dir for ${run_name}"
          continue
        fi
        if [ -f "${run_dir}/best.pt" ] && [ -f "${run_dir}/config.yaml" ]; then
          echo "==> HNM: infer train for ${run_dir}"
          python3 -m src.infer --weights "${run_dir}/best.pt" --config "${run_dir}/config.yaml" --split train
          if [ -f "outputs/predictions_train.csv" ]; then
            cp -f outputs/predictions_train.csv "${run_dir}/predictions_train.csv"
          else
            echo "WARNING: outputs/predictions_train.csv not found"
          fi
          hnm_train_csv="${run_dir}/train_split_hnm.csv"
          python3 scripts/hard_negative_mining.py \
            --train_csv "${run_dir}/train_split_used.csv" \
            --predictions "${run_dir}/predictions_train.csv" \
            --threshold_json "${run_dir}/threshold.json" \
            --out_csv "${hnm_train_csv}" \
            --repeat "${HNM_REPEAT}"
          hnm_run_name="${run_name}_hnm"
          echo "==> HNM retrain -> ${hnm_run_name}"
          OUTPUT_DIR="${OUTPUT_DIR}" python3 -m src.train \
            --config "${cfg}" --seed "${seed}" --run_name "${hnm_run_name}" \
            --train_csv "${hnm_train_csv}" --val_csv val_split_rows_newds.csv
        else
          echo "WARNING: missing best.pt/config.yaml for ${run_name}, skip HNM"
        fi
      fi
    done
  done
else
  echo "==> SKIP_TRAIN=1 (skip training)"
fi

echo "==> TTA inference + ensemble"
for prefix in "${PREFIXES[@]}"; do
  echo "==> ${prefix}"
  shopt -s nullglob
  runs=( "${OUTPUT_DIR}/${prefix}"_* )
  shopt -u nullglob
  if [ "${HNM}" = "1" ]; then
    shopt -s nullglob
    runs_hnm=( "${OUTPUT_DIR}/${prefix}"_*_hnm_* )
    shopt -u nullglob
    if [ "${#runs_hnm[@]}" -gt 0 ]; then
      runs=( "${runs_hnm[@]}" )
    fi
  fi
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
    stage="${OUT_TTA}/${run_name}"
    mkdir -p "${stage}"

    weights_path="${run}/best.pt"
    if [ "${COPY_STAGE_WEIGHTS}" = "1" ]; then
      cp -f "${run}/best.pt" "${stage}/best.pt"
      weights_path="${stage}/best.pt"
    else
      rm -f "${stage}/best.pt"
    fi
    cp -f "${run}/config.yaml" "${stage}/config.yaml"
    if [ -f "${run}/metrics.json" ]; then
      cp -f "${run}/metrics.json" "${stage}/metrics.json"
    fi
    cp -f test_split_rows.csv "${stage}/test_split_used.csv"
    cp -f val_split_rows_newds.csv "${stage}/val_split.csv"

    tmp_cfg="outputs/tmp_configs/${run_name}_tta_newds.yaml"
    python3 - <<PY
import yaml
cfg = yaml.safe_load(open("${run}/config.yaml"))
cfg.setdefault("output", {})["dir"] = "${stage}"
yaml.safe_dump(cfg, open("${tmp_cfg}","w"))
print("Wrote", "${tmp_cfg}")
PY

    python3 -m src.infer --weights "${weights_path}" --config "${tmp_cfg}" --split val --tta
    python3 -m src.infer --weights "${weights_path}" --config "${tmp_cfg}" --split test --tta
  done

  echo "==> Ensemble top-${TOP_K} for ${prefix}"
  python3 scripts/ensemble_single.py \
    --outputs "${OUT_TTA}" \
    --prefix "${prefix}" \
    --top_k "${TOP_K}" \
    --out_dir "${OUT_TTA}/ensemble_${prefix}_tta"
done

echo "==> Generating paper table (ensemble-only)"
python3 scripts/generate_newdataset_table.py --outputs "${OUT_TTA}" --out_dir "${OUT_TTA}" --ensemble_only
for ext in csv md tex; do
  if [ -f "${OUT_TTA}/newdataset_table.${ext}" ]; then
    mv "${OUT_TTA}/newdataset_table.${ext}" "${OUT_TTA}/newdataset_hard_effort_table.${ext}"
  fi
done

if [ "${GLOBAL_THR_LOCK}" = "1" ]; then
  echo "==> Computing global threshold (lock)"
  python3 scripts/compute_global_threshold.py --inputs "${OUT_TTA}" --out "${GLOBAL_THR_FILE}"
  GLOBAL_THR=$(python3 - <<PY
import json
print(json.load(open("${GLOBAL_THR_FILE}"))["threshold"])
PY
)
  echo "==> Global threshold: ${GLOBAL_THR}"
  python3 scripts/generate_newdataset_table.py \
    --outputs "${OUT_TTA}" --out_dir "${OUT_TTA}" --ensemble_only \
    --fixed_threshold "${GLOBAL_THR}"
  for ext in csv md tex; do
    if [ -f "${OUT_TTA}/newdataset_table.${ext}" ]; then
      mv "${OUT_TTA}/newdataset_table.${ext}" "${OUT_TTA}/newdataset_hard_effort_table_global_thr.${ext}"
    fi
  done
fi

echo "==> Done"
