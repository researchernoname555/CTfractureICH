#!/bin/bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/require_slurm_job.sh"

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PROJECT_ROOT}"

export PYTHONUNBUFFERED=1
export PYTHONPATH="${PROJECT_ROOT}"
export TORCH_HOME="${TORCH_HOME:-$TORCH_HOME}"

BASE_OUTPUT_DIR="${BASE_OUTPUT_DIR:-}"
OUT_TTA="${OUT_TTA:-outputs_newdataset_tta_$(date +%Y%m%d_%H%M%S)}"
TOP_K="${TOP_K:-1}"
VAL_MIN_POS="${VAL_MIN_POS:-2}"
VAL_MIN_NEG="${VAL_MIN_NEG:-2}"
VAL_SEED="${VAL_SEED:-42}"
COPY_STAGE_WEIGHTS="${COPY_STAGE_WEIGHTS:-0}"

if [ -z "${BASE_OUTPUT_DIR}" ]; then
  echo "ERROR: BASE_OUTPUT_DIR is not set"
  exit 1
fi

PREFIXES=(
  "benchmark_resnet50_2p5d_overall_newds"
  "benchmark_resnet50_2p5d_skull_newds"
  "benchmark_resnet50_2p5d_ich_newds"
  "benchmark_vgg16_2p5d_overall_newds"
  "benchmark_vgg16_2p5d_skull_newds"
  "benchmark_vgg16_2p5d_ich_newds"
  "benchmark_convnext_tiny_2p5d_overall_newds"
  "benchmark_convnext_tiny_2p5d_skull_newds"
  "benchmark_convnext_tiny_2p5d_ich_newds"
)

mkdir -p "${OUT_TTA}" outputs/tmp_configs

echo "==> BASE_OUTPUT_DIR: ${BASE_OUTPUT_DIR}"
echo "==> OUT_TTA: ${OUT_TTA}"
echo "==> TOP_K: ${TOP_K}"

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

echo "==> TTA inference"
for prefix in "${PREFIXES[@]}"; do
  echo "==> ${prefix}"
  shopt -s nullglob
  runs=( "${BASE_OUTPUT_DIR}/${prefix}"_* )
  shopt -u nullglob
  if [ "${#runs[@]}" -eq 0 ]; then
    echo "WARNING: no runs found for ${prefix} in ${BASE_OUTPUT_DIR}"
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
    mv "${OUT_TTA}/newdataset_table.${ext}" "${OUT_TTA}/newdataset_tta_table.${ext}"
  fi
done

echo "==> Done"
