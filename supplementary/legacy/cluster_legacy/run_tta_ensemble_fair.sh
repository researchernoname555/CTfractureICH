#!/bin/bash
set -euo pipefail

# Rerun val-split (patient-level, filtered) + TTA inference + ensemble (slice-level focus)
# This avoids re-training and ensures val has both classes after filtering.
#
# Usage (example):
#   sbatch --partition=gpu --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=12:00:00 \
#     --output logs/tta_fair_%j.out \
#     --wrap "cd $PROJECT_ROOT && \
#             source $VENV_PATH/bin/activate && \
#             export TORCH_HOME=$TORCH_HOME && \
#             export OUTPUT_DIR=outputs && \
#             OUT_TTA=outputs_tta_compare_fair_$(date +%Y%m%d_%H%M%S) \
#             TOP_K=3 VAL_MIN_POS=2 VAL_MIN_NEG=2 \
#             ./scripts/supplementary/legacy/cluster_legacy/run_tta_ensemble_fair.sh"

export PYTHONUNBUFFERED=1
export PYTHONPATH="$(pwd)"
export TORCH_HOME="${TORCH_HOME:-$TORCH_HOME}"

OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
OUT_TTA="${OUT_TTA:-outputs_tta_compare_fair_$(date +%Y%m%d_%H%M%S)}"
TOP_K="${TOP_K:-3}"
VAL_MIN_POS="${VAL_MIN_POS:-2}"
VAL_MIN_NEG="${VAL_MIN_NEG:-2}"
VAL_SEED="${VAL_SEED:-42}"
TEST_FROM_TRAIN="${TEST_FROM_TRAIN:-1}"

PREFIXES=(
  "benchmark_resnet50_2p5d_raw_splitv2"
  "benchmark_resnet50_2p5d_ppc_splitv2"
  "benchmark_resnet50_2p5d_ich_splitv2"
)

mkdir -p "${OUT_TTA}" outputs/tmp_configs

echo "==> OUT_TTA: ${OUT_TTA}"
echo "==> OUTPUT_DIR: ${OUTPUT_DIR}"
echo "==> TOP_K: ${TOP_K}"

echo "==> Rebuilding val split (patient-level, filtered)"
python3 - <<'PY'
import os
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedShuffleSplit
from src.data.csv_index import filter_missing_samples

root = Path("..")
dataset_dirs = ["dataset_windowing_img_overall", "dataset_img_ppc_seg", "dataset_img_ich_pcc"]
min_pos = int(os.environ.get("VAL_MIN_POS", "2"))
min_neg = int(os.environ.get("VAL_MIN_NEG", "2"))
seed = int(os.environ.get("VAL_SEED", "42"))
test_from_train = bool(int(os.environ.get("TEST_FROM_TRAIN", "1")))

train_split = root / "train_split_rows_v2.csv"
if not train_split.exists():
    raise FileNotFoundError(train_split)

df = pd.read_csv(train_split)
pat = df.groupby("PatientNumber")["Fracture_Yes_No"].max().reset_index()

ok = False
for offset in range(200):
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed + offset)
    train_idx, val_idx = next(split.split(pat, pat["Fracture_Yes_No"]))
    train_p = set(pat.iloc[train_idx]["PatientNumber"])
    val_p = set(pat.iloc[val_idx]["PatientNumber"])
    train_df = df[df["PatientNumber"].isin(train_p)]
    val_df = df[df["PatientNumber"].isin(val_p)]

    # validate after filtering for each dataset (val uses train folder)
    ok = True
    split_root = "train" if test_from_train else "test"
    for d in dataset_dirs:
        val_f, _ = filter_missing_samples(val_df, root / d / split_root)
        counts = val_f.groupby("PatientNumber")["Fracture_Yes_No"].max().value_counts().to_dict()
        if counts.get(1, 0) < min_pos or counts.get(0, 0) < min_neg:
            ok = False
            break
    if ok:
        break

if not ok:
    raise RuntimeError(f"Failed to build val split with >= {min_pos} pos and >= {min_neg} neg after filtering.")

train_df.to_csv(root / "train_split_rows_v2_train.csv", index=False)
val_df.to_csv(root / "val_split_rows_v2.csv", index=False)
print("Wrote:", root / "train_split_rows_v2_train.csv")
print("Wrote:", root / "val_split_rows_v2.csv")
PY

echo "==> TTA inference (using new val split)"
for prefix in "${PREFIXES[@]}"; do
  echo "==> ${prefix}"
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
    stage="${OUT_TTA}/${run_name}"
    mkdir -p "${stage}"

    # stage weights + splits (infer uses run_dir = weights parent)
    cp -f "${run}/best.pt" "${stage}/best.pt"
    cp -f "${run}/config.yaml" "${stage}/config.yaml"
    if [ -f "${run}/test_split_used.csv" ]; then
      cp -f "${run}/test_split_used.csv" "${stage}/test_split_used.csv"
    else
      cp -f ../test_split_rows_v2.csv "${stage}/test_split_used.csv"
    fi
    cp -f ../val_split_rows_v2.csv "${stage}/val_split.csv"
    [ -f "${run}/metrics.json" ] && cp -f "${run}/metrics.json" "${stage}/metrics.json"

    tmp_cfg="outputs/tmp_configs/${run_name}_tta_fair.yaml"
    python3 - <<PY
import yaml
cfg = yaml.safe_load(open("${run}/config.yaml"))
cfg.setdefault("output", {})["dir"] = "${stage}"
yaml.safe_dump(cfg, open("${tmp_cfg}","w"))
print("Wrote", "${tmp_cfg}")
PY

    python3 -m src.infer --weights "${stage}/best.pt" --config "${tmp_cfg}" --split val --tta
    python3 -m src.infer --weights "${stage}/best.pt" --config "${tmp_cfg}" --split test --tta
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
import os

out_tta = Path(os.environ.get("OUT_TTA", "outputs_tta_compare_fair"))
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
