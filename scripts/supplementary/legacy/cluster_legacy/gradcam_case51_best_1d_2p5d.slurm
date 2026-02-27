#!/bin/bash
#SBATCH --job-name=ct_case51_cam
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/gradcam_case51_%j.out
#SBATCH --error=logs/gradcam_case51_%j.err

# Generate Grad-CAM for a single case (default: patient 51) using:
#  - best 1D run (auto-detect by METRIC)
#  - best 2.5D run (auto-detect by METRIC)
#
# Usage:
#   sbatch scripts/supplementary/legacy/cluster_legacy/gradcam_case51_best_1d_2p5d.slurm
#
# Optional env vars:
#   PATIENT=51
#   SPLIT=train                 # train/val/test (case 51 is usually in train)
#   METRIC=test.f2              # metric for selecting "best" run
#   RUN_DIR_1D=...              # override auto-detected 1D run dir
#   RUN_DIR_2P5D=...            # override auto-detected 2.5D run dir
#   OUT_ROOT=outputs_case51_cam_$(date +%Y%m%d_%H%M%S)
#   SAVE_OVERLAY=1              # 0 disables overlay images
#   TTA=0                       # 1 enables flip TTA during inference
#   VIS_DATASET=""              # optional dataset_dir override for overlay (absolute or relative)
#
# Outputs:
#   ${OUT_ROOT}/1d_<run>/gradcam_overlays/<split>/<patient>/*.jpg
#   ${OUT_ROOT}/2p5d_<run>/gradcam_overlays/<split>/<patient>/*.jpg

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-$PROJECT_ROOT}
VENV_PATH=${VENV_PATH:-$VENV_PATH}
TORCH_HOME=${TORCH_HOME:-$TORCH_HOME}

PATIENT="${PATIENT:-51}"
SPLIT="${SPLIT:-train}"
METRIC="${METRIC:-test.f2}"
OUT_ROOT="${OUT_ROOT:-outputs_case${PATIENT}_cam_$(date +%Y%m%d_%H%M%S)}"
SAVE_OVERLAY="${SAVE_OVERLAY:-1}"
TTA="${TTA:-0}"
VIS_DATASET="${VIS_DATASET:-}"

cd "${PROJECT_ROOT}"
source ~/.bashrc
source "${VENV_PATH}/bin/activate"

export TORCH_HOME
export PYTHONUNBUFFERED=1
export PYTHONPATH="$(pwd)"

mkdir -p logs outputs/tmp_configs "${OUT_ROOT}"

echo "========================================"
echo "Grad-CAM single case (CLUSTER)"
echo "========================================"
echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "PATIENT=${PATIENT}"
echo "SPLIT=${SPLIT}"
echo "METRIC=${METRIC}"
echo "OUT_ROOT=${OUT_ROOT}"
echo "SAVE_OVERLAY=${SAVE_OVERLAY}"
echo "TTA=${TTA}"
echo "VIS_DATASET=${VIS_DATASET:-<none>}"
echo "========================================"

pick_best_run() {
  local mode="$1"  # 1d | 2p5d
  python3 - <<PY
import json
from pathlib import Path

mode = "${mode}"
metric = "${METRIC}"
try:
    split, key = metric.split(".", 1)
except ValueError:
    raise SystemExit(f"Bad METRIC='{metric}' (use like: test.f2)")

patterns = []
if mode == "1d":
    patterns = [
        "outputs_newdataset_table1_1d_*/benchmark_*_1d_*_newds_*/metrics.json",
        "outputs*/outputs_newdataset_table1_1d_*/benchmark_*_1d_*_newds_*/metrics.json",
        "outputs*/benchmark_*_1d_*_newds_*/metrics.json",
        "output/outputs*/benchmark_*_1d_*_newds_*/metrics.json",
    ]
elif mode == "2p5d":
    patterns = [
        "outputs_newdataset_*/benchmark_*_2p5d_*_newds_*/metrics.json",
        "outputs*/benchmark_*_2p5d_*_newds_*/metrics.json",
        "output/outputs*/benchmark_*_2p5d_*_newds_*/metrics.json",
    ]
else:
    raise SystemExit(f"Unknown mode: {mode}")

best_dir = None
best_score = float("-inf")
seen = set()
for pat in patterns:
    for mf in Path(".").glob(pat):
        run_dir = mf.parent
        if run_dir in seen:
            continue
        seen.add(run_dir)
        name = run_dir.name
        if mode == "1d" and "_1d_" not in name:
            continue
        if mode == "2p5d" and "_2p5d_" not in name:
            continue
        if not (run_dir / "best.pt").is_file():
            continue
        if not (run_dir / "config.yaml").is_file():
            continue
        try:
            data = json.load(open(mf))
            score = float(data.get(split, {}).get(key))
        except Exception:
            continue
        if score > best_score:
            best_score = score
            best_dir = run_dir

print("" if best_dir is None else str(best_dir))
PY
}

RUN_DIR_1D="${RUN_DIR_1D:-}"
if [[ -z "${RUN_DIR_1D}" ]]; then
  RUN_DIR_1D="$(pick_best_run 1d)"
fi
if [[ -z "${RUN_DIR_1D}" || ! -f "${RUN_DIR_1D}/best.pt" ]]; then
  echo "ERROR: Could not auto-detect RUN_DIR_1D. Set RUN_DIR_1D=path/to/run_dir"
  exit 1
fi

RUN_DIR_2P5D="${RUN_DIR_2P5D:-}"
if [[ -z "${RUN_DIR_2P5D}" ]]; then
  RUN_DIR_2P5D="$(pick_best_run 2p5d)"
fi
if [[ -z "${RUN_DIR_2P5D}" || ! -f "${RUN_DIR_2P5D}/best.pt" ]]; then
  echo "ERROR: Could not auto-detect RUN_DIR_2P5D. Set RUN_DIR_2P5D=path/to/run_dir"
  exit 1
fi

echo "Best 1D run:   ${RUN_DIR_1D}"
echo "Best 2.5D run: ${RUN_DIR_2P5D}"

run_case() {
  local mode="$1"      # 1d | 2p5d
  local run_dir="$2"   # run folder containing best.pt/config.yaml/*_split*.csv

  local tag="${mode}_$(basename "${run_dir}")"
  local out_dir="${OUT_ROOT}/${tag}"
  local tmp_cfg="outputs/tmp_configs/${tag}_case${PATIENT}.yaml"

  python3 - <<PY
import yaml
cfg=yaml.safe_load(open("${run_dir}/config.yaml"))
cfg.setdefault("output", {})["dir"] = "${out_dir}"
yaml.safe_dump(cfg, open("${tmp_cfg}", "w"), sort_keys=False)
print("Wrote", "${tmp_cfg}")
PY

  infer_args=(--weights "${run_dir}/best.pt" --config "${tmp_cfg}" --split "${SPLIT}" --patient "${PATIENT}" --save_gradcam)
  if [[ "${SAVE_OVERLAY}" == "1" ]]; then
    infer_args+=(--save_overlay)
  fi
  if [[ "${TTA}" == "1" ]]; then
    infer_args+=(--tta)
  fi
  if [[ -n "${VIS_DATASET}" ]]; then
    infer_args+=(--vis_dataset "${VIS_DATASET}")
  fi

  echo "==> ${mode} | ${run_dir} | split=${SPLIT} | patient=${PATIENT}"
  python3 -m src.infer "${infer_args[@]}"

  echo "Saved overlays to: ${out_dir}/gradcam_overlays/${SPLIT}/${PATIENT}/"
}

run_case 1d "${RUN_DIR_1D}"
run_case 2p5d "${RUN_DIR_2P5D}"

echo "Done: ${OUT_ROOT}"

