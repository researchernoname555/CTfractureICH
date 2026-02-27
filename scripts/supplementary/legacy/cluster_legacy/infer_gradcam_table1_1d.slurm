#!/bin/bash
#SBATCH --job-name=ct_gradcam_1d
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/gradcam_1d_%j.out

# Grad-CAM for Table-1 1D runs (ResNet50 / VGG16 / ConvNeXt-Tiny=model-3)
#
# Usage:
#   sbatch scripts/supplementary/legacy/cluster_legacy/infer_gradcam_table1_1d.slurm
#
# Optional env vars:
#   RUN_ROOT=outputs_newdataset_table1_1d_20260212_002005
#   SPLITS="test"              # or: "val test"
#   ONLY_ARCH=convnext_tiny    # or: resnet50 / vgg16
#   SAVE_OVERLAY=1             # 0 disables overlay images
#   TTA=0                      # 1 enables flip TTA during inference
#   VIS_DATASET=""             # optional dataset_dir override for overlay (absolute or relative)

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-$PROJECT_ROOT}
VENV_PATH=${VENV_PATH:-$VENV_PATH}
TORCH_HOME=${TORCH_HOME:-$TORCH_HOME}

cd "${PROJECT_ROOT}"
source ~/.bashrc
source "${VENV_PATH}/bin/activate"

export TORCH_HOME
export PYTHONUNBUFFERED=1
export PYTHONPATH="$(pwd)"

mkdir -p logs outputs/tmp_configs

RUN_ROOT="${RUN_ROOT:-}"
if [[ -z "${RUN_ROOT}" ]]; then
  RUN_ROOT="$(ls -td outputs_newdataset_table1_1d_* 2>/dev/null | head -n 1 || true)"
fi
if [[ -z "${RUN_ROOT}" ]]; then
  echo "ERROR: RUN_ROOT not set and no outputs_newdataset_table1_1d_* found in ${PROJECT_ROOT}"
  exit 1
fi

SPLITS="${SPLITS:-test}"
ONLY_ARCH="${ONLY_ARCH:-}"
SAVE_OVERLAY="${SAVE_OVERLAY:-1}"
TTA="${TTA:-0}"
VIS_DATASET="${VIS_DATASET:-}"

echo "========================================"
echo "Grad-CAM (1D) on CLUSTER"
echo "========================================"
echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "RUN_ROOT=${RUN_ROOT}"
echo "SPLITS=${SPLITS}"
echo "ONLY_ARCH=${ONLY_ARCH:-<all>}"
echo "SAVE_OVERLAY=${SAVE_OVERLAY}"
echo "TTA=${TTA}"
echo "VIS_DATASET=${VIS_DATASET:-<none>}"
echo "========================================"

shopt -s nullglob
weights_list=( "${RUN_ROOT}"/benchmark_*_1d_*_newds_*/best.pt )
shopt -u nullglob

if [[ "${#weights_list[@]}" -eq 0 ]]; then
  echo "ERROR: No best.pt found under ${RUN_ROOT}/benchmark_*_1d_*_newds_*/best.pt"
  exit 1
fi

for weights in "${weights_list[@]}"; do
  run_dir="$(dirname "${weights}")"
  cfg_path="${run_dir}/config.yaml"
  if [[ ! -f "${cfg_path}" ]]; then
    echo "SKIP (missing config.yaml): ${run_dir}"
    continue
  fi

  if [[ -n "${ONLY_ARCH}" ]]; then
    arch="$(python3 - <<PY
import yaml
cfg=yaml.safe_load(open("${cfg_path}"))
print(cfg.get("model", {}).get("arch", ""))
PY
)"
    if [[ "${arch}" != "${ONLY_ARCH}" ]]; then
      echo "SKIP (arch=${arch} != ${ONLY_ARCH}): ${run_dir}"
      continue
    fi
  fi

  tmp_cfg="outputs/tmp_configs/$(basename "${run_dir}")_infer_gradcam_1d.yaml"
  python3 - <<PY
import yaml
cfg=yaml.safe_load(open("${cfg_path}"))
# Write outputs inside the run directory to avoid collisions with other runs
cfg.setdefault("output", {})["dir"] = "${run_dir}"
yaml.safe_dump(cfg, open("${tmp_cfg}", "w"), sort_keys=False)
print("Wrote", "${tmp_cfg}")
PY

  for split in ${SPLITS}; do
    echo "==> ${run_dir} | split=${split}"
    infer_args=(--weights "${weights}" --config "${tmp_cfg}" --split "${split}" --save_gradcam)
    if [[ "${SAVE_OVERLAY}" == "1" ]]; then
      infer_args+=(--save_overlay)
    fi
    if [[ "${TTA}" == "1" ]]; then
      infer_args+=(--tta)
    fi
    if [[ -n "${VIS_DATASET}" ]]; then
      infer_args+=(--vis_dataset "${VIS_DATASET}")
    fi
    python3 -m src.infer "${infer_args[@]}"
  done
done

echo "Done"

