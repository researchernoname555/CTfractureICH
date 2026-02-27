#!/bin/bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/require_slurm_job.sh"

if [ $# -lt 2 ]; then
  echo "Usage: $0 <mode:1d|2p5d> <model:resnet50|vgg16|convnext_tiny>"
  exit 1
fi

MODE="$1"
MODEL="$2"

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PROJECT_ROOT}"

export PYTHONUNBUFFERED=1
export PYTHONPATH="${PROJECT_ROOT}"
SEEDS="${SEEDS:-13 42 123 202 999}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs}"

CONFIGS=()
if [ "${MODE}" = "1d" ]; then
  case "${MODEL}" in
    resnet50)
      CONFIGS=(
        configs/benchmark_resnet50_1d_overall_newds.yaml
        configs/benchmark_resnet50_1d_skull_newds.yaml
        configs/benchmark_resnet50_1d_ich_newds.yaml
      )
      ;;
    vgg16)
      CONFIGS=(
        configs/benchmark_vgg16_1d_overall_newds.yaml
        configs/benchmark_vgg16_1d_skull_newds.yaml
        configs/benchmark_vgg16_1d_ich_newds.yaml
      )
      ;;
    convnext_tiny)
      CONFIGS=(
        configs/benchmark_convnext_tiny_1d_overall_newds.yaml
        configs/benchmark_convnext_tiny_1d_skull_newds.yaml
        configs/benchmark_convnext_tiny_1d_ich_newds.yaml
      )
      ;;
    *)
      echo "Unknown model for 1d: ${MODEL}"
      exit 1
      ;;
  esac
elif [ "${MODE}" = "2p5d" ]; then
  case "${MODEL}" in
    resnet50)
      CONFIGS=(
        configs/benchmark_resnet50_2p5d_overall_newds.yaml
        configs/benchmark_resnet50_2p5d_skull_newds.yaml
        configs/benchmark_resnet50_2p5d_ich_newds.yaml
      )
      ;;
    vgg16)
      CONFIGS=(
        configs/benchmark_vgg16_2p5d_overall_newds.yaml
        configs/benchmark_vgg16_2p5d_skull_newds.yaml
        configs/benchmark_vgg16_2p5d_ich_newds.yaml
      )
      ;;
    convnext_tiny)
      CONFIGS=(
        configs/benchmark_convnext_tiny_2p5d_overall_newds.yaml
        configs/benchmark_convnext_tiny_2p5d_skull_newds.yaml
        configs/benchmark_convnext_tiny_2p5d_ich_newds.yaml
      )
      ;;
    *)
      echo "Unknown model for 2p5d: ${MODEL}"
      exit 1
      ;;
  esac
else
  echo "Unknown mode: ${MODE}"
  exit 1
fi

echo "========================================"
echo "Model family multiseed run"
echo "MODE=${MODE}"
echo "MODEL=${MODEL}"
echo "SEEDS=${SEEDS}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "========================================"

for cfg in "${CONFIGS[@]}"; do
  OUTPUT_DIR="${OUTPUT_DIR}" SEEDS="${SEEDS}" bash scripts/run_single_multiseed.sh "${cfg}"
done

echo "Done: mode=${MODE}, model=${MODEL}"
