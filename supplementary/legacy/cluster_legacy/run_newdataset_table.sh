#!/bin/bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export PYTHONPATH="$(pwd)"
export TORCH_HOME="${TORCH_HOME:-$TORCH_HOME}"
export OUTPUT_DIR="${OUTPUT_DIR:-outputs}"

CONFIGS=(
  configs/benchmark_resnet50_2p5d_overall_newds.yaml
  configs/benchmark_resnet50_2p5d_skull_newds.yaml
  configs/benchmark_resnet50_2p5d_ich_newds.yaml
  configs/benchmark_vgg16_2p5d_overall_newds.yaml
  configs/benchmark_vgg16_2p5d_skull_newds.yaml
  configs/benchmark_vgg16_2p5d_ich_newds.yaml
  configs/benchmark_convnext_tiny_2p5d_overall_newds.yaml
  configs/benchmark_convnext_tiny_2p5d_skull_newds.yaml
  configs/benchmark_convnext_tiny_2p5d_ich_newds.yaml
)

echo "==> OUTPUT_DIR=${OUTPUT_DIR}"
for cfg in "${CONFIGS[@]}"; do
  echo "==> Running ${cfg}"
  python3 -m src.train --config "${cfg}"
done

echo "==> Generating paper table"
python3 scripts/generate_newdataset_table.py --outputs "${OUTPUT_DIR}" --out_dir "${OUTPUT_DIR}"
echo "==> Done"
