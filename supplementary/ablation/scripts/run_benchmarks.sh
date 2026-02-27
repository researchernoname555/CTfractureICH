#!/bin/bash
set -euo pipefail

CONFIG_DIR="configs"
CONFIGS=(
  benchmark_resnet18.yaml
  benchmark_resnet34.yaml
  benchmark_resnet50.yaml
  benchmark_simplecnn.yaml
  benchmark_resnet18_aug.yaml
  benchmark_resnet18_focal.yaml
  benchmark_resnet18_weighted.yaml
  benchmark_resnet18_cosine.yaml
  benchmark_resnet18_norm.yaml
)

for cfg in "${CONFIGS[@]}"; do
  echo "==> Running $cfg"
  python3 -m src.train --config "$CONFIG_DIR/$cfg"
  echo ""
done
