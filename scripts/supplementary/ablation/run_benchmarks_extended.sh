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
  benchmark_resnet50_cosine.yaml
  benchmark_resnet50_focal.yaml
  benchmark_resnet50_norm.yaml
  benchmark_efficientnet_b0.yaml
  benchmark_densenet121.yaml
  benchmark_convnext_tiny.yaml
  benchmark_resnet50_crop.yaml
  benchmark_resnet50_2p5d.yaml
  benchmark_resnet50_2p5d_crop.yaml
  benchmark_swin_t.yaml
  benchmark_swin_t_2p5d.yaml
  benchmark_swin_t_crop.yaml
  benchmark_swin_t_2p5d_crop.yaml
  benchmark_swin_t_2p5d_crop_cosine.yaml
  benchmark_vit_b16.yaml
  benchmark_vit_b16_2p5d.yaml
  benchmark_vit_b16_crop.yaml
  benchmark_vit_b16_crop_focal.yaml
)

for cfg in "${CONFIGS[@]}"; do
  echo "==> Running $cfg"
  python3 -m src.train --config "$CONFIG_DIR/$cfg"
  echo ""
done
