#!/bin/bash
set -euo pipefail

CONFIGS=(
  "configs/two_stream_fusion_concat.yaml"
  "configs/two_stream_fusion_sum.yaml"
  "configs/two_stream_fusion_gated_concat.yaml"
  "configs/two_stream_fusion_gated_sum.yaml"
)

for cfg in "${CONFIGS[@]}"; do
  echo "==> Running $cfg"
  python3 -m src.train_two_stream --config "$cfg"
done
