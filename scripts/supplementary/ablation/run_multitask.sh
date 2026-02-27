#!/bin/bash
set -euo pipefail

# ========================================
# Multi-Task Learning Training Script
# Similar to run_all.sh but for multi-task models
# ========================================

export TORCH_HOME="${TORCH_HOME:-$TORCH_HOME}"

echo "========================================"
echo "Multi-Task Learning Training"
echo "========================================"
echo "TORCH_HOME: $TORCH_HOME"
echo "PWD: $(pwd)"
echo "========================================"

# Create output directory
mkdir -p outputs

# ========================================
# Train Multi-Task Models
# ========================================

echo ""
echo "==> [1/3] Training Multi-Task ResNet50"
python3 -m src.train_multitask --config configs/multitask_resnet50.yaml

echo ""
echo "==> [2/3] Training Multi-Task EfficientNet-B0"
python3 -m src.train_multitask --config configs/multitask_efficientnet_b0.yaml

echo ""
echo "==> [3/3] Training Multi-Task ResNet18"
python3 -m src.train_multitask --config configs/multitask_resnet18.yaml

# ========================================
# Summarize Results
# ========================================

echo ""
echo "========================================"
echo "Summarizing results..."
echo "========================================"

python3 scripts/summarize_runs.py \
  --outputs outputs \
  --out outputs/summary_multitask.csv

echo ""
echo "✓ Multi-task training complete!"
echo "✓ Summary: outputs/summary_multitask.csv"
