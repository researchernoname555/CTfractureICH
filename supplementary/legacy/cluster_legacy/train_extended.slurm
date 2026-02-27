#!/bin/bash
#SBATCH --job-name=ct_extended
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=96:00:00
#SBATCH --output=logs/extended_%j.out

# ========================================
# CT Extended Benchmarks
# Includes augmentation, focal loss, etc.
# Dataset: dataset_windowing_img_overall (CORRECT)
# ========================================

set -euo pipefail

# Configuration
PROJECT_ROOT=$PROJECT_ROOT
VENV_PATH=$VENV_PATH
TORCH_HOME=$TORCH_HOME

# Setup
cd $PROJECT_ROOT
source ~/.bashrc
source $VENV_PATH/bin/activate

export TORCH_HOME=$TORCH_HOME
export PYTHONUNBUFFERED=1

mkdir -p logs

echo "========================================"
echo "Starting CT Extended Benchmarks"
echo "========================================"
echo "Dataset: dataset_windowing_img_overall"
echo "========================================"

# ========================================
# EXTENDED BENCHMARKS
# ========================================

# 1. Augmentation variants
echo "==> [1/15] ResNet18 + Augmentation"
python -m src.train --config configs/benchmark_resnet18_aug.yaml

echo "==> [2/15] ResNet34 + Augmentation"
python -m src.train --config configs/benchmark_resnet34_aug.yaml

echo "==> [3/15] EfficientNet-B0 + Augmentation"
python -m src.train --config configs/benchmark_efficientnet_b0_aug.yaml

# 2. Focal Loss variants
echo "==> [4/15] ResNet18 + Focal Loss"
python -m src.train --config configs/benchmark_resnet18_focal.yaml

echo "==> [5/15] ResNet34 + Focal Loss"
python -m src.train --config configs/benchmark_resnet34_focal.yaml

echo "==> [6/15] EfficientNet-B0 + Focal Loss"
python -m src.train --config configs/benchmark_efficientnet_b0_focal.yaml

# 3. Weighted Sampler variants
echo "==> [7/15] ResNet18 + Weighted Sampler"
python -m src.train --config configs/benchmark_resnet18_sampler.yaml

echo "==> [8/15] EfficientNet-B0 + Weighted Sampler"
python -m src.train --config configs/benchmark_efficientnet_b0_sampler.yaml

# 4. Cosine Scheduler variants
echo "==> [9/15] ResNet18 + Cosine Scheduler"
python -m src.train --config configs/benchmark_resnet18_cosine.yaml

echo "==> [10/15] EfficientNet-B0 + Cosine Scheduler"
python -m src.train --config configs/benchmark_efficientnet_b0_cosine.yaml

# 5. Normalization variants
echo "==> [11/15] ResNet18 + Normalization"
python -m src.train --config configs/benchmark_resnet18_norm.yaml

echo "==> [12/15] EfficientNet-B0 + Normalization"
python -m src.train --config configs/benchmark_efficientnet_b0_norm.yaml

# 6. 2.5D variants
echo "==> [13/15] ResNet18 + 2.5D"
python -m src.train --config configs/benchmark_resnet18_2.5d.yaml

echo "==> [14/15] EfficientNet-B0 + 2.5D"
python -m src.train --config configs/benchmark_efficientnet_b0_2.5d.yaml

# 7. Head Cropping variant
echo "==> [15/15] ResNet18 + Head Cropping"
python -m src.train --config configs/benchmark_resnet18_crop.yaml

# ========================================
# RESULTS SUMMARY
# ========================================
echo ""
echo "========================================"
echo "Extended benchmarks completed!"
echo "========================================"

python scripts/summarize_runs.py --outputs outputs --out outputs/summary_extended.csv

echo "Results saved to: outputs/summary_extended.csv"
echo "Done!"
