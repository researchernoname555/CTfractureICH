#!/bin/bash
#SBATCH --job-name=ct_multitask
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=logs/multitask_%j.out

# ========================================
# Multi-Task Learning for CT Fracture Classification
# Uses bleeding + parenchymal segmentation to help fracture classification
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
echo "Multi-Task Learning Training"
echo "========================================"
echo "Main task: Fracture classification"
echo "Auxiliary tasks:"
echo "  - Bleeding segmentation"
echo "  - Parenchymal segmentation"
echo "  - Hemorrhage type classification"
echo "========================================"
echo "Python: $(which python)"
echo "CUDA: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "========================================"

# Train multi-task models
echo ""
echo "==> [1/3] Training Multi-Task ResNet50"
python -m src.train_multitask --config configs/multitask_resnet50.yaml

echo ""
echo "==> [2/3] Training Multi-Task EfficientNet-B0"
python -m src.train_multitask --config configs/multitask_efficientnet_b0.yaml

echo ""
echo "==> [3/3] Training Multi-Task ResNet18"
python -m src.train_multitask --config configs/multitask_resnet18.yaml

echo ""
echo "========================================"
echo "Multi-task training completed!"
echo "========================================"
echo ""
echo "Results saved to: outputs/"
echo ""
echo "Compare with baseline models to see improvement!"
