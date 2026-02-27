#!/bin/bash
#SBATCH --job-name=ct_benchmarks
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --output=logs/benchmarks_%j.out

# ========================================
# CT Fracture Classification Benchmarks
# Train multiple models on CLUSTER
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
echo "Starting CT Benchmarks Training"
echo "========================================"
echo "Project: $PROJECT_ROOT"
echo "Python: $(which python)"
echo "CUDA: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Dataset: dataset_windowing_img_overall"
echo "========================================"

# ========================================
# BASELINE MODELS (9 models)
# ========================================
echo ""
echo "==> [1/9] Training baseline ResNet18"
python -m src.train --config configs/baseline_overall.yaml

echo ""
echo "==> [2/9] Training ResNet34"
python -m src.train --config configs/benchmark_resnet34.yaml

echo ""
echo "==> [3/9] Training ResNet50"
python -m src.train --config configs/benchmark_resnet50.yaml

echo ""
echo "==> [4/9] Training SimpleCNN"
python -m src.train --config configs/benchmark_simple_cnn.yaml

echo ""
echo "==> [5/9] Training EfficientNet-B0"
python -m src.train --config configs/benchmark_efficientnet_b0.yaml

echo ""
echo "==> [6/9] Training DenseNet121"
python -m src.train --config configs/benchmark_densenet121.yaml

echo ""
echo "==> [7/9] Training ConvNeXt-Tiny"
python -m src.train --config configs/benchmark_convnext_tiny.yaml

echo ""
echo "==> [8/9] Training Swin-Transformer-Tiny"
python -m src.train --config configs/benchmark_swin_t.yaml

echo ""
echo "==> [9/9] Training ViT-B16"
python -m src.train --config configs/benchmark_vit_b_16.yaml

# ========================================
# RESULTS SUMMARY
# ========================================
echo ""
echo "========================================"
echo "All benchmarks completed!"
echo "========================================"
echo ""
echo "Generating summary..."
python scripts/summarize_runs.py --outputs outputs --out outputs/summary_all.csv

echo ""
echo "Results saved to: outputs/summary_all.csv"
echo "Individual model outputs in: outputs/"
echo ""
echo "Done!"
