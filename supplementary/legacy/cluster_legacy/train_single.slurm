#!/bin/bash
#SBATCH --job-name=ct_single
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/single_%j.out

# ========================================
# Single Model Training for CLUSTER
# Usage: sbatch scripts/supplementary/legacy/cluster_legacy/train_single.slurm <config_file>
# Example: sbatch scripts/supplementary/legacy/cluster_legacy/train_single.slurm configs/baseline_overall.yaml
# ========================================

set -euo pipefail

# Configuration
PROJECT_ROOT=$PROJECT_ROOT
VENV_PATH=$VENV_PATH
TORCH_HOME=$TORCH_HOME

# Get config from argument or use default
CONFIG_FILE=${1:-configs/baseline_overall.yaml}

# Setup
cd $PROJECT_ROOT
source ~/.bashrc
source $VENV_PATH/bin/activate

export TORCH_HOME=$TORCH_HOME
export PYTHONUNBUFFERED=1

mkdir -p logs

echo "========================================"
echo "Single Model Training"
echo "========================================"
echo "Config: $CONFIG_FILE"
echo "Python: $(which python)"
echo "CUDA: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "========================================"

# Train
python -m src.train --config $CONFIG_FILE

echo ""
echo "Training completed!"
echo "Check outputs/ directory for results"
