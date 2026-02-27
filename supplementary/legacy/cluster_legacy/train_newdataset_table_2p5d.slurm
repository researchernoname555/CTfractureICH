#!/bin/bash
#SBATCH --job-name=ct_newds_2p5d_tbl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=96:00:00
#SBATCH --output=logs/newds_2p5d_table_%j.out

# Run the 2.5D table experiments for the "new dataset" configs and emit
# `newdataset_table.{csv,md,tex}` into OUTPUT_DIR.
#
# Usage:
#   sbatch scripts/supplementary/legacy/cluster_legacy/train_newdataset_table_2p5d.slurm
#
# Optional env overrides:
#   OUTPUT_DIR=outputs_newdataset_table_2p5d_<tag>
#   PROJECT_ROOT=$PROJECT_ROOT
#   VENV_PATH=$VENV_PATH
#   TORCH_HOME=$TORCH_HOME

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-$PROJECT_ROOT}
VENV_PATH=${VENV_PATH:-$VENV_PATH}
TORCH_HOME=${TORCH_HOME:-$TORCH_HOME}
OUTPUT_DIR=${OUTPUT_DIR:-outputs_newdataset_table_2p5d_$(date +%Y%m%d_%H%M%S)}

cd "${PROJECT_ROOT}"
source ~/.bashrc
source "${VENV_PATH}/bin/activate"

export TORCH_HOME
export OUTPUT_DIR
export PYTHONUNBUFFERED=1
export PYTHONPATH="$(pwd)"

mkdir -p logs

echo "========================================"
echo "CLUSTER New-Dataset 2.5D Table Run"
echo "========================================"
echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "Python=$(which python3)"
echo "GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "========================================"

bash scripts/supplementary/legacy/cluster_legacy/run_newdataset_table.sh
