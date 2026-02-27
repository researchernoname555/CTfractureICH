#!/bin/bash
#SBATCH --job-name=ct_table1_1d
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --output=logs/table1_1d_%j.out

# Usage:
#   sbatch scripts/supplementary/legacy/cluster_legacy/train_table1_1d_model3.slurm
# Optional env overrides:
#   MODEL3_LABEL=model-3
#   OUTPUT_DIR=outputs_newdataset_table1_1d_<tag>
#   SKIP_TRAIN=1

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-$PROJECT_ROOT}
VENV_PATH=${VENV_PATH:-$VENV_PATH}
TORCH_HOME=${TORCH_HOME:-$TORCH_HOME}
OUTPUT_DIR=${OUTPUT_DIR:-outputs_newdataset_table1_1d_$(date +%Y%m%d_%H%M%S)}
DATASET_BASE=${DATASET_BASE:-${PROJECT_ROOT}/dataset}

cd "${PROJECT_ROOT}"
source ~/.bashrc
source "${VENV_PATH}/bin/activate"

export TORCH_HOME
export OUTPUT_DIR
export DATASET_BASE
export PYTHONUNBUFFERED=1

mkdir -p logs

echo "========================================"
echo "CLUSTER Table-1 1D Run"
echo "========================================"
echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "DATASET_BASE=${DATASET_BASE}"
echo "Python=$(which python3)"
echo "GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "========================================"

bash scripts/run_newdataset_table1_1d.sh
