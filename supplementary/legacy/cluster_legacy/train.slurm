#!/bin/bash
#SBATCH --job-name=ct_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/train_%j.out

set -euo pipefail

PROJECT_ROOT=$PROJECT_ROOT
cd $PROJECT_ROOT

source ~/.bashrc
source $VENV_PATH/bin/activate

mkdir -p logs

python -m src.train --config configs/baseline_overall.yaml
