#!/bin/bash
set -euo pipefail

# Usage:
# sbatch --export=MODEL_DIR=outputs/two_stream_resnet50_ppc_YYYYMMDD_HHMMSS scripts/infer_two_stream.sh

#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=two_infer
#SBATCH --output=logs/two_stream_infer_%j.out
#SBATCH --error=logs/two_stream_infer_%j.err

export TORCH_HOME="${TORCH_HOME:-$TORCH_HOME}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$(pwd)"

cd $PROJECT_ROOT
source $VENV_PATH/bin/activate

if [ -z "${MODEL_DIR:-}" ]; then
  echo "ERROR: set MODEL_DIR"
  exit 1
fi

CONFIG_PATH="${CONFIG_PATH:-$MODEL_DIR/config.yaml}"

python3 -m src.infer_two_stream \
  --weights "$MODEL_DIR/best.pt" \
  --config "$CONFIG_PATH" \
  --split test \
  --save_gradcam --save_overlay
