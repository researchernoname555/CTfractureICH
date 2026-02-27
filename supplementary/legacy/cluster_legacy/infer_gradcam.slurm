#!/bin/bash
#SBATCH --job-name=ct_infer_gradcam
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/infer_%j.out

set -euo pipefail

PROJECT_ROOT=$PROJECT_ROOT
cd $PROJECT_ROOT

source ~/.bashrc
source $VENV_PATH/bin/activate

mkdir -p logs

if [ $# -ge 1 ]; then
  WEIGHTS_PATH=$1
else
  WEIGHTS_PATH=$(ls -td outputs/*/best.pt 2>/dev/null | head -n 1)
fi

if [ -z "${WEIGHTS_PATH}" ]; then
  echo "No weights found. Provide path to best.pt as argument."
  exit 1
fi

python -m src.infer --weights $WEIGHTS_PATH --split test --save_gradcam --save_overlay
python -m src.overlay --heatmaps outputs/gradcam_arrays/test --src_root ../dataset_img_ich_pcc/test --out_root outputs/overlays/ich_pcc/test
python -m src.overlay --heatmaps outputs/gradcam_arrays/test --src_root ../dataset_img_ppc_seg/test --out_root outputs/overlays/ppc_seg/test
