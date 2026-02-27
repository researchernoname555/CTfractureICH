#!/bin/bash
set -euo pipefail

# Grad-CAM for best runs with cleaner post-processing + explicit target layer.
# Uses runs_used.txt from TTA-ensemble outputs.
#
# Example:
#   sbatch --partition=gpu --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=12:00:00 \
#     --output logs/gradcam_best_clean_%j.out \
#     --wrap "cd $PROJECT_ROOT && \
#             source $VENV_PATH/bin/activate && \
#             export TORCH_HOME=$TORCH_HOME && \
#             BASE=outputs_tta_compare_fair_20260206_001321 \
#             OUT=outputs_gradcam_best_clean_$(date +%Y%m%d_%H%M%S) \
#             ./scripts/supplementary/legacy/cluster_legacy/run_gradcam_best_clean.sh"

export PYTHONUNBUFFERED=1
export PYTHONPATH="$(pwd)"
export TORCH_HOME="${TORCH_HOME:-$TORCH_HOME}"

BASE="${BASE:-outputs_tta_compare_fair_20260206_001321}"
OUT="${OUT:-outputs_gradcam_best_clean_$(date +%Y%m%d_%H%M%S)}"

# Grad-CAM tuning (override if needed)
TARGET_LAYER="${TARGET_LAYER:-layer4}"
P_LOW="${P_LOW:-20}"
P_HIGH="${P_HIGH:-99}"
GAMMA="${GAMMA:-1.4}"
MIN_VALUE="${MIN_VALUE:-0.2}"
BLUR="${BLUR:-1.0}"
ALPHA="${ALPHA:-0.35}"
COLORMAP="${COLORMAP:-magma}"

mkdir -p outputs/tmp_configs

for tag in raw ppc ich; do
  RUN=$(head -n 1 "$BASE/ensemble_benchmark_resnet50_2p5d_${tag}_splitv2_tta/runs_used.txt")
  RUN_DIR="outputs/$RUN"
  echo "==> $tag using $RUN_DIR"

  CFG="outputs/tmp_configs/${RUN}_gradcam_clean.yaml"
  python3 - <<PY
import yaml
cfg=yaml.safe_load(open("$RUN_DIR/config.yaml"))
cfg.setdefault("output", {})["dir"] = "$OUT/${tag}_$RUN"
cfg.setdefault("gradcam", {})
cfg["gradcam"].update({
    "target_layer": "$TARGET_LAYER",
    "p_low": float("$P_LOW"),
    "p_high": float("$P_HIGH"),
    "gamma": float("$GAMMA"),
    "min_value": float("$MIN_VALUE"),
    "blur": float("$BLUR"),
    "alpha": float("$ALPHA"),
    "colormap": "$COLORMAP",
})
yaml.safe_dump(cfg, open("$CFG","w"))
print("Wrote", "$CFG")
PY

  python3 -m src.infer --weights "$RUN_DIR/best.pt" --config "$CFG" --split test --save_gradcam --save_overlay
  python3 -m src.infer --weights "$RUN_DIR/best.pt" --config "$CFG" --split val  --save_gradcam --save_overlay
done

echo "==> Done: $OUT"
