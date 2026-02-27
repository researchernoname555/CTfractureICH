#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=mc_infer
#SBATCH --output=logs/multichannel_infer_%j.out
#SBATCH --error=logs/multichannel_infer_%j.err

# ========================================
# Multi-Channel Model Inference & GradCAM
# ========================================
# Generate GradCAM visualizations for multi-channel model
#
# Usage:
#   1. Update MODEL_DIR below with trained model path
#   2. sbatch infer_multichannel.sh
#
# Or pass MODEL_DIR as environment variable:
#   sbatch --export=MODEL_DIR=outputs/multichannel_swin_t_2p5d_20260202_000000 infer_multichannel.sh
# ========================================

# Setup environment
cd $PROJECT_ROOT
source $VENV_PATH/bin/activate
export TORCH_HOME=$TORCH_HOME
export PYTHONPATH="$(pwd)"

echo "========================================"
echo "Multi-Channel Model Inference"
echo "========================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Started: $(date)"
echo ""

# *** UPDATE THIS PATH after training completes ***
# Or pass via: sbatch --export=MODEL_DIR=path/to/model infer_multichannel.sh
if [ -z "$MODEL_DIR" ]; then
    # Try to auto-detect latest multi-channel model
    MODEL_DIR=$(ls -td outputs/multichannel_*_2* 2>/dev/null | head -1)

    if [ -z "$MODEL_DIR" ]; then
        echo "ERROR: No multi-channel model found!"
        echo ""
        echo "Please specify MODEL_DIR:"
        echo "  1. Edit this script and set MODEL_DIR variable, or"
        echo "  2. Pass via: sbatch --export=MODEL_DIR=path/to/model infer_multichannel.sh"
        echo ""
        echo "Available outputs:"
        ls -dt outputs/multichannel_* 2>/dev/null || echo "  (none found)"
        exit 1
    fi

    echo "Auto-detected model: $MODEL_DIR"
fi

# Verify model exists
if [ ! -f "$MODEL_DIR/best.pt" ]; then
    echo "ERROR: Model not found at $MODEL_DIR/best.pt"
    exit 1
fi

if [ ! -f "$MODEL_DIR/config.yaml" ]; then
    echo "ERROR: Config not found at $MODEL_DIR/config.yaml"
    exit 1
fi

echo "Model directory: $MODEL_DIR"
echo "Weights: $MODEL_DIR/best.pt"
echo "Config: $MODEL_DIR/config.yaml"
echo ""

# ========================================
# Generate GradCAM for Test Set
# ========================================
echo "========================================"
echo "Generating GradCAM for Test Set"
echo "========================================"
echo "Started: $(date)"
echo ""

python3 -m src.infer \
  --weights "$MODEL_DIR/best.pt" \
  --config "$MODEL_DIR/config.yaml" \
  --split test \
  --save_gradcam \
  --save_overlay

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ Test set GradCAM generation complete!"
    echo ""
else
    echo ""
    echo "❌ Test set GradCAM generation failed!"
    exit 1
fi

# ========================================
# Generate GradCAM for Validation Set
# ========================================
echo ""
echo "========================================"
echo "Generating GradCAM for Validation Set"
echo "========================================"
echo "Started: $(date)"
echo ""

python3 -m src.infer \
  --weights "$MODEL_DIR/best.pt" \
  --config "$MODEL_DIR/config.yaml" \
  --split val \
  --save_gradcam \
  --save_overlay

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ Validation set GradCAM generation complete!"
    echo ""
else
    echo ""
    echo "⚠️  Validation set GradCAM generation failed (non-critical)"
fi

# ========================================
# Generate Sample Single Images
# ========================================
echo ""
echo "========================================"
echo "Generating Sample Single Image GradCAMs"
echo "========================================"
echo ""

# Sample patients and slices for visual inspection
SAMPLES=(
    "95:20"
    "100:15"
    "120:25"
)

for SAMPLE in "${SAMPLES[@]}"; do
    PATIENT=$(echo $SAMPLE | cut -d: -f1)
    SLICE=$(echo $SAMPLE | cut -d: -f2)

    echo "Processing patient $PATIENT, slice $SLICE..."

    python3 -m src.infer \
      --weights "$MODEL_DIR/best.pt" \
      --config "$MODEL_DIR/config.yaml" \
      --image "dataset_windowing_img_overall/test/$PATIENT/$(printf '%03d_%03d.jpg' $PATIENT $SLICE)" \
      --patient $PATIENT \
      --slice $SLICE \
      --save_gradcam \
      --save_overlay 2>&1 | grep -E "(patient|prob|pred|Error)"

    echo ""
done

# ========================================
# Summary
# ========================================
echo ""
echo "========================================"
echo "Inference Complete!"
echo "========================================"
echo "Finished: $(date)"
echo ""
echo "GradCAM outputs saved to:"
echo "  - Test set: outputs/gradcam_overlays/test/"
echo "  - Val set: outputs/gradcam_overlays/val/"
echo "  - Samples: outputs/gradcam_overlays/single/"
echo ""
echo "Predictions saved to:"
echo "  - outputs/predictions_test.csv"
echo "  - outputs/predictions_val.csv"
echo ""

# Count generated files
TEST_COUNT=$(find outputs/gradcam_overlays/test -name "*.jpg" 2>/dev/null | wc -l)
VAL_COUNT=$(find outputs/gradcam_overlays/val -name "*.jpg" 2>/dev/null | wc -l)
SINGLE_COUNT=$(find outputs/gradcam_overlays/single -name "*.jpg" 2>/dev/null | wc -l)

echo "Generated GradCAM overlays:"
echo "  - Test: $TEST_COUNT images"
echo "  - Val: $VAL_COUNT images"
echo "  - Single: $SINGLE_COUNT images"
echo ""

echo "Next steps:"
echo "  1. Inspect GradCAM quality:"
echo "     ls outputs/gradcam_overlays/test/95/"
echo ""
echo "  2. Compare with previous PPC seg results:"
echo "     Previous: outputs_run_20260130_job4458077/.../gradcam_overlays/test/"
echo "     New:      outputs/gradcam_overlays/test/"
echo ""
echo "  3. Sync results to local machine:"
echo "     rsync -av <user>@<cluster_host>:$(pwd)/outputs/gradcam_overlays/ local_outputs/"
echo ""
echo "========================================"
