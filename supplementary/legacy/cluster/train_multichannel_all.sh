#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --job-name=mc_all
#SBATCH --output=logs/multichannel_all_%j.out
#SBATCH --error=logs/multichannel_all_%j.err

# ========================================
# Multi-Channel Training - All Models
# ========================================
# This script trains 4 multi-channel architectures:
# 1. Swin-T 2.5D (4 channels) - Best performance expected
# 2. ResNet50 2.5D (4 channels) - Robust CNN
# 3. EfficientNet-B0 2.5D (4 channels) - Lightweight
# 4. ResNet50 Simple (2 channels) - Fast baseline
#
# Expected runtime: ~48-60 hours total
# ========================================

# Setup environment
cd $PROJECT_ROOT
source $VENV_PATH/bin/activate
export TORCH_HOME=$TORCH_HOME

# Create logs directory if not exists
mkdir -p logs

echo "========================================"
echo "Multi-Channel Training - All Models"
echo "========================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "Started: $(date)"
echo "========================================"
echo ""

# Array of configs to train
CONFIGS=(
    "configs/multichannel_swin_t_2p5d.yaml"
    "configs/multichannel_resnet50_2p5d.yaml"
    "configs/multichannel_efficientnet_b0_2p5d.yaml"
    "configs/multichannel_resnet50_simple.yaml"
)

# Counter for tracking progress
TOTAL=${#CONFIGS[@]}
CURRENT=0

# Train each model sequentially
for CONFIG in "${CONFIGS[@]}"; do
    CURRENT=$((CURRENT + 1))

    echo ""
    echo "========================================"
    echo "Model [$CURRENT/$TOTAL]: $CONFIG"
    echo "========================================"
    echo "Started: $(date)"
    echo ""

    # Extract model name from config path
    MODEL_NAME=$(basename "$CONFIG" .yaml)
    echo "Training: $MODEL_NAME"
    echo ""

    # Run training
    python src/train.py --config "$CONFIG"

    # Check exit status
    if [ $? -eq 0 ]; then
        echo ""
        echo "✅ SUCCESS: $MODEL_NAME completed"
        echo "Finished: $(date)"

        # Find output directory and display metrics
        OUTPUT_DIR=$(ls -td outputs/${MODEL_NAME}_* 2>/dev/null | head -1)
        if [ -n "$OUTPUT_DIR" ]; then
            echo ""
            echo "Output directory: $OUTPUT_DIR"

            # Display test metrics if available
            if [ -f "$OUTPUT_DIR/test_metrics.json" ]; then
                echo ""
                echo "Test Metrics:"
                cat "$OUTPUT_DIR/test_metrics.json" | grep -E "f2|accuracy|roc_auc" || cat "$OUTPUT_DIR/test_metrics.json"
            fi
        fi
    else
        echo ""
        echo "❌ ERROR: $MODEL_NAME failed"
        echo "Check logs for details"
    fi

    echo "========================================"
    echo ""
done

echo ""
echo "========================================"
echo "All Training Complete!"
echo "========================================"
echo "Finished: $(date)"
echo ""
echo "Summary:"
echo "  - Trained $TOTAL models"
echo "  - Output directory: outputs/"
echo "  - Logs directory: logs/"
echo ""
echo "Next steps:"
echo "  1. Check test_metrics.json in each output directory"
echo "  2. Verify F2 score ≥ 0.746 (target performance)"
echo "  3. Generate GradCAM visualizations with infer_multichannel.sh"
echo ""
echo "Expected output directories:"
for CONFIG in "${CONFIGS[@]}"; do
    MODEL_NAME=$(basename "$CONFIG" .yaml)
    echo "  - outputs/${MODEL_NAME}_<timestamp>/"
done
echo ""
echo "========================================"
