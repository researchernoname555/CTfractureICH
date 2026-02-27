#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --job-name=mc_swin_t
#SBATCH --output=logs/multichannel_swin_t_%j.out
#SBATCH --error=logs/multichannel_swin_t_%j.err

# ========================================
# Multi-Channel Swin-T Training
# ========================================
# Best performing architecture with multi-channel input:
# - 4 channels: [CT_prev, CT_center, CT_next, Bleeding]
# - Expected F2 ≥ 0.746
# - High-quality GradCAM visualization
#
# Expected runtime: ~3-4 hours
# ========================================

# Setup environment
cd $PROJECT_ROOT
source $VENV_PATH/bin/activate
export TORCH_HOME=$TORCH_HOME

# Create logs directory if not exists
mkdir -p logs

echo "========================================"
echo "Multi-Channel Swin-T Training"
echo "========================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "Started: $(date)"
echo ""
echo "Configuration:"
echo "  - Architecture: Swin Transformer Tiny"
echo "  - Input: 4 channels (3 CT slices + 1 bleeding mask)"
echo "  - Dataset: dataset_windowing_img_overall + dataset_img_ich_pcc"
echo "  - Batch size: 4"
echo "  - Epochs: 30"
echo "  - Learning rate: 5e-5"
echo "========================================"
echo ""

# Train multi-channel model
python src/train.py --config configs/multichannel_swin_t_2p5d.yaml

# Check exit status
if [ $? -eq 0 ]; then
    echo ""
    echo "========================================"
    echo "✅ Training Complete!"
    echo "========================================"
    echo "Finished: $(date)"
    echo ""

    # Find output directory
    OUTPUT_DIR=$(ls -td outputs/multichannel_swin_t_2p5d_* 2>/dev/null | head -1)

    if [ -n "$OUTPUT_DIR" ]; then
        echo "Output directory: $OUTPUT_DIR"
        echo ""

        # Display test metrics
        if [ -f "$OUTPUT_DIR/test_metrics.json" ]; then
            echo "Test Metrics:"
            cat "$OUTPUT_DIR/test_metrics.json"
            echo ""
        fi

        # Display training history summary
        if [ -f "$OUTPUT_DIR/history.csv" ]; then
            echo "Training History (last 5 epochs):"
            tail -5 "$OUTPUT_DIR/history.csv"
            echo ""
        fi

        echo "Next steps:"
        echo "  1. Check if F2 score ≥ 0.746 (target performance)"
        echo "  2. Generate GradCAM visualizations:"
        echo ""
        echo "     sbatch --export=MODEL_DIR=$OUTPUT_DIR infer_multichannel.sh"
        echo ""
        echo "  3. Sync results to local:"
        echo ""
        echo "     rsync -av <user>@<cluster_host>:$OUTPUT_DIR/ local_outputs/"
        echo ""
    fi
else
    echo ""
    echo "========================================"
    echo "❌ Training Failed!"
    echo "========================================"
    echo "Check the log file for errors:"
    echo "  logs/multichannel_swin_t_${SLURM_JOB_ID}.err"
    echo ""
fi

echo "========================================"
