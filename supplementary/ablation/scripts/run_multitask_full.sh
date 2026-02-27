#!/bin/bash
set -euo pipefail

# ========================================
# Multi-Task FULL Training (ALL Models)
# Baseline + Extended in one job
# ========================================

export TORCH_HOME="${TORCH_HOME:-$TORCH_HOME}"
export PYTHONUNBUFFERED=1

echo "========================================"
echo "Multi-Task FULL Training"
echo "========================================"
echo "TORCH_HOME: $TORCH_HOME"
echo "PWD: $(pwd)"
echo "Start: $(date)"
echo "========================================"

# Create output directory
mkdir -p outputs logs

# Counter
TOTAL=0
SUCCESS=0
FAILED=0

# Function to train with error handling
train_model() {
    local config=$1
    local name=$(basename $config .yaml)

    TOTAL=$((TOTAL + 1))

    echo ""
    echo "========================================"
    echo "[$TOTAL] Training: $name"
    echo "Config: $config"
    echo "Time: $(date)"
    echo "========================================"

    if python3 -m src.train_multitask --config "$config"; then
        echo "✓ Success: $name"
        SUCCESS=$((SUCCESS + 1))
    else
        echo "✗ Failed: $name"
        FAILED=$((FAILED + 1))
    fi
}

# ========================================
# BASELINE MODELS (5 models)
# ========================================

echo ""
echo "========================================"
echo "PART 1: BASELINE MODELS"
echo "========================================"

train_model "configs/multitask_resnet18.yaml"
train_model "configs/multitask_resnet34.yaml"
train_model "configs/multitask_resnet50.yaml"
train_model "configs/multitask_efficientnet_b0.yaml"
train_model "configs/multitask_densenet121.yaml"

# ========================================
# AUGMENTATION VARIANTS (3 models)
# ========================================

echo ""
echo "========================================"
echo "PART 2: AUGMENTATION VARIANTS"
echo "========================================"

train_model "configs/multitask_resnet18_aug.yaml"
train_model "configs/multitask_resnet50_aug.yaml"
train_model "configs/multitask_efficientnet_b0_aug.yaml"

# ========================================
# FOCAL LOSS VARIANTS (3 models)
# ========================================

echo ""
echo "========================================"
echo "PART 3: FOCAL LOSS VARIANTS"
echo "========================================"

train_model "configs/multitask_resnet18_focal.yaml"
train_model "configs/multitask_resnet50_focal.yaml"
train_model "configs/multitask_efficientnet_b0_focal.yaml"

# ========================================
# SCHEDULER VARIANTS (2 models)
# ========================================

echo ""
echo "========================================"
echo "PART 4: COSINE SCHEDULER VARIANTS"
echo "========================================"

train_model "configs/multitask_resnet18_cosine.yaml"
train_model "configs/multitask_efficientnet_b0_cosine.yaml"

# ========================================
# SPECIAL VARIANTS (2 models)
# ========================================

echo ""
echo "========================================"
echo "PART 5: SPECIAL VARIANTS"
echo "========================================"

train_model "configs/multitask_resnet18_2.5d.yaml"
train_model "configs/multitask_resnet50_crop.yaml"

# ========================================
# SUMMARY
# ========================================

echo ""
echo "========================================"
echo "TRAINING SUMMARY"
echo "========================================"
echo "Total models: $TOTAL"
echo "Successful: $SUCCESS"
echo "Failed: $FAILED"
echo "End: $(date)"
echo "========================================"

# Generate summary CSV
echo ""
echo "Generating summary CSV..."
python3 scripts/summarize_runs.py \
  --outputs outputs \
  --out outputs/summary_multitask_full.csv

if [ -f outputs/summary_multitask_full.csv ]; then
    echo ""
    echo "✓ Summary saved: outputs/summary_multitask_full.csv"
    echo ""
    echo "Top 5 models by F2:"
    head -1 outputs/summary_multitask_full.csv
    tail -n +2 outputs/summary_multitask_full.csv | sort -t',' -k4 -rn | head -5
else
    echo "⚠️  Summary CSV not generated"
fi

echo ""
echo "========================================"
echo "✓ FULL TRAINING COMPLETE!"
echo "========================================"
echo "Success rate: $SUCCESS/$TOTAL"

if [ $FAILED -gt 0 ]; then
    echo "⚠️  Warning: $FAILED model(s) failed"
    exit 1
else
    echo "✓ All models trained successfully!"
    exit 0
fi
