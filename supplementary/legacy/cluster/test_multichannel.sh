#!/bin/bash
# Test script for Multi-Channel Implementation (Approach 2)
#
# This script trains and evaluates multi-channel models that combine:
# - Original CT images (rich texture for GradCAM)
# - Bleeding masks (feature that improves fracture detection)
#
# Expected outcome:
# - Model performance: F2 ≥ 0.746 (maintain or improve over PPC seg)
# - GradCAM quality: High-quality visualization on original CT images

echo "========================================="
echo "Multi-Channel Model Training & Testing"
echo "========================================="
echo ""

# Configuration
CONFIG_FILE="configs/multichannel_swin_t_2p5d.yaml"
# Alternative configs:
# - multichannel_resnet50_2p5d.yaml (robust CNN)
# - multichannel_efficientnet_b0_2p5d.yaml (lightweight)
# - multichannel_resnet50_simple.yaml (2-channel only, faster)

echo "Using config: $CONFIG_FILE"
echo ""

# Step 1: Train the multi-channel model
echo "========================================="
echo "Step 1: Training Multi-Channel Model"
echo "========================================="
echo ""
echo "This will train a model with 4 input channels:"
echo "  - Channel 0-2: CT_prev, CT_center, CT_next (2.5D)"
echo "  - Channel 3: Bleeding mask"
echo ""
echo "Training will take 2-4 hours on GPU..."
echo ""

# Uncomment to run training:
# python src/train.py --config $CONFIG_FILE

echo "⚠️  Training command (commented out):"
echo "    python src/train.py --config $CONFIG_FILE"
echo ""
echo "To start training, uncomment the line above in this script."
echo ""

# Step 2: Find the trained model
echo "========================================="
echo "Step 2: Locate Trained Model"
echo "========================================="
echo ""
echo "After training completes, the model will be saved to:"
echo "  outputs/multichannel_swin_t_2p5d_<timestamp>/"
echo ""
echo "Files to look for:"
echo "  - best.pt              (best model weights)"
echo "  - config.yaml          (training configuration)"
echo "  - history.csv          (training history)"
echo "  - test_metrics.json    (test set performance)"
echo ""

# Example model path (update this after training)
MODEL_DIR="outputs/multichannel_swin_t_2p5d_20260202_000000"
WEIGHTS="$MODEL_DIR/best.pt"
CONFIG="$MODEL_DIR/config.yaml"

echo "Example (update after training):"
echo "  MODEL_DIR=\"$MODEL_DIR\""
echo "  WEIGHTS=\"$WEIGHTS\""
echo ""

# Step 3: Generate GradCAM visualizations
echo "========================================="
echo "Step 3: Generate GradCAM Visualizations"
echo "========================================="
echo ""
echo "GradCAM will be generated from multi-channel input"
echo "but overlaid on original CT images for high quality."
echo ""

# Uncomment to run inference after training:
# python src/infer.py \
#   --weights "$WEIGHTS" \
#   --config "$CONFIG" \
#   --split test \
#   --save_gradcam \
#   --save_overlay

echo "⚠️  Inference command (commented out):"
echo "python src/infer.py \\"
echo "  --weights \"$WEIGHTS\" \\"
echo "  --config \"$CONFIG\" \\"
echo "  --split test \\"
echo "  --save_gradcam \\"
echo "  --save_overlay"
echo ""
echo "To run inference, uncomment the command above in this script."
echo ""

# Step 4: Compare results
echo "========================================="
echo "Step 4: Evaluate Results"
echo "========================================="
echo ""
echo "After inference completes, check:"
echo ""
echo "1. Model Performance (test_metrics.json):"
echo "   - F2 score should be ≥ 0.746 (previous best)"
echo "   - ROC AUC should be ≥ 0.83"
echo "   - Recall should be ≥ 0.88"
echo ""
echo "2. GradCAM Quality (outputs/gradcam_overlays/test/):"
echo "   - Heatmaps should be focused on specific regions"
echo "   - Original CT texture should be visible"
echo "   - Smooth gradients (not noisy)"
echo ""
echo "3. Visual Comparison:"
echo "   Previous (PPC seg):  outputs_run_20260130_job4458077/.../gradcam_overlays/test/"
echo "   New (Multi-channel): outputs/multichannel_swin_t_2p5d_.../gradcam_overlays/test/"
echo ""

# Step 5: Single image test
echo "========================================="
echo "Step 5: Test Single Image"
echo "========================================="
echo ""
echo "Test on a specific patient/slice to verify quality:"
echo ""

# Example: Patient 95, slice 20
PATIENT=95
SLICE=20

# Uncomment to run single image test:
# python src/infer.py \
#   --weights "$WEIGHTS" \
#   --config "$CONFIG" \
#   --image "dataset_windowing_img_overall/test/$PATIENT/$(printf '%03d_%03d.jpg' $PATIENT $SLICE)" \
#   --patient $PATIENT \
#   --slice $SLICE \
#   --save_gradcam \
#   --save_overlay

echo "⚠️  Single image test (commented out):"
echo "python src/infer.py \\"
echo "  --weights \"$WEIGHTS\" \\"
echo "  --config \"$CONFIG\" \\"
echo "  --image \"dataset_windowing_img_overall/test/$PATIENT/$(printf '%03d_%03d.jpg' $PATIENT $SLICE)\" \\"
echo "  --patient $PATIENT \\"
echo "  --slice $SLICE \\"
echo "  --save_gradcam \\"
echo "  --save_overlay"
echo ""
echo "Output will be saved to: outputs/gradcam_overlays/single/$PATIENT/$SLICE.jpg"
echo ""

# Summary
echo "========================================="
echo "Implementation Complete!"
echo "========================================="
echo ""
echo "Summary of changes:"
echo "  ✅ Created MultiChannelCTDataset class"
echo "  ✅ Updated model architecture for 2/4 input channels"
echo "  ✅ Modified training script for multi-channel mode"
echo "  ✅ Updated inference script for multi-channel GradCAM"
echo "  ✅ Created 4 multi-channel config files"
echo ""
echo "Next steps:"
echo "  1. Uncomment training command in this script"
echo "  2. Run training: ./test_multichannel.sh"
echo "  3. Wait for training to complete (2-4 hours)"
echo "  4. Update MODEL_DIR with actual output directory"
echo "  5. Uncomment inference commands and re-run"
echo "  6. Compare results with baseline"
echo ""
echo "For questions, see implementation plan:"
echo "  ~/.claude/plans/prancy-dreaming-octopus.md"
echo ""
