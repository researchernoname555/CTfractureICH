#!/bin/bash
# Test script for GradCAM quick fix (Approach 1)

echo "========================================="
echo "Testing GradCAM Quick Fix (Approach 1)"
echo "========================================="
echo ""
echo "This uses the PPC-trained model but overlays GradCAM on original CT images"
echo "for better visualization quality."
echo ""

# Example 1: Generate GradCAM for test set with visualization on original CT
echo "Example 1: Test set with original CT visualization"
echo "---------------------------------------------------"
python src/infer.py \
  --weights outputs_run_20260130_job4458077/benchmark_swin_t_2p5d_dataset_img_ppc_seg_20260129_002954/best.pt \
  --config outputs_run_20260130_job4458077/benchmark_swin_t_2p5d_dataset_img_ppc_seg_20260129_002954/config.yaml \
  --split test \
  --vis_dataset dataset_windowing_img_overall \
  --save_gradcam \
  --save_overlay

echo ""
echo "✅ GradCAM overlays saved to outputs/gradcam_overlays/test/"
echo ""
echo "Compare the results:"
echo "  - Old (PPC seg overlay): outputs_ppc_seg_20260129/gradcam_overlays/test/"
echo "  - New (Original CT overlay): outputs/gradcam_overlays/test/"
echo ""

# Example 2: Single image test
echo "Example 2: Single patient/slice test"
echo "-------------------------------------"
echo "Testing patient 95, slice 20..."
python src/infer.py \
  --weights outputs_run_20260130_job4458077/benchmark_swin_t_2p5d_dataset_img_ppc_seg_20260129_002954/best.pt \
  --config outputs_run_20260130_job4458077/benchmark_swin_t_2p5d_dataset_img_ppc_seg_20260129_002954/config.yaml \
  --image dataset_img_ppc_seg/test/95/095_020.jpg \
  --patient 95 \
  --slice 20 \
  --vis_dataset dataset_windowing_img_overall \
  --save_gradcam \
  --save_overlay

echo ""
echo "✅ Single image GradCAM saved to outputs/gradcam_overlays/single/95/20.jpg"
echo ""
echo "========================================="
echo "Quick Fix Implementation Complete!"
echo "========================================="
