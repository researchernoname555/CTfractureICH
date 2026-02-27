# Multi-Channel CT Input for Improved GradCAM Visualization

## Problem Statement

The model trained on PPC segmented images (`dataset_img_ppc_seg`) achieved excellent performance (F2 = 0.7463) by leveraging bleeding information, but GradCAM visualizations were poor quality due to sparse image data.

## Solution: Multi-Channel Input Architecture

Combine **original CT images** (rich texture) with **bleeding masks** (predictive features) as separate input channels:

```
Input: [CT_slice_1, CT_slice_2, CT_slice_3, Bleeding_mask]
       ↓
Model: CNN/Transformer with 4 input channels
       ↓
GradCAM: Generated from rich multi-channel features
         Overlaid on original CT for visualization
```

### Key Benefits

1. **Preserves Model Performance**: Bleeding information still available as dedicated channel
2. **High-Quality GradCAM**: Rich CT texture enables meaningful feature attribution
3. **Interpretable**: Clear separation between CT and bleeding features
4. **Low Risk**: Simple architecture modification, easy to debug

## Implementation Overview

### Files Created/Modified

#### New Files:
- [`src/data/multichannel_dataset.py`](../../../src/data/multichannel_dataset.py) - MultiChannelCTDataset class
- [`configs/supplementary/ablation/multichannel_swin_t_2p5d.yaml`](../../../configs/supplementary/ablation/multichannel_swin_t_2p5d.yaml) - Swin Transformer config
- [`configs/supplementary/ablation/multichannel_resnet50_2p5d.yaml`](../../../configs/supplementary/ablation/multichannel_resnet50_2p5d.yaml) - ResNet50 config
- [`configs/supplementary/ablation/multichannel_efficientnet_b0_2p5d.yaml`](../../../configs/supplementary/ablation/multichannel_efficientnet_b0_2p5d.yaml) - EfficientNet config
- [`configs/supplementary/ablation/multichannel_resnet50_simple.yaml`](../../../configs/supplementary/ablation/multichannel_resnet50_simple.yaml) - Simple 2-channel config
- [`test_multichannel.sh`](test_multichannel.sh) - Testing script

#### Modified Files:
- [`src/train.py`](../../../src/train.py) - Added multi-channel dataset support
- [`src/infer.py`](../../../src/infer.py) - Added multi-channel inference and GradCAM
- [`src/models/torchvision_models.py`](../../../src/models/torchvision_models.py) - Enhanced weight initialization

### Architecture Details

#### 2.5D Mode (4 channels):
- **Channels 0-2**: Adjacent CT slices (prev, center, next)
- **Channel 3**: Bleeding mask extracted from ich_pcc dataset

#### Simple Mode (2 channels):
- **Channel 0**: Single CT slice
- **Channel 1**: Bleeding mask

### Bleeding Mask Extraction

From `dataset_img_ich_pcc` RGB images:
```python
r, g, b = image[:, :, 0], image[:, :, 1], image[:, :, 2]
bleeding_mask = (r > 50) & (g < 30) & (b < 30)  # Extract red channel
```

## Usage

### 1. Training

```bash
# Train Swin Transformer with 4-channel input
python src/train.py --config configs/multichannel_swin_t_2p5d.yaml

# Alternative architectures:
python src/train.py --config configs/multichannel_resnet50_2p5d.yaml
python src/train.py --config configs/multichannel_efficientnet_b0_2p5d.yaml
python src/train.py --config configs/multichannel_resnet50_simple.yaml
```

### 2. Inference & GradCAM

```bash
# Generate GradCAM for test set
python src/infer.py \
  --weights outputs/multichannel_swin_t_2p5d_<timestamp>/best.pt \
  --config outputs/multichannel_swin_t_2p5d_<timestamp>/config.yaml \
  --split test \
  --save_gradcam \
  --save_overlay

# Single image test
python src/infer.py \
  --weights outputs/multichannel_swin_t_2p5d_<timestamp>/best.pt \
  --config outputs/multichannel_swin_t_2p5d_<timestamp>/config.yaml \
  --image dataset_windowing_img_overall/test/95/095_020.jpg \
  --patient 95 \
  --slice 20 \
  --save_gradcam \
  --save_overlay
```

### 3. Quick Test Script

```bash
# Run comprehensive test (edit script to uncomment commands)
./test_multichannel.sh
```

## Configuration

### Multi-Channel Config Structure

```yaml
data:
  use_multichannel: true                        # Enable multi-channel mode
  ct_dataset_dir: dataset_windowing_img_overall  # Original CT images
  bleeding_dataset_dir: dataset_img_ich_pcc      # Bleeding masks
  two_point_five_d: true                        # 4 channels (3 CT + 1 bleeding)

model:
  arch: swin_t                                  # Model architecture
  in_channels: 4                                # Number of input channels
  pretrained: true                              # Transfer learning
```

## Expected Results

### Performance Targets

| Metric | Target | Previous (PPC Seg) |
|--------|--------|-------------------|
| F2 Score | ≥ 0.746 | 0.7463 |
| ROC AUC | ≥ 0.83 | 0.829 |
| Recall | ≥ 0.88 | 0.930 |

### GradCAM Quality Criteria

✅ **Good GradCAM:**
- Focused on specific anatomical regions
- Smooth gradients (not noisy or scattered)
- Original CT texture visible in overlay
- Attention correlates with bleeding/fracture locations

❌ **Poor GradCAM (previous PPC seg):**
- Scattered attention across image
- Noisy heatmaps
- Poor visualization quality
- Uninformative for clinical interpretation

## Comparison with Other Approaches

| Approach | F2 Expected | GradCAM Quality | Implementation | Retraining |
|----------|-------------|-----------------|----------------|------------|
| **Approach 1: Quick Fix** | 0.746 | Medium | 2 hours | No |
| **Approach 2: Multi-Channel** ⭐ | ≥ 0.746 | High | 1-2 days | Yes |
| Approach 3: Multi-Task | ≥ 0.74 | High | 2+ days | Yes |

**Recommended:** Approach 2 (Multi-Channel) - Best balance of quality and complexity

## Technical Details

### Weight Initialization

For 4-channel input with pretrained weights:

```python
# First 3 channels: Copy RGB pretrained weights directly
new_conv.weight[:, 0:3, :, :] = pretrained_weights[:, 0:3, :, :]

# 4th channel (bleeding): Initialize with RGB average
bleeding_init = pretrained_weights.mean(dim=1, keepdim=True) * 0.5
new_conv.weight[:, 3:4, :, :] = bleeding_init
```

### Dataset Output Format

```python
# MultiChannelCTDataset returns 3-item tuple:
(combined_tensor, label, original_ct_image)

# combined_tensor: [4, H, W] - Multi-channel input for model
# label: Binary fracture label
# original_ct_image: PIL Image for GradCAM overlay
```

### GradCAM Generation

1. Forward pass on multi-channel input
2. Extract gradients from target layer
3. Generate heatmap from full multi-channel features
4. Overlay heatmap on **original CT image only** (not combined tensor)

## Troubleshooting

### Issue: Multi-channel performance lower than expected

**Solutions:**
- Try different weight initialization (scratch vs pretrained)
- Adjust bleeding channel normalization
- Increase learning rate for new channel
- Use focal loss or weighted sampler

### Issue: Spatial misalignment between CT and bleeding mask

**Solutions:**
- Verify consistent preprocessing (crop, resize)
- Check image loading (same patient/slice)
- Validate alignment visually before training

### Issue: Bleeding channel dominates or adds noise

**Solutions:**
- Scale bleeding channel weights (multiply by 0.1-0.5)
- Try binary threshold vs continuous values
- Experiment with channel attention mechanisms

## References

### Related Files
- Original implementation plan: `~/.claude/plans/prancy-dreaming-octopus.md`
- Quick fix test script: [`test_gradcam_fix.sh`](test_gradcam_fix.sh)
- Standard dataset: [`src/data/dataset.py`](../../../src/data/dataset.py)
- Multi-task dataset: [`src/data/multitask_dataset.py`](../../../src/data/multitask_dataset.py)

### Datasets
- `dataset_windowing_img_overall`: Original CT images with optimal windowing
- `dataset_img_ich_pcc`: CT images with bleeding segmentation overlay
- `dataset_img_ppc_seg`: PPC segmented images (previous approach)

## Next Steps

1. **Train multi-channel model** using provided configs
2. **Evaluate performance** against baseline (F2 ≥ 0.746)
3. **Inspect GradCAM quality** visually and compare with previous results
4. **Fine-tune hyperparameters** if needed (LR, batch size, augmentation)
5. **Deploy best model** for production use

## Contact & Support

For questions or issues with the multi-channel implementation:
- Review implementation plan: `~/.claude/plans/prancy-dreaming-octopus.md`
- Check test scripts: `test_multichannel.sh` and `test_gradcam_fix.sh`
- Examine example configs in `configs/multichannel_*.yaml`

---

**Implementation Status:** ✅ Complete and ready for testing

**Last Updated:** 2026-02-02
