"""
Multi-Channel CT Dataset for Fracture Classification

Loads original CT images + bleeding segmentation mask as separate channels.
This allows the model to learn from both rich CT texture AND bleeding information,
while enabling high-quality GradCAM visualization on the original CT.

Architecture:
- Input channels: [CT (1 or 3 for 2.5D), Bleeding Mask (1)] → 2 or 4 total channels
- Model sees both texture and semantic bleeding information
- GradCAM overlaid on original CT channels only
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .image_resolver import resolve_slice_path, try_resolve_slice_path


class MultiChannelCTDataset(Dataset):
    """
    Multi-channel dataset combining original CT + bleeding mask

    Channels:
    - If two_point_five_d=False: [CT, Bleeding] = 2 channels
    - If two_point_five_d=True: [CT_prev, CT_center, CT_next, Bleeding] = 4 channels

    Returns:
    - combined_tensor: Multi-channel input for model [C, H, W]
    - label: Fracture classification label
    - ct_image: Original CT center slice for GradCAM visualization
    """

    def __init__(
        self,
        df: pd.DataFrame,
        ct_root: str | Path,
        bleeding_root: str | Path,
        label_col: str,
        transform: Optional[Callable] = None,
        input_channels: int = 2,
        return_meta: bool = False,
        two_point_five_d: bool = False,
        crop_head: bool = False,
        crop_margin: int = 10,
        background_threshold: float = 0.05,
    ) -> None:
        """
        Args:
            df: DataFrame with PatientNumber, SliceNumber, label columns
            ct_root: Path to original CT dataset (e.g., dataset_windowing_img_overall)
            bleeding_root: Path to bleeding overlay dataset (e.g., dataset_img_ich_pcc)
            label_col: Name of label column (e.g., 'Fracture_Yes_No')
            transform: Torchvision transforms to apply
            input_channels: 2 (CT + bleeding) or 4 (2.5D CT + bleeding)
            return_meta: If True, return sample metadata
            two_point_five_d: If True, stack prev/center/next slices as RGB
            crop_head: If True, crop to non-background region
            crop_margin: Padding around detected head region
            background_threshold: Pixel threshold for background detection
        """
        self.df = df.reset_index(drop=True)
        self.ct_root = Path(ct_root)
        self.bleeding_root = Path(bleeding_root)
        self.label_col = label_col
        self.transform = transform
        self.input_channels = input_channels
        self.return_meta = return_meta
        self.two_point_five_d = two_point_five_d
        self.crop_head = crop_head
        self.crop_margin = crop_margin
        self.background_threshold = background_threshold

        # Validate input channels
        expected_channels = 4 if two_point_five_d else 2
        if input_channels != expected_channels:
            print(f"Warning: input_channels={input_channels} but expected {expected_channels} "
                  f"for two_point_five_d={two_point_five_d}")

    def __len__(self) -> int:
        return len(self.df)

    def _load_pil_grayscale(self, path: Path) -> Image.Image:
        """Load image and convert to grayscale"""
        return Image.open(path).convert("L")

    def _load_pil_rgb(self, path: Path) -> Image.Image:
        """Load image as RGB (for bleeding extraction)"""
        return Image.open(path).convert("RGB")

    def _stack_to_rgb(self, images: Sequence[Image.Image]) -> Image.Image:
        """Stack grayscale images as RGB channels"""
        arrs = [np.array(img, dtype="uint8") for img in images]
        stacked = np.stack(arrs, axis=-1)
        return Image.fromarray(stacked, mode="RGB")

    def _crop_bbox(self, center_img: Image.Image) -> Tuple[int, int, int, int] | None:
        """Detect non-background region for head cropping"""
        arr = np.array(center_img, dtype="float32") / 255.0
        mask = arr > self.background_threshold
        if mask.sum() == 0:
            return None
        ys, xs = np.where(mask)
        y0, y1 = ys.min(), ys.max()
        x0, x1 = xs.min(), xs.max()
        y0 = max(int(y0) - self.crop_margin, 0)
        x0 = max(int(x0) - self.crop_margin, 0)
        y1 = min(int(y1) + self.crop_margin, arr.shape[0] - 1)
        x1 = min(int(x1) + self.crop_margin, arr.shape[1] - 1)
        return (x0, y0, x1 + 1, y1 + 1)

    def _extract_bleeding_mask(self, img_rgb: Image.Image) -> np.ndarray:
        """
        Extract binary bleeding mask from RGB overlay image.
        Bleeding is marked in red channel (R > 50, G < 30, B < 30)

        Args:
            img_rgb: PIL RGB image from ich_pcc dataset

        Returns:
            Binary mask [H, W] with values in [0, 1]
        """
        arr = np.array(img_rgb, dtype="uint8")
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

        # Detect red pixels (bleeding)
        mask = (r > 50) & (g < 30) & (b < 30)
        return mask.astype(np.float32)

    def build_input_tensor(
        self, patient: int, slice_number: int
    ) -> Tuple[torch.Tensor, Image.Image, Image.Image]:
        """
        Build multi-channel input tensor + original CT image for visualization

        Args:
            patient: Patient number
            slice_number: Slice number

        Returns:
            combined_tensor: Multi-channel tensor [C, H, W] (C=2 or 4)
            ct_center: Original CT center slice PIL Image for GradCAM overlay
            combined_pil: Multi-channel PIL Image for transforms (LA or RGBA)
        """
        # Load CT slices
        ct_center_path = resolve_slice_path(self.ct_root, patient, slice_number)
        ct_center = self._load_pil_grayscale(ct_center_path)

        if self.two_point_five_d:
            # Load adjacent slices for 2.5D
            ct_prev_path = try_resolve_slice_path(self.ct_root, patient, slice_number - 1)
            ct_next_path = try_resolve_slice_path(self.ct_root, patient, slice_number + 1)

            ct_prev = self._load_pil_grayscale(ct_prev_path) if ct_prev_path else ct_center
            ct_next = self._load_pil_grayscale(ct_next_path) if ct_next_path else ct_center

            ct_slices = [ct_prev, ct_center, ct_next]
        else:
            ct_slices = [ct_center]

        # Apply head cropping if enabled
        bbox = None
        if self.crop_head:
            bbox = self._crop_bbox(ct_center)
            if bbox:
                ct_slices = [img.crop(bbox) for img in ct_slices]
                ct_center_cropped = ct_center.crop(bbox)
            else:
                ct_center_cropped = ct_center
        else:
            ct_center_cropped = ct_center

        # Load bleeding mask
        bleeding_path = resolve_slice_path(self.bleeding_root, patient, slice_number)
        bleeding_rgb = self._load_pil_rgb(bleeding_path)

        # Apply same crop to bleeding mask
        if bbox:
            bleeding_rgb = bleeding_rgb.crop(bbox)

        # Extract binary bleeding mask
        bleeding_mask = self._extract_bleeding_mask(bleeding_rgb)  # [H, W] float32

        # Convert to PIL for consistent processing
        bleeding_mask_img = Image.fromarray((bleeding_mask * 255).astype(np.uint8), mode="L")

        # Stack CT slices + bleeding mask
        if self.two_point_five_d:
            # Create 4-channel image: [CT_prev, CT_center, CT_next, Bleeding]
            ct_rgb = self._stack_to_rgb(ct_slices)  # RGB from 3 CT slices
            ct_arr = np.array(ct_rgb, dtype="float32")  # [H, W, 3]
            bleeding_arr = np.array(bleeding_mask_img, dtype="float32")[:, :, np.newaxis]  # [H, W, 1]
            combined_arr = np.concatenate([ct_arr, bleeding_arr], axis=-1)  # [H, W, 4]
        else:
            # Create 2-channel image: [CT, Bleeding]
            ct_arr = np.array(ct_slices[0], dtype="float32")[:, :, np.newaxis]  # [H, W, 1]
            bleeding_arr = np.array(bleeding_mask_img, dtype="float32")[:, :, np.newaxis]  # [H, W, 1]
            combined_arr = np.concatenate([ct_arr, bleeding_arr], axis=-1)  # [H, W, 2]

        # Convert to PIL for transform compatibility
        # Hack: Convert to uint8 for PIL, will be normalized by transforms
        combined_arr_uint8 = np.clip(combined_arr, 0, 255).astype(np.uint8)

        # For 2-channel, create LA mode (Luminance + Alpha)
        # For 4-channel, create RGBA mode
        if self.two_point_five_d:
            # Use RGBA for 4 channels
            combined_pil = Image.fromarray(combined_arr_uint8, mode="RGBA")
        else:
            # Use LA for 2 channels
            combined_pil = Image.fromarray(combined_arr_uint8, mode="LA")

        # Convert to tensor [C, H, W]
        combined_tensor = torch.from_numpy(combined_arr).permute(2, 0, 1).float() / 255.0

        return combined_tensor, ct_center_cropped, combined_pil

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        patient = int(row["PatientNumber"])
        slice_number = int(row["SliceNumber"])
        label = float(row[self.label_col])

        # Build multi-channel input
        combined_tensor, ct_image, combined_pil = self.build_input_tensor(patient, slice_number)

        # Apply transforms (resize, normalize, augmentation)
        if self.transform:
            # Apply transforms on PIL (torchvision expects PIL or ndarray)
            if isinstance(self.transform, transforms.Compose) and combined_pil.mode in {"LA", "RGBA"}:
                ops = [t for t in self.transform.transforms if not isinstance(t, transforms.ColorJitter)]
                combined_tensor = transforms.Compose(ops)(combined_pil)
            else:
                combined_tensor = self.transform(combined_pil)

        if self.return_meta:
            meta = {
                "patient": patient,
                "slice": slice_number,
            }
            return combined_tensor, label, meta

        return combined_tensor, label
