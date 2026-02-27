from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from .image_resolver import resolve_slice_path, try_resolve_slice_path


@dataclass
class SampleMeta:
    patient: int
    slice_number: int
    path: str


class CTSliceDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        image_root: str | Path,
        label_col: str,
        transform: Optional[Callable] = None,
        input_channels: int = 1,
        return_meta: bool = False,
        two_point_five_d: bool = False,
        stack_depth: int | None = None,
        crop_head: bool = False,
        crop_margin: int = 10,
        background_threshold: float = 0.05,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.image_root = Path(image_root)
        self.label_col = label_col
        self.transform = transform
        self.input_channels = input_channels
        self.return_meta = return_meta
        self.two_point_five_d = two_point_five_d
        if stack_depth is None:
            self.stack_depth = 3 if self.two_point_five_d else 1
        else:
            self.stack_depth = int(stack_depth)
            if self.stack_depth > 1:
                self.two_point_five_d = True
        if self.stack_depth % 2 == 0 or self.stack_depth < 1:
            raise ValueError(f"stack_depth must be odd and >=1, got {self.stack_depth}")
        self.crop_head = crop_head
        self.crop_margin = crop_margin
        self.background_threshold = background_threshold

    def __len__(self) -> int:
        return len(self.df)

    def _load_pil(self, path: Path) -> Image.Image:
        """
        Load an image while preserving true RGB inputs (e.g., HU-to-RGB).

        Many single-window datasets are stored as 3-channel JPGs with identical
        R/G/B values. For those, we collapse to grayscale ("L") to keep the
        expected channel count stable.
        """
        img = Image.open(path)
        # Normalize exotic modes (P, RGBA, etc.) into RGB for inspection.
        if img.mode not in {"L", "RGB"}:
            img = img.convert("RGB")
        if img.mode == "RGB":
            arr = np.array(img, dtype="uint8")
            if arr.ndim == 3 and arr.shape[2] == 3:
                # If channels are identical, treat as grayscale.
                if np.array_equal(arr[:, :, 0], arr[:, :, 1]) and np.array_equal(arr[:, :, 0], arr[:, :, 2]):
                    return Image.fromarray(arr[:, :, 0], mode="L")
            return img
        return img.convert("L")

    def _expected_slice_channels(self) -> int | None:
        """
        Infer expected channels per slice from (input_channels, stack_depth).

        - For 1D: expected == input_channels (typically 1 or 3)
        - For 2.5D: expected == input_channels / stack_depth (typically 1 or 3)

        Returns 1 or 3 when inference is unambiguous, else None.
        """
        if self.stack_depth > 1 and self.two_point_five_d:
            if self.input_channels % self.stack_depth != 0:
                return None
            per_slice = self.input_channels // self.stack_depth
        else:
            per_slice = self.input_channels
        return per_slice if per_slice in {1, 3} else None

    @staticmethod
    def _coerce_mode(img: Image.Image, channels: int) -> Image.Image:
        if channels == 1:
            return img if img.mode == "L" else img.convert("L")
        if channels == 3:
            return img if img.mode == "RGB" else img.convert("RGB")
        return img

    def _stack_to_rgb(self, images: Sequence[Image.Image]) -> Image.Image:
        arrs = [np.array(img, dtype="uint8") for img in images]
        stacked = np.stack(arrs, axis=-1) 
        return Image.fromarray(stacked, mode="RGB")

    def _crop_bbox(self, center_img: Image.Image) -> Tuple[int, int, int, int] | None:
        # Always compute the foreground mask in grayscale to support RGB inputs.
        arr = np.array(center_img.convert("L"), dtype="float32") / 255.0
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

    def _load_slice_stack(self, patient: int, slice_number: int) -> Tuple[Sequence[Image.Image], Image.Image]:
        center_path = resolve_slice_path(self.image_root, patient, slice_number)
        center = self._load_pil(center_path)
        if self.stack_depth <= 1 or not self.two_point_five_d:
            return [center], center

        radius = self.stack_depth // 2
        stack = []
        for offset in range(-radius, radius + 1):
            slice_path = try_resolve_slice_path(self.image_root, patient, slice_number + offset)
            stack.append(self._load_pil(slice_path) if slice_path is not None else center)
        return stack, center

    @staticmethod
    def _pil_to_chw(img: Image.Image) -> np.ndarray:
        arr = np.array(img, dtype="float32") / 255.0
        if arr.ndim == 2:
            return arr[np.newaxis, :, :]
        if arr.ndim == 3:
            return arr.transpose(2, 0, 1)
        raise ValueError(f"Unexpected image array shape: {arr.shape}")

    def build_input_tensor(self, patient: int, slice_number: int) -> Tuple[torch.Tensor, Image.Image]:
        images, center = self._load_slice_stack(patient, slice_number)

        if self.crop_head:
            bbox = self._crop_bbox(center)
            if bbox is not None:
                images = [img.crop(bbox) for img in images]
                center = center.crop(bbox)

        # Enforce a consistent per-slice channel count across the stack.
        # Some datasets contain a mixture of RGB and grayscale slices (or RGB files
        # with identical channels). Without coercion, stacking can yield variable
        # channel counts like 7 (=3+3+1) and crash when the model expects 9.
        expected = self._expected_slice_channels()
        if expected is not None:
            images = [self._coerce_mode(img, expected) for img in images]
            center = self._coerce_mode(center, expected)

        if self.stack_depth > 1 and self.two_point_five_d:
            # Keep slices as a list so transforms can concatenate channels.
            # This supports both grayscale stacks (C=stack_depth) and RGB stacks
            # (C=3*stack_depth for HU-to-RGB inputs).
            image = images
        else:
            image = images[0]

        if self.transform is not None:
            tensor = self.transform(image)
        else:
            if isinstance(image, Sequence) and not isinstance(image, Image.Image):
                chw = [self._pil_to_chw(img) for img in image]
                tensor = torch.from_numpy(np.concatenate(chw, axis=0))
            else:
                tensor = torch.from_numpy(self._pil_to_chw(image))

        if tensor.shape[0] != self.input_channels:
            if self.input_channels == 1 and tensor.shape[0] > 1:
                center_idx = tensor.shape[0] // 2
                tensor = tensor[center_idx : center_idx + 1, ...]
            elif self.input_channels == 3 and tensor.shape[0] >= 3:
                center_idx = tensor.shape[0] // 2
                tensor = tensor[center_idx - 1 : center_idx + 2, ...]
            elif tensor.shape[0] == 1 and self.input_channels > 1:
                tensor = tensor.repeat(self.input_channels, 1, 1)
            else:
                raise ValueError(
                    f"Input channel mismatch: tensor has {tensor.shape[0]} channels but model expects "
                    f"{self.input_channels}. Check stack_depth/in_channels config."
                )

        return tensor, center

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        patient = int(row["PatientNumber"])
        slice_number = int(row["SliceNumber"])
        label = float(row[self.label_col])
        image, _ = self.build_input_tensor(patient, slice_number)

        if self.return_meta:
            image_path = resolve_slice_path(self.image_root, patient, slice_number)
            meta = SampleMeta(patient=patient, slice_number=slice_number, path=str(image_path))
            return image, torch.tensor(label, dtype=torch.float32), meta
        return image, torch.tensor(label, dtype=torch.float32)
