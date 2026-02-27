from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from .image_resolver import resolve_slice_path, try_resolve_slice_path


def _stack_to_rgb(images: Sequence[Image.Image]) -> Image.Image:
    arrs = [np.array(img, dtype="uint8") for img in images]
    stacked = np.stack(arrs, axis=-1)
    return Image.fromarray(stacked, mode="RGB")


def _crop_bbox(center_img: Image.Image, crop_margin: int, background_threshold: float) -> Tuple[int, int, int, int] | None:
    arr = np.array(center_img, dtype="float32") / 255.0
    mask = arr > background_threshold
    if mask.sum() == 0:
        return None
    ys, xs = np.where(mask)
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    y0 = max(int(y0) - crop_margin, 0)
    x0 = max(int(x0) - crop_margin, 0)
    y1 = min(int(y1) + crop_margin, arr.shape[0] - 1)
    x1 = min(int(x1) + crop_margin, arr.shape[1] - 1)
    return (x0, y0, x1 + 1, y1 + 1)


class TwoStreamCTDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        ct_root: str | Path,
        ppc_root: str | Path,
        label_col: str,
        ct_transform: Optional[Callable] = None,
        ppc_transform: Optional[Callable] = None,
        ct_two_point_five_d: bool = False,
        ct_stack_depth: int | None = None,
        crop_head: bool = False,
        crop_margin: int = 10,
        background_threshold: float = 0.05,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.ct_root = Path(ct_root)
        self.ppc_root = Path(ppc_root)
        self.label_col = label_col
        self.ct_transform = ct_transform
        self.ppc_transform = ppc_transform
        self.ct_two_point_five_d = ct_two_point_five_d
        if ct_stack_depth is None:
            self.ct_stack_depth = 3 if self.ct_two_point_five_d else 1
        else:
            self.ct_stack_depth = int(ct_stack_depth)
            if self.ct_stack_depth > 1:
                self.ct_two_point_five_d = True
        if self.ct_stack_depth % 2 == 0 or self.ct_stack_depth < 1:
            raise ValueError(f"ct_stack_depth must be odd and >=1, got {self.ct_stack_depth}")
        self.crop_head = crop_head
        self.crop_margin = crop_margin
        self.background_threshold = background_threshold

    def __len__(self) -> int:
        return len(self.df)

    def _load_gray(self, path: Path) -> Image.Image:
        return Image.open(path).convert("L")

    def build_inputs(
        self,
        patient: int,
        slice_number: int,
        return_meta: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Image.Image] | Tuple[torch.Tensor, torch.Tensor, Image.Image, Image.Image, Tuple[int, int, int, int] | None]:
        ct_center_path = resolve_slice_path(self.ct_root, patient, slice_number)
        ct_center_full = self._load_gray(ct_center_path)
        ct_center = ct_center_full

        if self.ct_two_point_five_d and self.ct_stack_depth > 1:
            radius = self.ct_stack_depth // 2
            ct_stack = []
            for offset in range(-radius, radius + 1):
                ct_path = try_resolve_slice_path(self.ct_root, patient, slice_number + offset)
                ct_stack.append(self._load_gray(ct_path) if ct_path else ct_center)
            if self.ct_stack_depth == 3:
                ct_pil = _stack_to_rgb(ct_stack)
            else:
                ct_pil = ct_stack
        else:
            ct_pil = ct_center

        ppc_path = resolve_slice_path(self.ppc_root, patient, slice_number)
        ppc_pil = self._load_gray(ppc_path)

        bbox = None
        if self.crop_head:
            bbox = _crop_bbox(ct_center_full, self.crop_margin, self.background_threshold)
            if bbox:
                if isinstance(ct_pil, Sequence):
                    ct_pil = [img.crop(bbox) for img in ct_pil]
                else:
                    ct_pil = ct_pil.crop(bbox)
                ct_center = ct_center.crop(bbox)
                ppc_pil = ppc_pil.crop(bbox)

        if self.ct_transform:
            ct_tensor = self.ct_transform(ct_pil)
        else:
            if isinstance(ct_pil, Sequence):
                arrs = [np.array(img, dtype="float32") / 255.0 for img in ct_pil]
                ct_tensor = torch.from_numpy(np.stack(arrs, axis=0))
            else:
                ct_tensor = torch.from_numpy(np.array(ct_pil, dtype="float32")).unsqueeze(0) / 255.0

        if self.ppc_transform:
            ppc_tensor = self.ppc_transform(ppc_pil)
        else:
            ppc_tensor = torch.from_numpy(np.array(ppc_pil, dtype="float32")).unsqueeze(0) / 255.0

        if return_meta:
            return ct_tensor, ppc_tensor, ct_center, ct_center_full, bbox
        return ct_tensor, ppc_tensor, ct_center

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        patient = int(row["PatientNumber"])
        slice_number = int(row["SliceNumber"])
        label = float(row[self.label_col])

        ct_tensor, ppc_tensor, _ = self.build_inputs(patient, slice_number)
        return ct_tensor, ppc_tensor, label
