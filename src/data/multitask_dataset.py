"""
Multi-Task Dataset for Fracture Classification with Auxiliary Tasks

This dataset loads:
1. Clean grayscale CT images (primary)
2. Bleeding segmentation masks (auxiliary)
3. Parenchymal segmentation masks (auxiliary)

Enables multi-task learning where bleeding features help fracture classification.
"""

import torch
from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd

from .image_resolver import resolve_slice_path, try_resolve_slice_path

class MultiTaskCTDataset(Dataset):
    """
    Multi-task dataset for CT fracture classification

    Tasks:
    - Main: Fracture classification (binary)
    - Auxiliary 1: Bleeding segmentation (pixel-wise)
    - Auxiliary 2: Parenchymal segmentation (pixel-wise)
    - Auxiliary 3: Hemorrhage type classification (multi-class)
    """

    def __init__(
        self,
        root_dir: str,
        split_csv: str,
        split: str = 'train',
        img_size: int = 512,
        transform=None,
        use_bleeding_task: bool = True,
        use_parenchymal_task: bool = True,
        use_hemorrhage_type_task: bool = True,
        two_point_five_d: bool = False,
        crop_head: bool = False,
        crop_margin: int = 10,
        background_threshold: float = 0.05,
    ):
        """
        Args:
            root_dir: Root directory containing dataset folders
            split_csv: Path to CSV with train/test split
            split: 'train' or 'test'
            img_size: Target image size
            transform: Augmentation transforms
            use_bleeding_task: Enable bleeding segmentation auxiliary task
            use_parenchymal_task: Enable parenchymal segmentation auxiliary task
            use_hemorrhage_type_task: Enable hemorrhage type classification
        """
        self.root = Path(root_dir)
        self.split = split
        self.img_size = img_size
        self.transform = transform

        self.use_bleeding = use_bleeding_task
        self.use_parenchymal = use_parenchymal_task
        self.use_hemorrhage_type = use_hemorrhage_type_task
        self.two_point_five_d = two_point_five_d
        self.crop_head = crop_head
        self.crop_margin = crop_margin
        self.background_threshold = background_threshold

        # Dataset directories
        self.clean_dir = self.root / 'dataset_windowing_img_overall' / split
        self.bleeding_dir = self.root / 'dataset_img_ich_pcc' / split
        self.parenchymal_dir = self.root / 'dataset_img_ppc_seg' / split

        # Load split
        df = pd.read_csv(split_csv)
        self.samples = df.to_dict('records')

        # Hemorrhage type mapping
        self.hemorrhage_types = [
            'No_Hemorrhage',
            'Epidural',
            'Intraparenchymal',
            'Intraventricular',
            'Subarachnoid',
            'Subdural'
        ]

    def __len__(self):
        return len(self.samples)

    def _extract_bleeding_mask(self, img_rgb: np.ndarray) -> np.ndarray:
        """
        Extract bleeding mask from red overlay
        Red pixels (R > 50, G < 30, B < 30) indicate bleeding
        """
        r, g, b = img_rgb[:, :, 0], img_rgb[:, :, 1], img_rgb[:, :, 2]
        mask = (r > 50) & (g < 30) & (b < 30)
        return mask.astype(np.float32)

    def _extract_parenchymal_mask(self, img_rgb: np.ndarray) -> np.ndarray:
        """
        Extract parenchymal segmentation mask from blue overlay
        Blue pixels (B > 100, R < 50, G < 50) indicate parenchyma
        """
        r, g, b = img_rgb[:, :, 0], img_rgb[:, :, 1], img_rgb[:, :, 2]
        mask = (b > 100) & (r < 50) & (g < 50)
        return mask.astype(np.float32)

    def _to_grayscale(self, img_rgb: np.ndarray) -> np.ndarray:
        """Convert RGB to grayscale (use R channel as all are equal in clean images)"""
        return img_rgb[:, :, 0]

    def __getitem__(self, idx):
        sample = self.samples[idx]
        patient = sample['PatientNumber']
        slice_num = sample['SliceNumber']

        # Load clean CT image (primary input)
        clean_path = resolve_slice_path(self.clean_dir, patient, slice_num)
        center_img = Image.open(clean_path).convert('RGB')

        # 2.5D: stack previous/next clean slices as channels
        if self.two_point_five_d:
            prev_path = try_resolve_slice_path(self.clean_dir, patient, slice_num - 1)
            next_path = try_resolve_slice_path(self.clean_dir, patient, slice_num + 1)
            prev_img = Image.open(prev_path).convert('RGB') if prev_path else center_img
            next_img = Image.open(next_path).convert('RGB') if next_path else center_img
            img_stack = [prev_img, center_img, next_img]
        else:
            img_stack = [center_img]

        # Optional head crop using center slice
        if self.crop_head:
            arr = np.array(center_img.convert('L'), dtype=np.float32) / 255.0
            mask = arr > self.background_threshold
            if mask.sum() > 0:
                ys, xs = np.where(mask)
                y0, y1 = ys.min(), ys.max()
                x0, x1 = xs.min(), xs.max()
                y0 = max(int(y0) - self.crop_margin, 0)
                x0 = max(int(x0) - self.crop_margin, 0)
                y1 = min(int(y1) + self.crop_margin, arr.shape[0] - 1)
                x1 = min(int(x1) + self.crop_margin, arr.shape[1] - 1)
                box = (x0, y0, x1 + 1, y1 + 1)
                img_stack = [img.crop(box) for img in img_stack]
                center_img = center_img.crop(box)

        # Resize and convert to array
        if self.two_point_five_d:
            img_resized = [img.resize((self.img_size, self.img_size), Image.BILINEAR) for img in img_stack]
            channels = [np.array(im)[:, :, 0].astype(np.float32) / 255.0 for im in img_resized]
            img_array = np.stack(channels, axis=0)  # [3, H, W]
        else:
            img = img_stack[0].resize((self.img_size, self.img_size), Image.BILINEAR)
            img_array = np.array(img)
            img_gray = self._to_grayscale(img_array).astype(np.float32) / 255.0
            img_array = np.expand_dims(img_gray, axis=0)  # [1, H, W]

        # Apply transforms (augmentation)
        if self.transform is not None:
            img_array = self.transform(img_array)
            img_tensor = torch.from_numpy(img_array)
        else:
            img_tensor = torch.from_numpy(img_array)

        # Main task: Fracture classification
        fracture_label = torch.tensor(sample['Fracture_Yes_No'], dtype=torch.float32)

        result = {
            'image': img_tensor,
            'fracture': fracture_label,
            'patient': patient,
            'slice': slice_num,
        }

        # Auxiliary task 1: Bleeding segmentation
        if self.use_bleeding:
            bleeding_path = try_resolve_slice_path(self.bleeding_dir, patient, slice_num)
            if bleeding_path is not None and bleeding_path.exists():
                bleeding_img = Image.open(bleeding_path).convert('RGB')
                if self.crop_head:
                    bleeding_img = bleeding_img.crop(center_img.getbbox()) if center_img.getbbox() else bleeding_img
                bleeding_img = bleeding_img.resize((self.img_size, self.img_size), Image.NEAREST)
                bleeding_array = np.array(bleeding_img)
                bleeding_mask = self._extract_bleeding_mask(bleeding_array)
                result['bleeding_mask'] = torch.from_numpy(bleeding_mask).unsqueeze(0)
            else:
                result['bleeding_mask'] = torch.zeros(1, self.img_size, self.img_size)

        # Auxiliary task 2: Parenchymal segmentation
        if self.use_parenchymal:
            ppc_path = try_resolve_slice_path(self.parenchymal_dir, patient, slice_num)
            if ppc_path is not None and ppc_path.exists():
                ppc_img = Image.open(ppc_path).convert('RGB')
                if self.crop_head:
                    ppc_img = ppc_img.crop(center_img.getbbox()) if center_img.getbbox() else ppc_img
                ppc_img = ppc_img.resize((self.img_size, self.img_size), Image.NEAREST)
                ppc_array = np.array(ppc_img)
                ppc_mask = self._extract_parenchymal_mask(ppc_array)
                result['parenchymal_mask'] = torch.from_numpy(ppc_mask).unsqueeze(0)
            else:
                result['parenchymal_mask'] = torch.zeros(1, self.img_size, self.img_size)

        # Auxiliary task 3: Hemorrhage type classification
        if self.use_hemorrhage_type:
            # Create one-hot encoding for hemorrhage types
            hemorrhage_vector = torch.zeros(len(self.hemorrhage_types))
            for i, hem_type in enumerate(self.hemorrhage_types):
                if sample.get(hem_type, 0) == 1:
                    hemorrhage_vector[i] = 1.0
            result['hemorrhage_type'] = hemorrhage_vector

        return result


def get_multitask_dataloader(
    root_dir: str,
    split_csv: str,
    split: str = 'train',
    batch_size: int = 16,
    img_size: int = 512,
    num_workers: int = 4,
    use_bleeding: bool = True,
    use_parenchymal: bool = True,
    use_hemorrhage_type: bool = True,
    shuffle: bool = True,
):
    """
    Create DataLoader for multi-task learning

    Returns batches with:
    - image: [B, 1, H, W] - Clean CT images
    - fracture: [B] - Fracture labels
    - bleeding_mask: [B, 1, H, W] - Bleeding segmentation (optional)
    - parenchymal_mask: [B, 1, H, W] - Parenchymal segmentation (optional)
    - hemorrhage_type: [B, num_types] - Hemorrhage type labels (optional)
    """
    dataset = MultiTaskCTDataset(
        root_dir=root_dir,
        split_csv=split_csv,
        split=split,
        img_size=img_size,
        use_bleeding_task=use_bleeding,
        use_parenchymal_task=use_parenchymal,
        use_hemorrhage_type_task=use_hemorrhage_type,
    )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )

    return loader


if __name__ == '__main__':
    # Test the dataset
    import sys
    sys.path.append('..')

    loader = get_multitask_dataloader(
        root_dir='$DATA_ROOT',
        split_csv='$DATA_ROOT/train_split_rows.csv',
        split='train',
        batch_size=2,
        num_workers=0,
    )

    batch = next(iter(loader))
    print("Batch keys:", batch.keys())
    print("Image shape:", batch['image'].shape)
    print("Fracture shape:", batch['fracture'].shape)
    print("Bleeding mask shape:", batch['bleeding_mask'].shape)
    print("Parenchymal mask shape:", batch['parenchymal_mask'].shape)
    print("Hemorrhage type shape:", batch['hemorrhage_type'].shape)

    print("\nSample bleeding mask stats:")
    print("  Min:", batch['bleeding_mask'].min().item())
    print("  Max:", batch['bleeding_mask'].max().item())
    print("  Mean:", batch['bleeding_mask'].mean().item())
    print("  Num positive pixels:", (batch['bleeding_mask'] > 0).sum().item())
