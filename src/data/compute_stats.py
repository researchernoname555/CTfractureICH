from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.data.image_resolver import resolve_slice_path
from src.utils.io import load_yaml, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute dataset mean/std for normalization")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--split", type=str, default="train", choices=["train", "test"])
    parser.add_argument("--out", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)

    root = Path(config["data"]["root"])
    dataset_dir = root / config["data"]["dataset_dir"]
    if args.split == "train":
        csv_path = root / config["data"]["train_csv"]
        image_root = dataset_dir / "train"
    else:
        csv_path = root / config["data"]["test_csv"]
        image_root = dataset_dir / "test"

    df = pd.read_csv(csv_path)

    all_pixels = []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        patient = int(row["PatientNumber"])
        slice_number = int(row["SliceNumber"])
        image_path = resolve_slice_path(image_root, patient, slice_number)
        image = Image.open(image_path).convert("L")
        arr = np.array(image, dtype="float32") / 255.0
        all_pixels.append(arr.flatten())

    stacked = np.concatenate(all_pixels)
    mean = float(stacked.mean())
    std = float(stacked.std())

    payload = {"split": args.split, "mean": mean, "std": std}
    out_path = Path(args.out) if args.out else Path("outputs") / f"stats_{args.split}.json"
    save_json(payload, out_path)
    print(payload)


if __name__ == "__main__":
    main()
