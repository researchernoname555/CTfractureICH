from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import CTSliceDataset
from src.data.transforms import build_transforms
from src.models.simple_cnn import SimpleCNN
from src.models.torchvision_models import build_torchvision_model
from src.utils.io import load_json, load_yaml
from src.data.csv_index import filter_missing_samples
from src.utils.metrics import aggregate_by_patient, compute_auc, compute_brier, compute_metrics, sigmoid


def build_model(arch: str, in_channels: int, pretrained: bool) -> torch.nn.Module:
    if arch in {
        "resnet18",
        "resnet34",
        "resnet50",
        "vgg16",
        "densenet121",
        "efficientnet_b0",
        "convnext_tiny",
        "swin_t",
        "vit_b_16",
    }:
        return build_torchvision_model(arch=arch, in_channels=in_channels, pretrained=pretrained)
    if arch == "simple_cnn":
        return SimpleCNN(in_channels=in_channels)
    raise ValueError(f"Unknown arch: {arch}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CT slice classifier")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--out", type=str, default=None, help="Optional path to save metrics json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights_path = Path(args.weights)
    run_dir = weights_path.parent

    config_path = Path(args.config) if args.config else run_dir / "config.yaml"
    config = load_yaml(config_path)

    threshold = args.threshold
    if threshold is None:
        threshold_path = run_dir / "threshold.json"
        if threshold_path.exists():
            threshold = load_json(threshold_path).get("threshold", 0.5)
        else:
            threshold = 0.5

    root = Path(config["data"]["root"])
    dataset_dir = root / config["data"]["dataset_dir"]
    label_col = config["data"]["label_col"]

    if args.split == "test":
        df_path = run_dir / "test_split_used.csv"
        image_root = dataset_dir / "test"
    elif args.split == "val":
        df_path = run_dir / "val_split.csv"
        image_root = dataset_dir / "train"
    else:
        df_path = run_dir / "train_split_used.csv"
        image_root = dataset_dir / "train"

    if not df_path.exists():
        raise FileNotFoundError(f"Missing split file: {df_path}")

    import pandas as pd

    df = pd.read_csv(df_path)
    if config.get("data", {}).get("filter_missing", True):
        df, missing_df = filter_missing_samples(df, image_root)
        if not missing_df.empty:
            print(f"Filtered {len(missing_df)} missing samples from {args.split} split")

    data_cfg = config.get("data", {})
    two_point_five_d = bool(data_cfg.get("two_point_five_d", False))
    stack_depth = int(data_cfg.get("stack_depth", 3 if two_point_five_d else 1))
    if stack_depth > 1:
        two_point_five_d = True

    tf_cfg = config["transforms"]
    eval_tf = build_transforms(
        train=False,
        img_size=int(tf_cfg["img_size"]),
        normalize=bool(tf_cfg["normalize"]),
        mean=float(tf_cfg["mean"]),
        std=float(tf_cfg["std"]),
        rotation_deg=0,
        translate=0,
        brightness=0,
        contrast=0,
        horizontal_flip=False,
        stack_depth=stack_depth,
    )

    model_cfg = config["model"]
    model = build_model(
        arch=model_cfg["arch"],
        in_channels=int(model_cfg["in_channels"]),
        pretrained=bool(model_cfg.get("pretrained", False)),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device)
    model.eval()

    crop_head = bool(data_cfg.get("crop_head", False))
    crop_margin = int(data_cfg.get("crop_margin", 10))
    background_threshold = float(data_cfg.get("background_threshold", 0.05))

    ds = CTSliceDataset(
        df,
        image_root=image_root,
        label_col=label_col,
        transform=eval_tf,
        input_channels=int(model_cfg["in_channels"]),
        two_point_five_d=two_point_five_d,
        stack_depth=stack_depth,
        crop_head=crop_head,
        crop_margin=crop_margin,
        background_threshold=background_threshold,
    )
    loader = DataLoader(ds, batch_size=int(config["train"]["batch_size"]), shuffle=False)

    all_logits = []
    all_labels = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images).squeeze(1)
            all_logits.append(logits.cpu().numpy())
            all_labels.append(labels.numpy())
    logits = np.concatenate(all_logits)
    labels = np.concatenate(all_labels)
    probs = sigmoid(logits)

    metrics = compute_metrics(labels, probs, threshold)
    metrics["brier"] = compute_brier(labels, probs)
    metrics.update(compute_auc(labels, probs))

    patient_cfg = config.get("metrics", {}).get("patient_agg", ["max", "mean"])
    patient_ids = df["PatientNumber"].values
    patient_metrics = {}
    for agg in patient_cfg:
        pt_true, pt_prob, _ = aggregate_by_patient(labels, probs, patient_ids, agg=agg)
        pt_metrics = compute_metrics(pt_true, pt_prob, threshold)
        pt_metrics["brier"] = compute_brier(pt_true, pt_prob)
        patient_metrics[agg] = pt_metrics

    print(f"Split: {args.split}")
    print(f"Threshold: {threshold:.2f}")
    print("Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print(
        "Summary: "
        f"F2={metrics.get('f2', float('nan')):.4f} | "
        f"Recall={metrics.get('recall', float('nan')):.4f} | "
        f"PR-AUC={metrics.get('pr_auc', float('nan')):.4f} | "
        f"ROC-AUC={metrics.get('roc_auc', float('nan')):.4f}"
    )
    print("Patient-level Metrics:")
    for agg, vals in patient_metrics.items():
        print(f"  {agg}: {vals}")

    if args.out:
        from src.utils.io import save_json

        payload = {"slice_level": metrics, "patient_level": patient_metrics}
        save_json(payload, args.out)


if __name__ == "__main__":
    main()
