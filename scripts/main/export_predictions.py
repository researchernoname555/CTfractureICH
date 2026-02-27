from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import CTSliceDataset
from src.data.multichannel_dataset import MultiChannelCTDataset
from src.data.transforms import build_transforms
from src.train import build_model
from src.utils.io import load_yaml
from src.utils.metrics import compute_metrics, sigmoid


def _collect_logits(model: torch.nn.Module, loader: torch.utils.data.DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    all_logits: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            if len(batch) == 3:
                images, _, _ = batch
            else:
                images, _ = batch
            images = images.to(device)
            logits = model(images).squeeze(1)
            all_logits.append(logits.detach().cpu().numpy())
    return np.concatenate(all_logits)


def _resolve_csv_path(path_str: str, root: Path) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    if path.exists():
        return path
    return root / path


def _pred_df(split_df: pd.DataFrame, label_col: str, logits: np.ndarray, probs: np.ndarray) -> pd.DataFrame:
    cols: list[str] = []
    for c in ["PatientNumber", "SliceNumber"]:
        if c in split_df.columns:
            cols.append(c)
    cols.append(label_col)
    out = split_df[cols].copy()
    out = out.rename(columns={label_col: "label"})
    out["logit"] = logits.astype(np.float32)
    out["prob"] = probs.astype(np.float32)
    return out


def _device_from_arg(value: str) -> torch.device:
    v = value.lower()
    if v == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if v in {"cuda", "cpu"}:
        return torch.device(v)
    raise ValueError("--device must be one of: auto, cuda, cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export per-slice predictions CSV from an existing run directory.")
    parser.add_argument("--run_dir", type=str, required=True, help="Run directory containing config.yaml + model weights.")
    parser.add_argument("--split", type=str, choices=["val", "test", "both"], default="both")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="auto", help="auto|cuda|cpu")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    cfg_path = run_dir / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(cfg_path)
    config = load_yaml(cfg_path)

    root = Path(config["data"]["root"])
    data_cfg = config.get("data", {})
    use_multichannel = bool(data_cfg.get("use_multichannel", False))

    if use_multichannel and "dataset_dir" not in data_cfg:
        dataset_dir = root / data_cfg["ct_dataset_dir"]
    else:
        dataset_dir = root / data_cfg["dataset_dir"]

    label_col = str(data_cfg["label_col"])
    two_point_five_d = bool(data_cfg.get("two_point_five_d", False))
    stack_depth = int(data_cfg.get("stack_depth", 3 if two_point_five_d else 1))
    if stack_depth > 1:
        two_point_five_d = True

    crop_head = bool(data_cfg.get("crop_head", False))
    crop_margin = int(data_cfg.get("crop_margin", 10))
    background_threshold = float(data_cfg.get("background_threshold", 0.05))

    tf_cfg = config["transforms"]
    tf_stack_depth = None if use_multichannel else stack_depth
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
        stack_depth=tf_stack_depth,
    )

    model_cfg = config["model"]
    model = build_model(
        arch=str(model_cfg["arch"]),
        in_channels=int(model_cfg["in_channels"]),
        pretrained=bool(model_cfg.get("pretrained", False)),
    )
    device = _device_from_arg(args.device)
    model.to(device)

    weights_path = run_dir / "model_weights.pt"
    if not weights_path.exists():
        weights_path = run_dir / "best.pt"
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing weights: {run_dir}/model_weights.pt or {run_dir}/best.pt")
    model.load_state_dict(torch.load(weights_path, map_location=device))

    thr_path = run_dir / "threshold.json"
    thr = None
    if thr_path.exists():
        try:
            thr = float(json.loads(thr_path.read_text()).get("threshold"))
        except Exception:
            thr = None
    if thr is None:
        metrics_path = run_dir / "metrics.json"
        if metrics_path.exists():
            try:
                thr = float(json.loads(metrics_path.read_text()).get("best_threshold"))
            except Exception:
                thr = None

    def do_split(name: str) -> None:
        split_csv = run_dir / ("val_split.csv" if name == "val" else "test_split_used.csv")
        if not split_csv.exists():
            raise FileNotFoundError(split_csv)
        out_csv = run_dir / f"predictions_{name}.csv"
        if out_csv.exists() and not args.overwrite:
            print(f"Skip {name}: {out_csv} exists (use --overwrite).")
            return

        split_df = pd.read_csv(split_csv)

        if use_multichannel:
            ct_dataset_dir = root / data_cfg["ct_dataset_dir"]
            bleeding_dataset_dir = root / data_cfg["bleeding_dataset_dir"]
            split_root = "train" if name == "val" else ("train" if data_cfg.get("test_use_train", False) else "test")
            ds = MultiChannelCTDataset(
                df=split_df,
                ct_root=ct_dataset_dir / split_root,
                bleeding_root=bleeding_dataset_dir / split_root,
                label_col=label_col,
                transform=eval_tf,
                input_channels=int(model_cfg["in_channels"]),
                two_point_five_d=two_point_five_d,
                crop_head=crop_head,
                crop_margin=crop_margin,
                background_threshold=background_threshold,
            )
        else:
            split_root = "train" if name == "val" else ("train" if data_cfg.get("test_use_train", False) else "test")
            ds = CTSliceDataset(
                split_df,
                image_root=dataset_dir / split_root,
                label_col=label_col,
                transform=eval_tf,
                input_channels=int(model_cfg["in_channels"]),
                two_point_five_d=two_point_five_d,
                stack_depth=stack_depth,
                crop_head=crop_head,
                crop_margin=crop_margin,
                background_threshold=background_threshold,
            )

        loader = torch.utils.data.DataLoader(
            ds,
            batch_size=int(args.batch_size),
            shuffle=False,
            num_workers=int(args.num_workers),
            pin_memory=(device.type == "cuda"),
        )

        logits = _collect_logits(model, loader, device)
        probs = sigmoid(logits)
        pred = _pred_df(split_df, label_col, logits, probs)
        pred.to_csv(out_csv, index=False)
        print(f"Wrote {out_csv} ({len(pred)} rows)")

        # Quick sanity metric if threshold is known.
        if thr is not None and "label" in pred.columns:
            y = pred["label"].values.astype(float)
            p = pred["prob"].values.astype(float)
            m = compute_metrics(y, p, float(thr))
            print(
                f"{name}: thr={thr:.4f} | F2={m['f2']:.4f} | Sens={m['recall']:.4f} | Spec={m['specificity']:.4f}"
            )

    if args.split in {"val", "both"}:
        do_split("val")
    if args.split in {"test", "both"}:
        do_split("test")


if __name__ == "__main__":
    main()
