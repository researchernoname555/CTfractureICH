from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch

from src.data.dataset import CTSliceDataset
from src.data.multichannel_dataset import MultiChannelCTDataset
from src.data.transforms import build_transforms
from src.gradcam import GradCAM, get_gradcam_target_layer
from src.train import build_model
from src.utils.io import load_yaml


def _device_from_arg(value: str) -> torch.device:
    v = value.lower()
    if v == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if v in {"cuda", "cpu"}:
        return torch.device(v)
    raise ValueError("--device must be one of: auto, cuda, cpu")


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(np.float32)
    b = b.reshape(-1).astype(np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)
    return float(np.dot(a, b) / denom)


def _iou_top_quantile(a: np.ndarray, b: np.ndarray, q: float) -> float:
    q = float(q)
    ta = float(np.quantile(a, q))
    tb = float(np.quantile(b, q))
    ma = a >= ta
    mb = b >= tb
    inter = int(np.logical_and(ma, mb).sum())
    union = int(np.logical_or(ma, mb).sum())
    return float(inter / union) if union > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantify Grad-CAM stability across adjacent slices.")
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--split", type=str, choices=["val", "test"], default="test")
    parser.add_argument("--device", type=str, default="auto", help="auto|cuda|cpu")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--target_layer", type=str, default=None, help="Optional model module name for Grad-CAM.")
    parser.add_argument(
        "--top_quantile",
        type=float,
        default=0.8,
        help="Quantile used to binarize CAM for IoU (e.g., 0.8 = top 20%%).",
    )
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
    arch = str(model_cfg["arch"])
    model = build_model(
        arch=arch,
        in_channels=int(model_cfg["in_channels"]),
        pretrained=False,
    )
    device = _device_from_arg(args.device)
    model.to(device)

    weights_path = run_dir / "model_weights.pt"
    if not weights_path.exists():
        weights_path = run_dir / "best.pt"
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing weights: {run_dir}/model_weights.pt or {run_dir}/best.pt")
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    target_layer = get_gradcam_target_layer(model, arch=arch, target_name=args.target_layer)
    cam = GradCAM(model=model, target_layer=target_layer)

    split_csv = run_dir / ("val_split.csv" if args.split == "val" else "test_split_used.csv")
    if not split_csv.exists():
        raise FileNotFoundError(split_csv)
    split_df = pd.read_csv(split_csv)
    if "PatientNumber" not in split_df.columns:
        raise ValueError("split CSV must include PatientNumber")
    if "SliceNumber" in split_df.columns:
        split_df = split_df.sort_values(["PatientNumber", "SliceNumber"]).reset_index(drop=True)
    else:
        split_df = split_df.sort_values(["PatientNumber"]).reset_index(drop=True)

    if use_multichannel:
        ct_dataset_dir = root / data_cfg["ct_dataset_dir"]
        bleeding_dataset_dir = root / data_cfg["bleeding_dataset_dir"]
        split_root = "train" if args.split == "val" else ("train" if data_cfg.get("test_use_train", False) else "test")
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
        split_root = "train" if args.split == "val" else ("train" if data_cfg.get("test_use_train", False) else "test")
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

    prev_pid: Optional[int] = None
    prev_slice: Optional[int] = None
    prev_cam: Optional[np.ndarray] = None
    rows = []

    # Grad-CAM requires gradients, so do NOT wrap in torch.no_grad().
    idx = 0
    for batch in loader:
        if len(batch) == 3:
            images, _, _ = batch
        else:
            images, _ = batch
        # Restrict to batch_size=1 for stable per-slice attribution.
        if images.shape[0] != 1:
            raise ValueError("Use --batch_size 1 for Grad-CAM stability computation.")
        pid = int(split_df.iloc[idx]["PatientNumber"])
        slice_no = int(split_df.iloc[idx]["SliceNumber"]) if "SliceNumber" in split_df.columns else idx
        idx += 1

        images = images.to(device)
        cam_map = cam.generate(images)
        cam_np = cam_map.detach().cpu().numpy().astype(np.float32)

        if prev_pid is not None and pid == prev_pid and prev_cam is not None:
            rows.append(
                {
                    "PatientNumber": pid,
                    "SlicePrev": int(prev_slice) if prev_slice is not None else None,
                    "SliceCur": slice_no,
                    "cosine": _cosine(prev_cam, cam_np),
                    "iou_topq": _iou_top_quantile(prev_cam, cam_np, q=float(args.top_quantile)),
                }
            )

        prev_pid = pid
        prev_slice = slice_no
        prev_cam = cam_np

    out_df = pd.DataFrame(rows)
    out_csv = run_dir / f"gradcam_stability_{args.split}.csv"
    out_df.to_csv(out_csv, index=False)

    def summarize(col: str) -> Dict[str, float]:
        v = out_df[col].astype(float).values if not out_df.empty else np.array([], dtype=float)
        if v.size == 0:
            return {"mean": float("nan"), "std": float("nan"), "n_pairs": 0}
        return {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if v.size > 1 else 0.0, "n_pairs": int(v.size)}

    out: Dict[str, Any] = {
        "run_dir": str(run_dir),
        "split": args.split,
        "arch": arch,
        "in_channels": int(model_cfg["in_channels"]),
        "two_point_five_d": bool(two_point_five_d),
        "stack_depth": int(stack_depth),
        "target_layer": str(args.target_layer) if args.target_layer else None,
        "top_quantile": float(args.top_quantile),
        "summary": {
            "cosine": summarize("cosine"),
            "iou_topq": summarize("iou_topq"),
        },
    }
    out_json = run_dir / f"gradcam_stability_{args.split}.json"
    out_json.write_text(json.dumps(out, indent=2))

    print(f"Wrote {out_csv} and {out_json}")


if __name__ == "__main__":
    main()

