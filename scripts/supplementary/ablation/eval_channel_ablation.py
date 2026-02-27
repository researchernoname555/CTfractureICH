from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from src.data.dataset import CTSliceDataset
from src.data.multichannel_dataset import MultiChannelCTDataset
from src.data.transforms import build_transforms
from src.train import build_model
from src.utils.io import load_yaml
from src.utils.metrics import compute_auc, compute_metrics, sigmoid


def _device_from_arg(value: str) -> torch.device:
    v = value.lower()
    if v == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if v in {"cuda", "cpu"}:
        return torch.device(v)
    raise ValueError("--device must be one of: auto, cuda, cpu")


def _load_threshold(run_dir: Path, override: float | None) -> float:
    if override is not None:
        return float(override)
    thr_path = run_dir / "threshold.json"
    if thr_path.exists():
        return float(json.loads(thr_path.read_text())["threshold"])
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        return float(json.loads(metrics_path.read_text())["best_threshold"])
    raise FileNotFoundError("No threshold found (threshold.json or metrics.json). Use --threshold.")


def _apply_zero_color(x: torch.Tensor, color: str) -> torch.Tensor:
    color = color.lower()
    if color not in {"r", "g", "b"}:
        raise ValueError("--zero_color must be one of: r, g, b")
    if x.ndim != 4:
        raise ValueError("Expected input tensor [B,C,H,W]")
    c = x.shape[1]
    if c < 3 or c % 3 != 0:
        raise ValueError(f"zero_color expects C to be a multiple of 3 (got C={c})")
    idx = {"r": 0, "g": 1, "b": 2}[color]
    x = x.clone()
    x[:, idx::3, :, :] = 0
    return x


def _apply_zero_channels(x: torch.Tensor, channels: List[int]) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError("Expected input tensor [B,C,H,W]")
    x = x.clone()
    c = x.shape[1]
    for ch in channels:
        if ch < 0 or ch >= c:
            raise ValueError(f"Channel index out of range: {ch} (C={c})")
        x[:, ch, :, :] = 0
    return x


def _infer(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    ablation: Tuple[str, object] | None,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            if len(batch) == 3:
                images, labels, _ = batch
            else:
                images, labels = batch
            images = images.to(device)
            labels = labels.to(device).float()
            if ablation is not None:
                kind, arg = ablation
                if kind == "zero_color":
                    images = _apply_zero_color(images, str(arg))
                elif kind == "zero_channels":
                    images = _apply_zero_channels(images, list(arg))
                else:
                    raise ValueError(f"Unknown ablation kind: {kind}")
            logits = model(images).squeeze(1)
            all_logits.append(logits.detach().cpu().numpy())
            all_labels.append(labels.detach().cpu().numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels)


def _metrics(y: np.ndarray, p: np.ndarray, thr: float) -> Dict[str, float]:
    m = compute_metrics(y, p, float(thr))
    m.update(compute_auc(y, p))
    # Only keep float-ish keys for JSON readability.
    return {k: float(v) for k, v in m.items() if isinstance(v, (int, float, np.floating))}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate test-time channel ablation (e.g., zero hemorrhage channel).")
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--split", type=str, choices=["val", "test"], default="test")
    parser.add_argument("--device", type=str, default="auto", help="auto|cuda|cpu")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--zero_color", type=str, default=None, help="r|g|b (expects C multiple of 3)")
    parser.add_argument("--zero_channels", type=str, default=None, help="Comma-separated channel indices, e.g. 0,3,6")
    args = parser.parse_args()

    if (args.zero_color is None) == (args.zero_channels is None):
        raise ValueError("Provide exactly one of --zero_color or --zero_channels")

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

    thr = _load_threshold(run_dir, args.threshold)

    split_csv = run_dir / ("val_split.csv" if args.split == "val" else "test_split_used.csv")
    if not split_csv.exists():
        raise FileNotFoundError(split_csv)
    split_df = pd.read_csv(split_csv)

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

    base_logits, base_labels = _infer(model, loader, device, ablation=None)
    base_probs = sigmoid(base_logits)

    ablation: Tuple[str, object]
    ablation_name: str
    if args.zero_color is not None:
        ablation = ("zero_color", args.zero_color)
        ablation_name = f"zero_color_{args.zero_color.lower()}"
    else:
        channels = [int(x.strip()) for x in str(args.zero_channels).split(",") if x.strip() != ""]
        ablation = ("zero_channels", channels)
        ablation_name = "zero_channels_" + "_".join(str(c) for c in channels)

    abl_logits, abl_labels = _infer(model, loader, device, ablation=ablation)
    abl_probs = sigmoid(abl_logits)

    # Sanity: labels should match exactly.
    if not np.allclose(base_labels, abl_labels):
        raise RuntimeError("Label mismatch between baseline and ablation inference; check loader ordering.")

    y = base_labels.astype(float)
    m_base = _metrics(y, base_probs.astype(float), thr)
    m_abl = _metrics(y, abl_probs.astype(float), thr)
    delta = {k: float(m_abl.get(k, float("nan")) - m_base.get(k, float("nan"))) for k in m_base.keys()}

    out = {
        "run_dir": str(run_dir),
        "split": args.split,
        "arch": arch,
        "in_channels": int(model_cfg["in_channels"]),
        "two_point_five_d": bool(two_point_five_d),
        "stack_depth": int(stack_depth),
        "threshold": float(thr),
        "ablation": {"name": ablation_name, "args": ablation[1]},
        "baseline": m_base,
        "ablated": m_abl,
        "delta": delta,
    }

    out_json = run_dir / f"channel_ablation_{args.split}_{ablation_name}.json"
    out_json.write_text(json.dumps(out, indent=2))

    print(f"Wrote {out_json}")
    print(
        f"Baseline: F2={m_base['f2']:.4f} | Sens={m_base['recall']:.4f} | Spec={m_base['specificity']:.4f}"
    )
    print(
        f"Ablated ({ablation_name}): F2={m_abl['f2']:.4f} | Sens={m_abl['recall']:.4f} | Spec={m_abl['specificity']:.4f}"
    )
    print(f"Delta: dF2={delta['f2']:+.4f} | dSens={delta['recall']:+.4f} | dSpec={delta['specificity']:+.4f}")


if __name__ == "__main__":
    main()

