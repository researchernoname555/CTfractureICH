from __future__ import annotations

import argparse
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from src.data.csv_index import (
    SplitFrames,
    filter_missing_samples,
    group_train_val_split,
    group_train_val_split_stratified,
    load_split_csv,
    warn_if_degenerate,
)
from src.data.dataset import CTSliceDataset
from src.data.multichannel_dataset import MultiChannelCTDataset
from src.data.transforms import build_transforms
from src.models.simple_cnn import SimpleCNN
from src.models.torchvision_models import build_torchvision_model
from src.utils.io import ensure_dir, load_yaml, save_json, save_yaml
from src.utils.losses import (
    class_balanced_alpha,
    focal_loss_with_logits,
    asymmetric_loss_with_logits,
    ldam_margins,
    ldam_loss_with_logits,
)
from src.utils.metrics import (
    aggregate_by_patient,
    compute_auc,
    compute_brier,
    compute_metrics,
    sigmoid,
    sweep_thresholds,
)
from src.utils.seed import set_seed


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
    parser = argparse.ArgumentParser(description="Train CT slice classifier")
    parser.add_argument("--config", type=str, required=True, help="Path to config yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--val_ratio", type=float, default=None)
    parser.add_argument("--train_csv", type=str, default=None)
    parser.add_argument("--val_csv", type=str, default=None)
    parser.add_argument("--test_csv", type=str, default=None)
    return parser.parse_args()


def _resolve_csv_path(path_str: str, root: Path) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    if path.exists():
        return path
    return root / path


def _collect_logits(model, loader, device):
    model.eval()
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            # Handle both standard (image, label) and multi-channel (image, label, ct_image) formats
            if len(batch) == 3:
                images, labels, _ = batch  # Multi-channel dataset returns ct_image for viz
            else:
                images, labels = batch
            images = images.to(device)
            labels = labels.to(device).float()
            logits = model(images).squeeze(1)
            all_logits.append(logits.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels)


def _save_predictions_csv(
    out_path: Path,
    split_df: "pd.DataFrame",
    label_col: str,
    logits: np.ndarray,
    probs: np.ndarray,
) -> None:
    cols = []
    for c in ["PatientNumber", "SliceNumber"]:
        if c in split_df.columns:
            cols.append(c)
    cols.append(label_col)
    pred_df = split_df[cols].copy()
    pred_df = pred_df.rename(columns={label_col: "label"})
    pred_df["logit"] = logits.astype(np.float32)
    pred_df["prob"] = probs.astype(np.float32)
    pred_df.to_csv(out_path, index=False)


def _snapshot_state_dict_cpu(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    # Keep an immutable in-memory snapshot so evaluation can continue even if disk writes are flaky.
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _safe_torch_save(
    obj: object,
    out_path: Path,
    *,
    retries: int = 3,
    retry_sleep_s: float = 0.5,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        tmp_path = out_path.parent / f".{out_path.name}.tmp.{os.getpid()}.{attempt}"
        try:
            torch.save(obj, tmp_path)
            os.replace(tmp_path, out_path)
            return
        except Exception as exc_default:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            try:
                # Fallback for environments where zipfile writer intermittently fails.
                torch.save(obj, tmp_path, _use_new_zipfile_serialization=False)
                os.replace(tmp_path, out_path)
                return
            except Exception as exc_legacy:
                try:
                    if tmp_path.exists():
                        tmp_path.unlink()
                except OSError:
                    pass
                last_error = RuntimeError(
                    f"default save failed ({exc_default}); "
                    f"legacy save failed ({exc_legacy})"
                )
        if attempt < retries:
            time.sleep(retry_sleep_s * attempt)

    if last_error is None:
        raise RuntimeError(f"failed to save {out_path}")
    raise RuntimeError(f"failed to save {out_path}: {last_error}") from last_error


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)

    if args.seed is not None:
        config["seed"] = int(args.seed)
    if args.run_name is not None:
        config["run_name"] = str(args.run_name)
    if args.val_ratio is not None:
        config.setdefault("data", {})
        config["data"]["val_ratio"] = float(args.val_ratio)
    if args.train_csv is not None:
        config.setdefault("data", {})
        config["data"]["train_csv"] = args.train_csv
    if args.test_csv is not None:
        config.setdefault("data", {})
        config["data"]["test_csv"] = args.test_csv

    set_seed(int(config.get("seed", 42)))

    root = Path(config["data"]["root"])
    data_cfg = config.get("data", {})
    use_multichannel = bool(data_cfg.get("use_multichannel", False))
    if use_multichannel and "dataset_dir" not in data_cfg:
        dataset_dir = root / data_cfg["ct_dataset_dir"]
    else:
        dataset_dir = root / data_cfg["dataset_dir"]
    train_csv = _resolve_csv_path(config["data"]["train_csv"], root)
    test_csv = _resolve_csv_path(config["data"]["test_csv"], root)
    label_col = data_cfg["label_col"]
    group_col = data_cfg["group_col"]
    val_ratio = float(data_cfg["val_ratio"])

    train_df = load_split_csv(train_csv)
    missing_train = None
    if data_cfg.get("filter_missing", True):
        train_df, missing_train = filter_missing_samples(train_df, dataset_dir / "train")
    if args.val_csv is not None:
        val_df = load_split_csv(_resolve_csv_path(args.val_csv, root))
        missing_val = None
        if data_cfg.get("filter_missing", True):
            val_df, missing_val = filter_missing_samples(val_df, dataset_dir / "train")
        split_frames = SplitFrames(train=train_df.reset_index(drop=True), val=val_df.reset_index(drop=True))
    else:
        if data_cfg.get("val_split_stratified", False):
            split_frames = group_train_val_split_stratified(
                train_df,
                group_col=group_col,
                label_col=label_col,
                val_ratio=val_ratio,
                seed=int(config.get("seed", 42)),
                min_pos=int(data_cfg.get("val_min_pos", 1)),
                min_neg=int(data_cfg.get("val_min_neg", 1)),
                max_tries=int(data_cfg.get("val_max_tries", 200)),
            )
        else:
            split_frames = group_train_val_split(
                train_df, group_col=group_col, val_ratio=val_ratio, seed=int(config.get("seed", 42))
            )
        warn = warn_if_degenerate(split_frames.val, label_col)
        if warn:
            print(warn)

    test_df = load_split_csv(test_csv)
    missing_test = None
    if data_cfg.get("filter_missing", True):
        test_root = dataset_dir / ("train" if data_cfg.get("test_use_train", False) else "test")
        test_df, missing_test = filter_missing_samples(test_df, test_root)

    run_name = config.get("run_name", "run")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = Path(os.environ.get("OUTPUT_DIR", config["output"]["dir"]))
    run_dir = output_root / f"{run_name}_{timestamp}"
    ensure_dir(run_dir)

    save_yaml(config, run_dir / "config.yaml")
    if missing_train is not None and not missing_train.empty:
        missing_train.to_csv(run_dir / "missing_train.csv", index=False)
    if 'missing_val' in locals() and missing_val is not None and not missing_val.empty:
        missing_val.to_csv(run_dir / "missing_val.csv", index=False)
    if missing_test is not None and not missing_test.empty:
        missing_test.to_csv(run_dir / "missing_test.csv", index=False)
    split_frames.train.to_csv(run_dir / "train_split_used.csv", index=False)
    split_frames.val.to_csv(run_dir / "val_split.csv", index=False)
    test_df.to_csv(run_dir / "test_split_used.csv", index=False)

    tf_cfg = config["transforms"]
    two_point_five_d = bool(data_cfg.get("two_point_five_d", False))
    stack_depth = int(data_cfg.get("stack_depth", 3 if two_point_five_d else 1))
    if stack_depth > 1:
        two_point_five_d = True
    # New augmentation defaults tuned for CT fracture classification.
    # They can be overridden per-config under `transforms`.
    default_scale_jitter = 0.05
    default_gamma_jitter = 0.10
    default_blur_prob = 0.15
    default_blur_sigma_min = 0.1
    default_blur_sigma_max = 0.6
    default_noise_prob = 0.0 if use_multichannel else 0.25
    default_noise_std = 0.0 if use_multichannel else 0.01
    default_neighbor_dropout = 0.10 if stack_depth > 1 else 0.0
    tf_cfg.setdefault("scale_jitter", default_scale_jitter)
    tf_cfg.setdefault("gamma_jitter", default_gamma_jitter)
    tf_cfg.setdefault("blur_prob", default_blur_prob)
    tf_cfg.setdefault("blur_sigma_min", default_blur_sigma_min)
    tf_cfg.setdefault("blur_sigma_max", default_blur_sigma_max)
    tf_cfg.setdefault("noise_prob", default_noise_prob)
    tf_cfg.setdefault("noise_std", default_noise_std)
    tf_cfg.setdefault("neighbor_dropout_prob", default_neighbor_dropout)
    # Re-save config so the run artifact captures the resolved augmentation values.
    save_yaml(config, run_dir / "config.yaml")
    tf_stack_depth = None if use_multichannel else stack_depth
    train_tf = build_transforms(
        train=True,
        img_size=int(tf_cfg["img_size"]),
        normalize=bool(tf_cfg["normalize"]),
        mean=float(tf_cfg["mean"]),
        std=float(tf_cfg["std"]),
        rotation_deg=float(tf_cfg["rotation_deg"]),
        translate=float(tf_cfg["translate"]),
        brightness=float(tf_cfg["brightness"]),
        contrast=float(tf_cfg["contrast"]),
        horizontal_flip=bool(tf_cfg["horizontal_flip"]),
        scale_jitter=float(tf_cfg.get("scale_jitter", default_scale_jitter)),
        gamma_jitter=float(tf_cfg.get("gamma_jitter", default_gamma_jitter)),
        blur_prob=float(tf_cfg.get("blur_prob", default_blur_prob)),
        blur_sigma_min=float(tf_cfg.get("blur_sigma_min", default_blur_sigma_min)),
        blur_sigma_max=float(tf_cfg.get("blur_sigma_max", default_blur_sigma_max)),
        noise_prob=float(tf_cfg.get("noise_prob", default_noise_prob)),
        noise_std=float(tf_cfg.get("noise_std", default_noise_std)),
        neighbor_dropout_prob=float(tf_cfg.get("neighbor_dropout_prob", default_neighbor_dropout)),
        stack_depth=tf_stack_depth,
    )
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
        scale_jitter=0.0,
        gamma_jitter=0.0,
        blur_prob=0.0,
        blur_sigma_min=0.1,
        blur_sigma_max=0.6,
        noise_prob=0.0,
        noise_std=0.0,
        neighbor_dropout_prob=0.0,
        stack_depth=tf_stack_depth,
    )

    model_cfg = config["model"]
    model = build_model(
        arch=model_cfg["arch"],
        in_channels=int(model_cfg["in_channels"]),
        pretrained=bool(model_cfg.get("pretrained", False)),
    )

    crop_head = bool(data_cfg.get("crop_head", False))
    crop_margin = int(data_cfg.get("crop_margin", 10))
    background_threshold = float(data_cfg.get("background_threshold", 0.05))

    # Check if using multi-channel mode (CT + bleeding mask)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    if use_multichannel:
        # Multi-channel mode: Load CT + bleeding mask as separate channels
        ct_dataset_dir = root / data_cfg["ct_dataset_dir"]
        bleeding_dataset_dir = root / data_cfg["bleeding_dataset_dir"]

        print(f"\n🔬 Multi-Channel Mode Enabled:")
        print(f"   CT images from: {data_cfg['ct_dataset_dir']}")
        print(f"   Bleeding masks from: {data_cfg['bleeding_dataset_dir']}")
        print(f"   Input channels: {model_cfg['in_channels']}")
        print(f"   2.5D mode: {two_point_five_d}\n")

        train_ds = MultiChannelCTDataset(
            df=split_frames.train,
            ct_root=ct_dataset_dir / "train",
            bleeding_root=bleeding_dataset_dir / "train",
            label_col=label_col,
            transform=train_tf,
            input_channels=int(model_cfg["in_channels"]),
            two_point_five_d=two_point_five_d,
            crop_head=crop_head,
            crop_margin=crop_margin,
            background_threshold=background_threshold,
        )
        val_ds = MultiChannelCTDataset(
            df=split_frames.val,
            ct_root=ct_dataset_dir / "train",
            bleeding_root=bleeding_dataset_dir / "train",
            label_col=label_col,
            transform=eval_tf,
            input_channels=int(model_cfg["in_channels"]),
            two_point_five_d=two_point_five_d,
            crop_head=crop_head,
            crop_margin=crop_margin,
            background_threshold=background_threshold,
        )
        test_ds = MultiChannelCTDataset(
            df=test_df,
            ct_root=ct_dataset_dir / ("train" if data_cfg.get("test_use_train", False) else "test"),
            bleeding_root=bleeding_dataset_dir / ("train" if data_cfg.get("test_use_train", False) else "test"),
            label_col=label_col,
            transform=eval_tf,
            input_channels=int(model_cfg["in_channels"]),
            two_point_five_d=two_point_five_d,
            crop_head=crop_head,
            crop_margin=crop_margin,
            background_threshold=background_threshold,
        )
    else:
        # Standard single-channel mode
        train_ds = CTSliceDataset(
            split_frames.train,
            image_root=dataset_dir / "train",
            label_col=label_col,
            transform=train_tf,
            input_channels=int(model_cfg["in_channels"]),
            two_point_five_d=two_point_five_d,
            stack_depth=stack_depth,
            crop_head=crop_head,
            crop_margin=crop_margin,
            background_threshold=background_threshold,
        )
        val_ds = CTSliceDataset(
            split_frames.val,
            image_root=dataset_dir / "train",
            label_col=label_col,
            transform=eval_tf,
            input_channels=int(model_cfg["in_channels"]),
            two_point_five_d=two_point_five_d,
            stack_depth=stack_depth,
            crop_head=crop_head,
            crop_margin=crop_margin,
            background_threshold=background_threshold,
        )
        test_ds = CTSliceDataset(
            test_df,
            image_root=dataset_dir / ("train" if data_cfg.get("test_use_train", False) else "test"),
            label_col=label_col,
            transform=eval_tf,
            input_channels=int(model_cfg["in_channels"]),
            two_point_five_d=two_point_five_d,
            stack_depth=stack_depth,
            crop_head=crop_head,
            crop_margin=crop_margin,
            background_threshold=background_threshold,
        )

    sampler = None
    sampler_cfg = config.get("train", {}).get("sampler", "none")
    if sampler_cfg == "weighted":
        labels = split_frames.train[label_col].values.astype(np.float32)
        pos = labels.sum()
        neg = len(labels) - pos
        pos_weight = (neg / pos) if pos > 0 else 1.0
        sample_weights = np.where(labels > 0, pos_weight, 1.0).astype(np.float32)
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=int(config["train"]["batch_size"]),
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=(
            int(os.environ["NUM_WORKERS_OVERRIDE"])
            if os.environ.get("NUM_WORKERS_OVERRIDE", "") != ""
            else int(config["train"]["num_workers"])
        ),
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(config["train"]["batch_size"]),
        shuffle=False,
        num_workers=(
            int(os.environ["NUM_WORKERS_OVERRIDE"])
            if os.environ.get("NUM_WORKERS_OVERRIDE", "") != ""
            else int(config["train"]["num_workers"])
        ),
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(config["train"]["batch_size"]),
        shuffle=False,
        num_workers=(
            int(os.environ["NUM_WORKERS_OVERRIDE"])
            if os.environ.get("NUM_WORKERS_OVERRIDE", "") != ""
            else int(config["train"]["num_workers"])
        ),
        pin_memory=True,
    )

    labels = split_frames.train[label_col].values.astype(np.float32)
    pos = labels.sum()
    neg = len(labels) - pos
    pos_weight = (neg / pos) if pos > 0 else 1.0

    loss_cfg = config.get("loss", {"type": "bce"})
    loss_type = loss_cfg.get("type", "bce")
    loss_gamma = float(loss_cfg.get("gamma", 2.0))
    loss_gamma_pos = float(loss_cfg.get("gamma_pos", 1.0))
    loss_gamma_neg = float(loss_cfg.get("gamma_neg", 4.0))
    loss_clip = float(loss_cfg.get("clip", 0.05))
    loss_max_m = float(loss_cfg.get("max_m", 0.5))
    loss_s = float(loss_cfg.get("s", 1.0))
    loss_alpha = loss_cfg.get("alpha")
    cb_beta = loss_cfg.get("cb_beta")
    if cb_beta is None:
        cb_beta = loss_cfg.get("class_balanced_beta")
    if loss_type in {"focal", "cb_focal", "asl", "cb_asl", "ldam", "cb_ldam"}:
        if loss_alpha is None and cb_beta is not None:
            loss_alpha = class_balanced_alpha(pos, neg, float(cb_beta))
        loss_alpha = float(loss_alpha) if loss_alpha is not None else None
        criterion = None
    else:
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))

    ldam_m_pos = 0.0
    ldam_m_neg = 0.0
    if loss_type in {"ldam", "cb_ldam"}:
        ldam_m_pos, ldam_m_neg = ldam_margins(pos, neg, loss_max_m)

    logit_adjust = None
    if loss_cfg.get("logit_adjustment", False):
        prior = pos / max(pos + neg, 1.0)
        prior = min(max(prior, 1e-6), 1 - 1e-6)
        tau = float(loss_cfg.get("logit_adjustment_tau", 1.0))
        logit_adjust = tau * float(np.log(prior / (1 - prior)))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["train"]["lr"]),
        weight_decay=float(config["train"]["weight_decay"]),
    )

    scheduler = None
    sched_cfg = config.get("train", {}).get("scheduler", {"type": "none"})
    sched_type = sched_cfg.get("type", "none")
    if sched_type == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(sched_cfg.get("step_size", 5)),
            gamma=float(sched_cfg.get("gamma", 0.5)),
        )
    elif sched_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(sched_cfg.get("t_max", config["train"]["epochs"])),
        )
    elif sched_type == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            patience=int(sched_cfg.get("patience", 3)),
            factor=float(sched_cfg.get("factor", 0.5)),
        )

    use_amp = bool(config["train"].get("amp", False)) and device.type == "cuda"
    amp_device = "cuda" if device.type == "cuda" else "cpu"
    scaler = torch.amp.GradScaler(amp_device, enabled=use_amp)

    threshold_cfg = config["metrics"]
    thresholds = np.arange(
        float(threshold_cfg["threshold_min"]),
        float(threshold_cfg["threshold_max"]) + 1e-9,
        float(threshold_cfg["threshold_step"]),
    )
    threshold_patient = bool(threshold_cfg.get("threshold_patient", False))
    threshold_patient_agg = str(threshold_cfg.get("threshold_patient_agg", "max"))

    best_f2 = -1.0
    best_threshold = 0.5
    best_epoch = -1
    best_state_dict_cpu: dict[str, torch.Tensor] | None = None
    patience = int(config.get("train", {}).get("early_stopping_patience", 0))
    epochs_no_improve = 0
    history = []

    for epoch in range(int(config["train"]["epochs"])):
        model.train()
        epoch_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            # Handle both standard (image, label) and multi-channel (image, label, ct_image) formats
            if len(batch) == 3:
                images, labels, _ = batch  # Multi-channel dataset returns ct_image for viz
            else:
                images, labels = batch
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(amp_device, enabled=use_amp):
                logits = model(images).squeeze(1)
                logits_for_loss = logits + logit_adjust if logit_adjust is not None else logits
                if loss_type in {"focal", "cb_focal"}:
                    loss = focal_loss_with_logits(
                        logits_for_loss,
                        labels,
                        gamma=loss_gamma,
                        alpha=loss_alpha,
                    )
                elif loss_type in {"asl", "cb_asl"}:
                    loss = asymmetric_loss_with_logits(
                        logits_for_loss,
                        labels,
                        gamma_pos=loss_gamma_pos,
                        gamma_neg=loss_gamma_neg,
                        clip=loss_clip,
                        alpha=loss_alpha,
                    )
                elif loss_type in {"ldam", "cb_ldam"}:
                    loss = ldam_loss_with_logits(
                        logits_for_loss,
                        labels,
                        m_pos=ldam_m_pos,
                        m_neg=ldam_m_neg,
                        s=loss_s,
                        alpha=loss_alpha,
                    )
                else:
                    loss = criterion(logits_for_loss, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item() * images.size(0)

        epoch_loss /= max(len(train_ds), 1)
        val_logits, val_labels = _collect_logits(model, val_loader, device)
        val_probs = sigmoid(val_logits)
        if threshold_patient:
            val_patient_ids = split_frames.val["PatientNumber"].values
            pt_true, pt_prob, _ = aggregate_by_patient(
                val_labels, val_probs, val_patient_ids, agg=threshold_patient_agg
            )
            best = sweep_thresholds(pt_true, pt_prob, thresholds)
            metrics_at_best = compute_metrics(pt_true, pt_prob, best["threshold"])
            aucs = compute_auc(pt_true, pt_prob)
        else:
            best = sweep_thresholds(val_labels, val_probs, thresholds)
            metrics_at_best = compute_metrics(val_labels, val_probs, best["threshold"])
            aucs = compute_auc(val_labels, val_probs)
        metrics_at_best["brier"] = compute_brier(val_labels, val_probs)
        metrics_at_best.update(aucs)

        print(
            f"Epoch {epoch+1} | loss={epoch_loss:.4f} | "
            f"val_f2={metrics_at_best['f2']:.4f} | "
            f"thr={best['threshold']:.2f}"
        )

        history.append(
            {
                "epoch": epoch + 1,
                "loss": epoch_loss,
                "val_f2": metrics_at_best["f2"],
                "val_f1": metrics_at_best["f1"],
                "val_accuracy": metrics_at_best["accuracy"],
                "threshold": best["threshold"],
            }
        )

        if metrics_at_best["f2"] > best_f2:
            best_f2 = metrics_at_best["f2"]
            best_threshold = best["threshold"]
            best_epoch = epoch + 1
            best_state_dict_cpu = _snapshot_state_dict_cpu(model)
            try:
                _safe_torch_save(best_state_dict_cpu, run_dir / "best.pt")
            except Exception as exc:
                print(
                    f"WARNING: failed to save best.pt at epoch {epoch+1} ({exc}); "
                    "continuing with in-memory checkpoint"
                )
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if scheduler is not None:
            if sched_type == "plateau":
                scheduler.step(metrics_at_best["f2"])
            else:
                scheduler.step()

        if patience > 0 and epochs_no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch+1}.")
            break

    # Evaluate test using best model.
    if best_state_dict_cpu is not None:
        model.load_state_dict(best_state_dict_cpu)
    else:
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))

    # Ensure best checkpoint artifact exists for downstream tooling.
    if best_state_dict_cpu is not None and not (run_dir / "best.pt").exists():
        try:
            _safe_torch_save(best_state_dict_cpu, run_dir / "best.pt")
        except Exception as exc:
            print(f"WARNING: failed to persist best.pt after training ({exc})")

    save_model_weights_pt = (
        str(os.environ.get("SAVE_MODEL_WEIGHTS_PT", "0")).strip().lower() in {"1", "true", "yes", "on"}
    )
    if save_model_weights_pt:
        try:
            # Optional artifact: disabled by default to reduce quota usage.
            _safe_torch_save(model.state_dict(), run_dir / "model_weights.pt")
        except Exception as exc:
            print(f"WARNING: failed to save model_weights.pt ({exc})")
    test_logits, test_labels = _collect_logits(model, test_loader, device)
    test_probs = sigmoid(test_logits)
    test_metrics = compute_metrics(test_labels, test_probs, best_threshold)
    test_metrics["brier"] = compute_brier(test_labels, test_probs)
    test_metrics.update(compute_auc(test_labels, test_probs))

    val_logits, val_labels = _collect_logits(model, val_loader, device)
    val_probs = sigmoid(val_logits)
    val_metrics = compute_metrics(val_labels, val_probs, best_threshold)
    val_metrics["brier"] = compute_brier(val_labels, val_probs)
    val_metrics.update(compute_auc(val_labels, val_probs))

    patient_metrics = {}
    patient_cfg = config.get("metrics", {}).get("patient_agg", ["max", "mean"])
    val_patient_ids = split_frames.val["PatientNumber"].values
    test_patient_ids = test_df["PatientNumber"].values
    patient_metrics["val"] = {}
    patient_metrics["test"] = {}
    for agg in patient_cfg:
        pt_true, pt_prob, _ = aggregate_by_patient(val_labels, val_probs, val_patient_ids, agg=agg)
        patient_metrics["val"][agg] = compute_metrics(pt_true, pt_prob, best_threshold)
        patient_metrics["val"][agg].update(compute_auc(pt_true, pt_prob))
        patient_metrics["val"][agg]["brier"] = compute_brier(pt_true, pt_prob)
        pt_true, pt_prob, _ = aggregate_by_patient(test_labels, test_probs, test_patient_ids, agg=agg)
        patient_metrics["test"][agg] = compute_metrics(pt_true, pt_prob, best_threshold)
        patient_metrics["test"][agg].update(compute_auc(pt_true, pt_prob))
        patient_metrics["test"][agg]["brier"] = compute_brier(pt_true, pt_prob)

    metrics = {
        "best_epoch": best_epoch,
        "best_threshold": best_threshold,
        "class_balance": {"pos": int(pos), "neg": int(neg), "pos_weight": float(pos_weight)},
        "val": val_metrics,
        "test": test_metrics,
        "patient_level": patient_metrics,
    }
    save_json(metrics, run_dir / "metrics.json")
    save_json({"threshold": best_threshold}, run_dir / "threshold.json")
    save_json(history, run_dir / "history.json")

    # Save per-slice predictions to enable scan-level/bootstrapped evaluation without rerunning inference.
    _save_predictions_csv(run_dir / "predictions_val.csv", split_frames.val, label_col, val_logits, val_probs)
    _save_predictions_csv(run_dir / "predictions_test.csv", test_df, label_col, test_logits, test_probs)

    print("Training complete.")
    print(f"Best epoch: {best_epoch}")
    print(f"Best threshold: {best_threshold}")
    print(
        "Test metrics: "
        f"F2={test_metrics['f2']:.4f} | "
        f"Recall={test_metrics['recall']:.4f} | "
        f"PR-AUC={test_metrics.get('pr_auc', float('nan')):.4f} | "
        f"ROC-AUC={test_metrics.get('roc_auc', float('nan')):.4f}"
    )


if __name__ == "__main__":
    main()
