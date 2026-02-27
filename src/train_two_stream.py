from __future__ import annotations

import argparse
import os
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
from src.data.two_stream_dataset import TwoStreamCTDataset
from src.data.transforms import build_transforms
from src.models.two_stream_model import TwoStreamModel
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train two-stream CT classifier")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--train_csv", type=str, default=None)
    parser.add_argument("--val_csv", type=str, default=None)
    parser.add_argument("--test_csv", type=str, default=None)
    return parser.parse_args()


def _collect_logits(model, loader, device):
    model.eval()
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for ct, ppc, labels in loader:
            ct = ct.to(device)
            ppc = ppc.to(device)
            labels = labels.to(device)
            logits = model(ct, ppc).squeeze(1)
            all_logits.append(logits.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels)


def _sweep_thresholds_patient(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    patient_ids: np.ndarray,
    thresholds: np.ndarray,
    agg: str,
) -> dict:
    best = {"threshold": 0.5, "f2": -1.0, "f1": 0.0, "accuracy": 0.0}
    for thr in thresholds:
        pt_true, pt_prob, _ = aggregate_by_patient(y_true, y_prob, patient_ids, agg=agg)
        metrics = compute_metrics(pt_true, pt_prob, float(thr))
        if metrics["f2"] > best["f2"]:
            best = {
                "threshold": float(thr),
                "f2": float(metrics["f2"]),
                "f1": float(metrics["f1"]),
                "accuracy": float(metrics["accuracy"]),
            }
    return best


def _set_backbone_trainable(model: TwoStreamModel, trainable: bool) -> None:
    for param in model.ct_backbone.parameters():
        param.requires_grad = trainable
    for param in model.ppc_backbone.parameters():
        param.requires_grad = trainable


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)

    if args.seed is not None:
        config["seed"] = int(args.seed)
    if args.run_name is not None:
        config["run_name"] = str(args.run_name)

    set_seed(int(config.get("seed", 42)))

    data_cfg = config["data"]
    root = Path(data_cfg["root"])
    ct_dataset_dir = root / data_cfg["ct_dataset_dir"]
    ppc_dataset_dir = root / data_cfg["ppc_dataset_dir"]
    train_csv = Path(args.train_csv) if args.train_csv else root / data_cfg["train_csv"]
    test_csv = Path(args.test_csv) if args.test_csv else root / data_cfg["test_csv"]
    label_col = data_cfg["label_col"]
    group_col = data_cfg["group_col"]
    val_ratio = float(data_cfg["val_ratio"])

    train_df = load_split_csv(train_csv)
    missing_train = None
    if data_cfg.get("filter_missing", True):
        missing_parts = []
        train_df, missing_ct = filter_missing_samples(train_df, ct_dataset_dir / "train")
        if missing_ct is not None and not missing_ct.empty:
            missing_ct["source"] = "ct"
            missing_parts.append(missing_ct)
        train_df, missing_ppc = filter_missing_samples(train_df, ppc_dataset_dir / "train")
        if missing_ppc is not None and not missing_ppc.empty:
            missing_ppc["source"] = "ppc"
            missing_parts.append(missing_ppc)
        if missing_parts:
            missing_train = pd.concat(missing_parts, ignore_index=True)

    missing_val = None
    if args.val_csv:
        val_df = load_split_csv(Path(args.val_csv))
        if data_cfg.get("filter_missing", True):
            missing_parts = []
            val_df, missing_ct = filter_missing_samples(val_df, ct_dataset_dir / "train")
            if missing_ct is not None and not missing_ct.empty:
                missing_ct["source"] = "ct"
                missing_parts.append(missing_ct)
            val_df, missing_ppc = filter_missing_samples(val_df, ppc_dataset_dir / "train")
            if missing_ppc is not None and not missing_ppc.empty:
                missing_ppc["source"] = "ppc"
                missing_parts.append(missing_ppc)
            if missing_parts:
                missing_val = pd.concat(missing_parts, ignore_index=True)
        split_frames = SplitFrames(train=train_df, val=val_df)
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
            split_frames = group_train_val_split(train_df, group_col=group_col, val_ratio=val_ratio, seed=int(config.get("seed", 42)))
    warn = warn_if_degenerate(split_frames.val, label_col)
    if warn:
        print(warn)

    test_df = load_split_csv(test_csv)
    missing_test = None
    if data_cfg.get("filter_missing", True):
        missing_parts = []
        test_root = "train" if data_cfg.get("test_use_train", False) else "test"
        test_df, missing_ct = filter_missing_samples(test_df, ct_dataset_dir / test_root)
        if missing_ct is not None and not missing_ct.empty:
            missing_ct["source"] = "ct"
            missing_parts.append(missing_ct)
        test_df, missing_ppc = filter_missing_samples(test_df, ppc_dataset_dir / test_root)
        if missing_ppc is not None and not missing_ppc.empty:
            missing_ppc["source"] = "ppc"
            missing_parts.append(missing_ppc)
        if missing_parts:
            missing_test = pd.concat(missing_parts, ignore_index=True)

    run_name = config.get("run_name", "two_stream")
    seed_tag = f"s{int(config.get('seed', 42))}"
    if args.run_name is None:
        run_name = f"{run_name}_{seed_tag}"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = Path(os.environ.get("OUTPUT_DIR", config["output"]["dir"]))
    run_dir = output_root / f"{run_name}_{timestamp}"
    ensure_dir(run_dir)

    save_yaml(config, run_dir / "config.yaml")
    if missing_train is not None and not missing_train.empty:
        missing_train.to_csv(run_dir / "missing_train.csv", index=False)
    if missing_val is not None and not missing_val.empty:
        missing_val.to_csv(run_dir / "missing_val.csv", index=False)
    if missing_test is not None and not missing_test.empty:
        missing_test.to_csv(run_dir / "missing_test.csv", index=False)
    split_frames.train.to_csv(run_dir / "train_split_used.csv", index=False)
    split_frames.val.to_csv(run_dir / "val_split.csv", index=False)
    test_df.to_csv(run_dir / "test_split_used.csv", index=False)

    tf_cfg = config["transforms"]
    data_extra = config.get("data", {})
    ct_two_point_five_d = bool(data_extra.get("ct_two_point_five_d", True))
    ct_stack_depth = int(data_extra.get("ct_stack_depth", 3 if ct_two_point_five_d else 1))
    if ct_stack_depth > 1:
        ct_two_point_five_d = True
    ct_train_tf = build_transforms(
        train=True,
        img_size=int(tf_cfg["ct_img_size"]),
        normalize=bool(tf_cfg["ct_normalize"]),
        mean=float(tf_cfg["ct_mean"]),
        std=float(tf_cfg["ct_std"]),
        rotation_deg=float(tf_cfg["rotation_deg"]),
        translate=float(tf_cfg["translate"]),
        brightness=float(tf_cfg["brightness"]),
        contrast=float(tf_cfg["contrast"]),
        horizontal_flip=bool(tf_cfg["horizontal_flip"]),
        stack_depth=ct_stack_depth,
    )
    ct_eval_tf = build_transforms(
        train=False,
        img_size=int(tf_cfg["ct_img_size"]),
        normalize=bool(tf_cfg["ct_normalize"]),
        mean=float(tf_cfg["ct_mean"]),
        std=float(tf_cfg["ct_std"]),
        rotation_deg=0,
        translate=0,
        brightness=0,
        contrast=0,
        horizontal_flip=False,
        stack_depth=ct_stack_depth,
    )
    ppc_train_tf = build_transforms(
        train=True,
        img_size=int(tf_cfg["ppc_img_size"]),
        normalize=bool(tf_cfg["ppc_normalize"]),
        mean=float(tf_cfg["ppc_mean"]),
        std=float(tf_cfg["ppc_std"]),
        rotation_deg=float(tf_cfg["rotation_deg"]),
        translate=float(tf_cfg["translate"]),
        brightness=0,
        contrast=0,
        horizontal_flip=False,
    )
    ppc_eval_tf = build_transforms(
        train=False,
        img_size=int(tf_cfg["ppc_img_size"]),
        normalize=bool(tf_cfg["ppc_normalize"]),
        mean=float(tf_cfg["ppc_mean"]),
        std=float(tf_cfg["ppc_std"]),
        rotation_deg=0,
        translate=0,
        brightness=0,
        contrast=0,
        horizontal_flip=False,
    )

    crop_head = bool(data_extra.get("crop_head", True))
    crop_margin = int(data_extra.get("crop_margin", 10))
    background_threshold = float(data_extra.get("background_threshold", 0.05))

    train_ds = TwoStreamCTDataset(
        split_frames.train,
        ct_root=ct_dataset_dir / "train",
        ppc_root=ppc_dataset_dir / "train",
        label_col=label_col,
        ct_transform=ct_train_tf,
        ppc_transform=ppc_train_tf,
        ct_two_point_five_d=ct_two_point_five_d,
        ct_stack_depth=ct_stack_depth,
        crop_head=crop_head,
        crop_margin=crop_margin,
        background_threshold=background_threshold,
    )
    val_ds = TwoStreamCTDataset(
        split_frames.val,
        ct_root=ct_dataset_dir / "train",
        ppc_root=ppc_dataset_dir / "train",
        label_col=label_col,
        ct_transform=ct_eval_tf,
        ppc_transform=ppc_eval_tf,
        ct_two_point_five_d=ct_two_point_five_d,
        ct_stack_depth=ct_stack_depth,
        crop_head=crop_head,
        crop_margin=crop_margin,
        background_threshold=background_threshold,
    )
    test_root = "train" if data_cfg.get("test_use_train", False) else "test"
    test_ds = TwoStreamCTDataset(
        test_df,
        ct_root=ct_dataset_dir / test_root,
        ppc_root=ppc_dataset_dir / test_root,
        label_col=label_col,
        ct_transform=ct_eval_tf,
        ppc_transform=ppc_eval_tf,
        ct_two_point_five_d=ct_two_point_five_d,
        ct_stack_depth=ct_stack_depth,
        crop_head=crop_head,
        crop_margin=crop_margin,
        background_threshold=background_threshold,
    )

    y = split_frames.train[label_col].values
    pos = float((y == 1).sum())
    neg = float((y == 0).sum())
    pos_weight = (neg / pos) if pos > 0 else 1.0

    loss_cfg = config.get("loss", {})
    loss_type = loss_cfg.get("type", "bce")
    loss_gamma = float(loss_cfg.get("gamma", 2.0))
    loss_gamma_pos = float(loss_cfg.get("gamma_pos", 1.0))
    loss_gamma_neg = float(loss_cfg.get("gamma_neg", 4.0))
    loss_clip = float(loss_cfg.get("clip", 0.05))
    loss_max_m = float(loss_cfg.get("max_m", 0.5))
    loss_s = float(loss_cfg.get("s", 1.0))
    loss_alpha = loss_cfg.get("alpha")
    cb_beta = loss_cfg.get("cb_beta")
    if loss_type in {"focal", "cb_focal", "asl", "cb_asl", "ldam", "cb_ldam"}:
        if loss_alpha is None and cb_beta is not None:
            loss_alpha = class_balanced_alpha(pos, neg, float(cb_beta))
        loss_alpha = float(loss_alpha) if loss_alpha is not None else None
        criterion = None
    else:
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))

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

    sampler = None
    if config.get("train", {}).get("sampler", "none") == "weighted":
        sample_weights = np.where(split_frames.train[label_col].values == 1, pos_weight, 1.0)
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=int(config["train"]["batch_size"]),
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=int(config["train"]["num_workers"]),
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(config["train"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["train"]["num_workers"]),
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(config["train"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["train"]["num_workers"]),
        pin_memory=True,
    )

    model_cfg = config["model"]
    model = TwoStreamModel(
        ct_arch=model_cfg["ct_arch"],
        ppc_arch=model_cfg["ppc_arch"],
        ct_in_channels=int(model_cfg["ct_in_channels"]),
        ppc_in_channels=int(model_cfg["ppc_in_channels"]),
        pretrained=bool(model_cfg.get("pretrained", True)),
        dropout=float(model_cfg.get("dropout", 0.2)),
        fusion=str(model_cfg.get("fusion", "concat")),
        fusion_dim=model_cfg.get("fusion_dim"),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    if criterion is not None:
        criterion.pos_weight = torch.tensor([pos_weight], device=device)
        criterion.to(device)

    train_cfg = config["train"]
    freeze_epochs = int(train_cfg.get("freeze_epochs", 0))
    freeze_lr = float(train_cfg.get("freeze_lr", train_cfg["lr"]))
    finetune_lr = float(train_cfg.get("finetune_lr", train_cfg["lr"]))

    if freeze_epochs > 0:
        _set_backbone_trainable(model, False)

    def _build_optimizer(lr: float) -> torch.optim.Optimizer:
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.AdamW(
            params,
            lr=lr,
            weight_decay=float(train_cfg["weight_decay"]),
        )

    sched_cfg = train_cfg.get("scheduler", {"type": "none"})
    sched_type = sched_cfg.get("type", "none")
    def _build_scheduler(opt: torch.optim.Optimizer, t_max: int):
        if sched_type == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t_max)
        return None

    optimizer = _build_optimizer(freeze_lr if freeze_epochs > 0 else float(train_cfg["lr"]))
    scheduler = _build_scheduler(optimizer, t_max=int(sched_cfg.get("t_max", train_cfg["epochs"])))

    use_amp = bool(train_cfg.get("amp", False)) and device.type == "cuda"
    amp_device = "cuda" if device.type == "cuda" else "cpu"
    scaler = torch.amp.GradScaler(amp_device, enabled=use_amp)

    metrics_cfg = config.get("metrics", {})
    threshold_cfg = metrics_cfg
    thresholds = np.arange(
        float(threshold_cfg["threshold_min"]),
        float(threshold_cfg["threshold_max"]) + 1e-9,
        float(threshold_cfg["threshold_step"]),
    )

    best_f2 = -1.0
    best_threshold = 0.5
    best_epoch = -1
    patience = int(config.get("train", {}).get("early_stopping_patience", 0))
    epochs_no_improve = 0
    optimize_patient = bool(metrics_cfg.get("optimize_patient", metrics_cfg.get("threshold_patient", False)))
    patient_agg_for_thr = metrics_cfg.get(
        "patient_agg_for_threshold", metrics_cfg.get("threshold_patient_agg", "max")
    )

    total_epochs = int(train_cfg["epochs"])
    for epoch in range(total_epochs):
        if freeze_epochs > 0 and epoch == freeze_epochs:
            _set_backbone_trainable(model, True)
            optimizer = _build_optimizer(finetune_lr)
            remaining = max(total_epochs - freeze_epochs, 1)
            scheduler = _build_scheduler(optimizer, t_max=int(sched_cfg.get("t_max", remaining)))
        model.train()
        epoch_loss = 0.0
        for ct, ppc, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            ct = ct.to(device)
            ppc = ppc.to(device)
            labels = labels.to(device).float()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(amp_device, enabled=use_amp):
                logits = model(ct, ppc).squeeze(1)
                logits_for_loss = logits + logit_adjust if logit_adjust is not None else logits
                if loss_type in {"focal", "cb_focal"}:
                    loss = focal_loss_with_logits(logits_for_loss, labels, gamma=loss_gamma, alpha=loss_alpha)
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
            epoch_loss += loss.item() * ct.size(0)

        epoch_loss /= max(len(train_ds), 1)
        val_logits, val_labels = _collect_logits(model, val_loader, device)
        val_probs = sigmoid(val_logits)
        if optimize_patient:
            val_patient_ids = split_frames.val["PatientNumber"].values
            best = _sweep_thresholds_patient(
                val_labels, val_probs, val_patient_ids, thresholds, agg=patient_agg_for_thr
            )
        else:
            best = sweep_thresholds(val_labels, val_probs, thresholds)
        if best["f2"] > best_f2:
            best_f2 = best["f2"]
            best_threshold = best["threshold"]
            best_epoch = epoch
            torch.save(model.state_dict(), run_dir / "best.pt")
            save_json({"threshold": best_threshold}, run_dir / "threshold.json")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if scheduler is not None:
            scheduler.step()

        print(
            f"Epoch {epoch+1} | loss={epoch_loss:.4f} | val_f2={best['f2']:.4f} | thr={best['threshold']:.2f}"
        )

        if patience > 0 and epochs_no_improve >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    model.eval()
    test_logits, test_labels = _collect_logits(model, test_loader, device)
    test_probs = sigmoid(test_logits)
    test_metrics = compute_metrics(test_labels, test_probs, best_threshold)
    test_metrics.update(compute_auc(test_labels, test_probs))
    test_metrics["brier"] = compute_brier(test_labels, test_probs)

    val_logits, val_labels = _collect_logits(model, val_loader, device)
    val_probs = sigmoid(val_logits)
    val_metrics = compute_metrics(val_labels, val_probs, best_threshold)
    val_metrics.update(compute_auc(val_labels, val_probs))
    val_metrics["brier"] = compute_brier(val_labels, val_probs)

    patient_metrics = {"val": {}, "test": {}}
    patient_cfg = metrics_cfg.get("patient_agg", ["max", "mean"])
    val_patient_ids = split_frames.val["PatientNumber"].values
    test_patient_ids = test_df["PatientNumber"].values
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
        "val": val_metrics,
        "test": test_metrics,
        "patient_level": patient_metrics,
    }
    save_json(metrics, run_dir / "metrics.json")

    # Save predictions for ensembling
    val_pred = split_frames.val[["PatientNumber", "SliceNumber", label_col]].copy()
    val_pred["logit"] = val_logits
    val_pred["prob"] = val_probs
    val_pred["pred"] = (val_probs >= best_threshold).astype(int)
    val_pred.to_csv(run_dir / "predictions_val.csv", index=False)

    test_pred = test_df[["PatientNumber", "SliceNumber", label_col]].copy()
    test_pred["logit"] = test_logits
    test_pred["prob"] = test_probs
    test_pred["pred"] = (test_probs >= best_threshold).astype(int)
    test_pred.to_csv(run_dir / "predictions_test.csv", index=False)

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
