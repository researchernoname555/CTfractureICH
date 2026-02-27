from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.data.csv_index import filter_missing_samples
from src.data.two_stream_dataset import TwoStreamCTDataset
from src.data.transforms import build_transforms
from src.gradcam import GradCAM
from src.models.two_stream_model import TwoStreamModel
from src.utils.io import load_yaml
from src.utils.metrics import sigmoid
from src.utils.visualize import overlay_heatmap_on_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Two-stream inference + GradCAM")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--split", type=str, choices=["train", "val", "test"], required=True)
    parser.add_argument("--save_gradcam", action="store_true")
    parser.add_argument("--save_overlay", action="store_true")
    return parser.parse_args()


class CTOnlyWrapper(torch.nn.Module):
    def __init__(self, model: TwoStreamModel, ppc_template: torch.Tensor) -> None:
        super().__init__()
        self.model = model
        self.ppc_template = ppc_template

    def forward(self, ct: torch.Tensor) -> torch.Tensor:
        ppc = self.ppc_template.expand(ct.size(0), -1, ct.size(2), ct.size(3))
        return self.model(ct, ppc)


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)

    data_cfg = config["data"]
    root = Path(data_cfg["root"])
    ct_dataset_dir = root / data_cfg["ct_dataset_dir"]
    ppc_dataset_dir = root / data_cfg["ppc_dataset_dir"]
    ct_two_point_five_d = bool(data_cfg.get("ct_two_point_five_d", True))
    ct_stack_depth = int(data_cfg.get("ct_stack_depth", 3 if ct_two_point_five_d else 1))
    if ct_stack_depth > 1:
        ct_two_point_five_d = True

    tf_cfg = config["transforms"]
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
    crop_head = bool(data_cfg.get("crop_head", True))
    crop_margin = int(data_cfg.get("crop_margin", 10))
    background_threshold = float(data_cfg.get("background_threshold", 0.05))

    run_dir = Path(args.weights).parent
    if args.split == "test":
        df_path = run_dir / "test_split_used.csv"
        test_root = "train" if data_cfg.get("test_use_train", False) else "test"
        ct_root = ct_dataset_dir / test_root
        ppc_root = ppc_dataset_dir / test_root
    elif args.split == "val":
        df_path = run_dir / "val_split.csv"
        ct_root = ct_dataset_dir / "train"
        ppc_root = ppc_dataset_dir / "train"
    else:
        df_path = run_dir / "train_split_used.csv"
        ct_root = ct_dataset_dir / "train"
        ppc_root = ppc_dataset_dir / "train"

    df = pd.read_csv(df_path)
    if data_cfg.get("filter_missing", True):
        df, _ = filter_missing_samples(df, ct_root)

    dataset = TwoStreamCTDataset(
        df,
        ct_root=ct_root,
        ppc_root=ppc_root,
        label_col=data_cfg["label_col"],
        ct_transform=ct_eval_tf,
        ppc_transform=ppc_eval_tf,
        ct_two_point_five_d=ct_two_point_five_d,
        ct_stack_depth=ct_stack_depth,
        crop_head=crop_head,
        crop_margin=crop_margin,
        background_threshold=background_threshold,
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
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.to(device)
    model.eval()

    gradcam = None
    if args.save_gradcam:
        dummy_ppc = torch.zeros(1, int(model_cfg["ppc_in_channels"]), int(tf_cfg["ppc_img_size"]), int(tf_cfg["ppc_img_size"]), device=device)
        wrapper = CTOnlyWrapper(model, dummy_ppc)
        gradcam = GradCAM(wrapper, model.ct_target_layer)

    output_root = Path(config["output"]["dir"])
    results = []
    for _, row in df.iterrows():
        patient = int(row["PatientNumber"])
        slice_number = int(row["SliceNumber"])
        ct_tensor, ppc_tensor, ct_center, ct_center_full, bbox = dataset.build_inputs(
            patient, slice_number, return_meta=True
        )
        ct_tensor = ct_tensor.unsqueeze(0).to(device)
        ppc_tensor = ppc_tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            logit = model(ct_tensor, ppc_tensor).squeeze().item()
        prob = float(sigmoid(np.array([logit]))[0])
        pred = 1 if prob >= 0.5 else 0

        if args.save_gradcam and gradcam is not None:
            with torch.enable_grad():
                cam_tensor = gradcam.generate(ct_tensor)
            cam_array = cam_tensor.detach().cpu().numpy().astype("float32")
            cam_dir = output_root / "gradcam_arrays" / args.split / str(patient)
            cam_dir.mkdir(parents=True, exist_ok=True)
            np.save(cam_dir / f"{slice_number}.npy", cam_array)

            if args.save_overlay:
                overlay_dir = output_root / "gradcam_overlays" / args.split / str(patient)
                overlay_dir.mkdir(parents=True, exist_ok=True)
                gradcam_cfg = config.get("gradcam", {})
                # If we cropped for model input, place the CAM back into the full-size image for cleaner overlays.
                cam_for_overlay = cam_array
                overlay_image = ct_center
                if bbox is not None:
                    x0, y0, x1, y1 = bbox
                    full_w, full_h = ct_center_full.size
                    cam_pil = Image.fromarray((cam_array * 255).astype("uint8"))
                    cam_pil = cam_pil.resize((x1 - x0, y1 - y0), resample=Image.BILINEAR)
                    cam_resized = np.array(cam_pil, dtype="float32") / 255.0
                    full_cam = np.zeros((full_h, full_w), dtype="float32")
                    full_cam[y0:y1, x0:x1] = cam_resized
                    cam_for_overlay = full_cam
                    overlay_image = ct_center_full

                overlay = overlay_heatmap_on_image(
                    overlay_image,
                    cam_for_overlay,
                    alpha=float(gradcam_cfg.get("alpha", 0.35)),
                    colormap=str(gradcam_cfg.get("colormap", "jet")),
                    p_low=float(gradcam_cfg.get("p_low", 10.0)),
                    p_high=float(gradcam_cfg.get("p_high", 90.0)),
                    gamma=float(gradcam_cfg.get("gamma", 1.0)),
                    min_value=float(gradcam_cfg.get("min_value", 0.0)),
                    blur=float(gradcam_cfg.get("blur", 0.0)),
                    mask_background=bool(gradcam_cfg.get("mask_background", False)),
                    mask_percentile=float(gradcam_cfg.get("mask_percentile", 5.0)),
                    mask_threshold=gradcam_cfg.get("mask_threshold"),
                    mask_blur=float(gradcam_cfg.get("mask_blur", 0.0)),
                    border_crop=int(gradcam_cfg.get("border_crop", 0)),
                    use_mask_for_norm=bool(gradcam_cfg.get("use_mask_for_norm", True)),
                )
                overlay.save(overlay_dir / f"{slice_number}.jpg")

        results.append({"patient": patient, "slice": slice_number, "logit": logit, "prob": prob, "pred": pred, "label": int(row[data_cfg["label_col"]])})

    pred_path = output_root / f"predictions_{args.split}.csv"
    pd.DataFrame(results).to_csv(pred_path, index=False)
    print(f"Saved predictions to {pred_path}")


if __name__ == "__main__":
    main()
