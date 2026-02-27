from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.data.csv_index import filter_missing_samples
from src.data.dataset import CTSliceDataset
from src.data.image_resolver import resolve_slice_path
from src.data.multichannel_dataset import MultiChannelCTDataset
from src.data.transforms import build_transforms
from src.gradcam import GradCAM, get_gradcam_target_layer
from src.models.simple_cnn import SimpleCNN
from src.models.torchvision_models import build_torchvision_model
from src.utils.io import ensure_dir, load_json, load_yaml
from src.utils.metrics import sigmoid
from src.utils.visualize import overlay_heatmap_on_image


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
    parser = argparse.ArgumentParser(description="Inference + Grad-CAM export")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--split", type=str, default=None, choices=["train", "val", "test"])
    parser.add_argument(
        "--patient",
        type=int,
        default=None,
        help="Patient number. Required with --image; optional filter when using --split.",
    )
    parser.add_argument(
        "--slice",
        type=int,
        default=None,
        help="Slice number. Required with --image; optional filter when using --split.",
    )
    parser.add_argument("--save_gradcam", action="store_true")
    parser.add_argument("--save_overlay", action="store_true")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--tta", action="store_true", help="Enable test-time augmentation (horizontal flip)")
    parser.add_argument(
        "--vis_dataset",
        type=str,
        default=None,
        help="Alternative dataset directory for visualization (e.g., dataset_windowing_img_overall). "
             "Model runs on original dataset, but GradCAM overlay uses this dataset for better quality.",
    )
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

    data_cfg = config.get("data", {})
    two_point_five_d = bool(data_cfg.get("two_point_five_d", False))
    stack_depth = int(data_cfg.get("stack_depth", 3 if two_point_five_d else 1))
    if stack_depth > 1:
        two_point_five_d = True
    use_multichannel = bool(data_cfg.get("use_multichannel", False))
    tf_stack_depth = None if use_multichannel else stack_depth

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
        stack_depth=tf_stack_depth,
    )

    output_root = Path(config["output"]["dir"])

    gradcam_cfg = config.get("gradcam", {})
    target_name = gradcam_cfg.get("target_layer")
    gradcam_layer = get_gradcam_target_layer(model, arch=model_cfg.get("arch"), target_name=target_name)
    gradcam = GradCAM(model, gradcam_layer)

    crop_head = bool(data_cfg.get("crop_head", False))
    crop_margin = int(data_cfg.get("crop_margin", 10))
    background_threshold = float(data_cfg.get("background_threshold", 0.05))

    # Check if using multi-channel mode (CT + bleeding mask)
    use_multichannel = bool(data_cfg.get("use_multichannel", False))

    # Determine visualization dataset (default: same as model dataset)
    root = Path(config["data"]["root"])
    if use_multichannel and "dataset_dir" not in data_cfg:
        model_dataset_dir = data_cfg["ct_dataset_dir"]
    else:
        model_dataset_dir = data_cfg["dataset_dir"]
    vis_dataset_dir = args.vis_dataset if args.vis_dataset else model_dataset_dir
    use_separate_vis_dataset = (vis_dataset_dir != model_dataset_dir)

    if use_multichannel:
        ct_dataset_dir = root / data_cfg["ct_dataset_dir"]
        bleeding_dataset_dir = root / data_cfg["bleeding_dataset_dir"]
        print(f"\n🔬 Multi-Channel Mode Detected:")
        print(f"   CT images from: {data_cfg['ct_dataset_dir']}")
        print(f"   Bleeding masks from: {data_cfg['bleeding_dataset_dir']}")
        print(f"   Input channels: {model_cfg['in_channels']}\n")

    def run_single(image_path: Path, patient: int, slice_number: int, split_name: str):
        # Load model input - use multi-channel dataset if enabled
        if use_multichannel:
            # Determine the correct root based on split
            if split_name == "test":
                test_root = "train" if data_cfg.get("test_use_train", False) else "test"
                ct_root = ct_dataset_dir / test_root
                bleeding_root = bleeding_dataset_dir / test_root
            else:
                ct_root = ct_dataset_dir / "train"
                bleeding_root = bleeding_dataset_dir / "train"

            tmp_ds = MultiChannelCTDataset(
                df=pd.DataFrame(),
                ct_root=ct_root,
                bleeding_root=bleeding_root,
                label_col=config["data"]["label_col"],
                transform=eval_tf,
                input_channels=int(model_cfg["in_channels"]),
                two_point_five_d=two_point_five_d,
                crop_head=crop_head,
                crop_margin=crop_margin,
                background_threshold=background_threshold,
            )
        else:
            # Standard single-channel or 2.5D mode
            tmp_ds = CTSliceDataset(
                df=pd.DataFrame(),
                image_root=image_path.parent.parent,
                label_col=config["data"]["label_col"],
                transform=eval_tf,
                input_channels=int(model_cfg["in_channels"]),
                two_point_five_d=two_point_five_d,
                stack_depth=stack_depth,
                crop_head=crop_head,
                crop_margin=crop_margin,
                background_threshold=background_threshold,
            )

        if use_multichannel:
            input_tensor, center_image, _ = tmp_ds.build_input_tensor(patient, slice_number)
        else:
            input_tensor, center_image = tmp_ds.build_input_tensor(patient, slice_number)
        input_tensor = input_tensor.unsqueeze(0).to(device)

        # Forward pass
        with torch.no_grad():
            if args.tta:
                logits = model(input_tensor).squeeze()
                flipped = torch.flip(input_tensor, dims=[3])
                logits_flip = model(flipped).squeeze()
                logit = ((logits + logits_flip) / 2.0).item()
            else:
                logit = model(input_tensor).squeeze().item()
            prob = float(sigmoid(np.array([logit]))[0])
        pred = 1 if prob >= threshold else 0

        # Generate GradCAM from model input
        cam_array = None
        if args.save_gradcam:
            with torch.enable_grad():
                cam_tensor = gradcam.generate(input_tensor)
            cam_array = cam_tensor.detach().cpu().numpy().astype("float32")
            gradcam_dir = output_root / "gradcam_arrays" / split_name / str(patient)
            ensure_dir(gradcam_dir)
            np.save(gradcam_dir / f"{slice_number}.npy", cam_array)

        # Overlay on visualization image (potentially from different dataset)
        if args.save_overlay and cam_array is not None:
            # In multi-channel mode, center_image is already the original CT
            # In non-multi-channel mode, check if using separate visualization dataset
            if use_multichannel:
                # Multi-channel mode: center_image is already original CT
                vis_center_image = center_image
            elif use_separate_vis_dataset:
                vis_root = root / vis_dataset_dir
                if split_name == "test":
                    vis_image_root = vis_root / "test"
                elif split_name == "val":
                    vis_image_root = vis_root / "train"
                else:
                    vis_image_root = vis_root / "train"

                # Create separate dataset for visualization
                vis_ds = CTSliceDataset(
                    df=pd.DataFrame(),
                    image_root=vis_image_root,
                    label_col=config["data"]["label_col"],
                    transform=eval_tf,
                    # Visualization only: avoid coupling to model channel count (e.g., 9-ch RGB stacks).
                    input_channels=1,
                    two_point_five_d=two_point_five_d,
                    stack_depth=stack_depth,
                    crop_head=crop_head,
                    crop_margin=crop_margin,
                    background_threshold=background_threshold,
                )
                try:
                    _, vis_center_image = vis_ds.build_input_tensor(patient, slice_number)
                    print(f"  → Using visualization image from {vis_dataset_dir} for patient {patient} slice {slice_number}")
                except Exception as e:
                    print(f"  → Warning: Could not load from {vis_dataset_dir}, using original: {e}")
                    vis_center_image = center_image
            else:
                vis_center_image = center_image

            overlay_dir = output_root / "gradcam_overlays" / split_name / str(patient)
            ensure_dir(overlay_dir)
            gradcam_cfg = config.get("gradcam", {})
            overlay = overlay_heatmap_on_image(
                vis_center_image,
                cam_array,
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

        return {"patient": patient, "slice": slice_number, "logit": float(logit), "prob": prob, "pred": pred}

    if args.image:
        if args.patient is None or args.slice is None:
            raise ValueError("--patient and --slice are required when using --image")
        result = run_single(Path(args.image), args.patient, args.slice, split_name="single")
        print(result)
        return

    if args.split is None:
        raise ValueError("Provide --image or --split")

    # Use model dataset for inference
    dataset_dir = root / model_dataset_dir
    label_col = config["data"]["label_col"]

    if args.split == "test":
        df_path = run_dir / "test_split_used.csv"
        image_root = dataset_dir / ("train" if config.get("data", {}).get("test_use_train", False) else "test")
    elif args.split == "val":
        df_path = run_dir / "val_split.csv"
        image_root = dataset_dir / "train"
    else:
        df_path = run_dir / "train_split_used.csv"
        image_root = dataset_dir / "train"

    if use_multichannel and use_separate_vis_dataset:
        print(f"\n⚠️  Note: --vis_dataset is ignored in multi-channel mode")
        print(f"   GradCAM overlays will use original CT from multi-channel input\n")
    elif use_separate_vis_dataset:
        print(f"\n🔍 Model inference on: {model_dataset_dir}")
        print(f"🎨 GradCAM overlay on: {vis_dataset_dir}\n")

    df = pd.read_csv(df_path)
    if config.get("data", {}).get("filter_missing", True):
        df, missing_df = filter_missing_samples(df, image_root)
        if not missing_df.empty:
            print(f"Filtered {len(missing_df)} missing samples from {args.split} split")

    if args.patient is not None:
        df = df[df["PatientNumber"] == int(args.patient)]
    if args.slice is not None:
        df = df[df["SliceNumber"] == int(args.slice)]
    df = df.reset_index(drop=True)
    if df.empty:
        print(
            f"No samples found for split={args.split} "
            f"(patient={args.patient if args.patient is not None else '*'}, "
            f"slice={args.slice if args.slice is not None else '*'})"
        )
        return

    results = []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        patient = int(row["PatientNumber"])
        slice_number = int(row["SliceNumber"])
        image_path = resolve_slice_path(image_root, patient, slice_number)
        res = run_single(image_path, patient, slice_number, split_name=args.split)
        res["label"] = int(row[label_col])
        results.append(res)

    pred_path = output_root / f"predictions_{args.split}.csv"
    pd.DataFrame(results).to_csv(pred_path, index=False)
    print(f"Saved predictions to {pred_path}")


if __name__ == "__main__":
    main()
