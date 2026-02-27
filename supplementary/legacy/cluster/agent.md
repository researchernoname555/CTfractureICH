# CT Image Classification + Grad-CAM Heatmap Export (CLUSTER-ready) — Implementation Task Spec

**Owner / Author:** Kom  
**Target user:** Coding Agent (local implementation → transfer to CLUSTER for training/inference)

---

## 0) Problem Summary (What we are building)

We need an end-to-end **image classification baseline** for **CT slices (512×512 JPG)** using the **overall** dataset, evaluated with:

- **Accuracy**
- **F1-score**
- **F2-score** (higher recall emphasis; important to minimize false negatives)

After training, the system must:

1. Export **model weights** and a reproducible **inference pipeline**
2. Generate **Grad-CAM heatmaps** for images (especially **test set**) and save the **raw Grad-CAM array** outputs to disk
3. Provide a helper tool that can **overlay** those Grad-CAM heatmaps onto images from two other datasets (**pcc** and **ich**) so downstream users (P’Khim) can draw/visualize the explanation overlays.

We will run training/inference on **CLUSTER (Supercomputer)** after implementing locally.

---

## 1) Data Layout (Given)

Repository / data structure:

```
├── hemorrhage_diagnosis_raw_ct.csv
├── Patient_demographics.csv
├── test_split_rows.csv
├── train_split_rows.csv
├── dataset_img_ich_pcc/
│   ├── test/   (patient folders: 49, 50, 67...)
│   ├── train/  (patient folders: 100, 101, 102...)
├── dataset_img_ppc_seg/
│   ├── test/
│   ├── train/
├── dataset_windowing_img_overall/
│   ├── test/
│   ├── train/
```

Each dataset directory contains patient folders (patient number = class folder name), and within each folder are multiple `.jpg` slice images.

**Split CSVs**: `train_split_rows.csv`, `test_split_rows.csv` contain rows with at least:

- `PatientNumber`
- `SliceNumber`
- hemorrhage subtype columns: `Intraventricular, Intraparenchymal, Subarachnoid, Epidural, Subdural, No_Hemorrhage`
- `Fracture_Yes_No`

---

## 2) Required Outputs (Deliverables)

### 2.1 Training + Evaluation
- Train a baseline classifier on **dataset_windowing_img_overall/train**
- Validate with **subject-independent** split (patient-independent) using groups = `PatientNumber`
- Evaluate on **dataset_windowing_img_overall/test** (subject-independent; 6 patients)

Metrics to compute and log:
- Accuracy
- F1-score
- F2-score
- Confusion matrix
- (Optional but recommended) ROC-AUC, PR-AUC

### 2.2 Model Export
- Export:
  - `model_weights.pt` (or `.pth`)
  - `config.yaml` (all hyperparameters + preprocessing details)
  - `threshold.json` (decision threshold used for best F2 on validation)
  - `metrics.json` (train/val/test metrics)

### 2.3 Inference + Grad-CAM Array Export
- A CLI script must:
  - Load weights
  - Run inference on an image or a folder
  - Produce:
    - predicted label + probability
    - **Grad-CAM heatmap array** as `float32` normalized to `[0, 1]`, shape `(512, 512)`
    - optionally an overlay PNG/JPG for quick inspection

Grad-CAM arrays must be saved to a folder structure like:

```
outputs/gradcam_arrays/<split>/<PatientNumber>/<SliceNumber>.npy
```

### 2.4 Overlay Tool (for pcc + ich)
- Provide a script that takes:
  - source dataset root (e.g., `dataset_img_ich_pcc/test`)
  - corresponding heatmap arrays
  - outputs overlay images into:

```
outputs/overlays/<dataset_name>/<split>/<PatientNumber>/<SliceNumber>.jpg
```

Overlay policy:
- Do NOT modify original images in-place
- Save overlays separately
- Keep a deterministic colormap and alpha (configurable)

---

## 3) IMPORTANT Open Questions (Please answer if you want the implementation to be exact)

> The Coding Agent can proceed with defaults below, but confirm if any are wrong.

1) **Primary target label for “overall classification”:**  
   - Is it **Fracture_Yes_No** (binary fracture detection)?  
   - Or is it hemorrhage presence / subtype?  
   **Default:** binary classification on `Fracture_Yes_No`.

2) **How to map `SliceNumber` to JPG filename?**  
   - Does filename include slice index (e.g., `slice_001.jpg` or `49_001.jpg`)?  
   **Default:** implement a robust resolver that:
   - tries regex match for the slice number in filename (with/without zero padding)
   - if multiple matches, chooses the lexicographically smallest
   - if no matches, errors with a clear message

3) **Are JPGs already windowed and 8-bit?**  
   **Default:** yes (for `dataset_windowing_img_overall`). Treat pixel values as intensity-like, normalize to `[0,1]`.

4) **Should Grad-CAM be produced for ALL images, or only test?**  
   **Default:** generate for test + optionally val via CLI flag.

---

## 4) Engineering Plan

### 4.1 Project Structure (recommended)

```
ct_gradcam_project/
  README.md
  pyproject.toml  (or requirements.txt)
  configs/
    baseline_overall.yaml
  src/
    data/
      dataset.py
      csv_index.py
      image_resolver.py
      transforms.py
    models/
      simple_cnn.py
      resnet_baseline.py
    train.py
    eval.py
    infer.py
    gradcam.py
    overlay.py
    utils/
      metrics.py
      seed.py
      io.py
  scripts/
    make_splits.py
    cluster/
      train.slurm
      infer_gradcam.slurm
  outputs/
    (generated)
```

### 4.2 Environment (local + CLUSTER)
Use Python ≥ 3.10.

Core deps:
- torch, torchvision
- numpy, pandas
- scikit-learn
- pillow or opencv-python
- pyyaml
- tqdm
- matplotlib (for optional overlay previews)

---

## 5) Data Indexing & Subject-Independent Splits

### 5.1 CSV-driven indexing (authoritative)
Use `train_split_rows.csv` / `test_split_rows.csv` as authoritative sample lists.

Each row corresponds to a `(PatientNumber, SliceNumber)` sample and includes labels.

### 5.2 Patient-independent validation split
From **train_split_rows**:
- Split into train/val by **patient** (group split)
- Example strategy:
  - collect unique patients from train split
  - use GroupShuffleSplit (e.g., 80/20 by patient)
  - ensure label distribution is not degenerate (warn if all negatives in val)

---

## 6) Preprocessing & Augmentation

### 6.1 Input sizing
- Assume images are already `512×512`
- If not, resize to `512×512` (bilinear) with explicit logging.

### 6.2 Normalization
Default (safe for windowed JPG):
- Convert to float32, scale to `[0,1]`
- Optionally standardize by dataset mean/std computed from training

### 6.3 Augmentation (train only)
Keep augmentations realistic for CT slices:
- small rotations (e.g., ±10°)
- translation (small)
- mild contrast/brightness jitter (optional)
- random horizontal flip: **disabled by default** (anatomical laterality risk); enable only if justified.

---

## 7) Model Baseline Choices

### 7.1 Minimal baseline (fast)
- A small CNN (SimpleNN) for quick baseline.

### 7.2 Stronger baseline (recommended)
- ResNet18/34 (2D) adapted for single-channel input:
  - either duplicate grayscale → 3 channels
  - or change first conv in ResNet to 1 channel

**Note:** CT is volumetric, but current data is slice JPG. 2D baseline is acceptable for this task; if later you have NIfTI volumes, upgrade to 3D.

---

## 8) Imbalance Handling (Mandatory)

We expect class imbalance (e.g., fractures are rarer). Implement at least one:

- **Class-weighted BCEWithLogitsLoss** using `pos_weight = (#neg / #pos)`
- or **Focal Loss** for binary classification
- or **WeightedRandomSampler** at DataLoader level

**Default:** BCEWithLogitsLoss with computed `pos_weight`, plus monitor F2.

---

## 9) Metrics & Thresholding

### 9.1 Binary metrics
Compute:
- accuracy @ threshold
- F1 @ threshold
- F2 @ threshold

### 9.2 Threshold selection (val-driven)
- Sweep thresholds on validation set (e.g., 0.05 → 0.95 step 0.01)
- Select threshold that maximizes **F2**
- Save selected threshold to `outputs/.../threshold.json`

---

## 10) Grad-CAM Requirements

### 10.1 What to export
- Raw heatmap array `H×W` float32 in `[0,1]`
- Use last conv feature maps as target layer (e.g., `resnet.layer4[-1]`)

### 10.2 Naming and storage
Save per-sample:
- `outputs/gradcam_arrays/test/<PatientNumber>/<SliceNumber>.npy`

Also produce an optional overlay image (for sanity check):
- `outputs/gradcam_overlays/test/<PatientNumber>/<SliceNumber>.jpg`

### 10.3 Determinism
- Ensure Grad-CAM is deterministic given:
  - fixed model
  - fixed preprocessing
  - fixed seed

---

## 11) Overlay Tool (pcc + ich)

### 11.1 Intended behavior
Given:
- heatmap arrays from `overall` inference (patient+slice aligned)
Overlay them onto:
- `dataset_img_ich_pcc/<split>/<patient>/*.jpg`
- `dataset_img_ppc_seg/<split>/<patient>/*.jpg`

Outputs:
- `outputs/overlays/ich_pcc/<split>/<patient>/<slice>.jpg`
- `outputs/overlays/ppc_seg/<split>/<patient>/<slice>.jpg`

### 11.2 Alignment strategy
Use the same `(PatientNumber, SliceNumber)` identity.
- Locate source image with the same resolver used in overall
- Use heatmap array and resize if needed (should remain 512×512)

---

## 12) Command Line Interfaces (Must-have)

### 12.1 Train
Example:
```
python -m src.train --config configs/baseline_overall.yaml
```

### 12.2 Evaluate
```
python -m src.eval --weights outputs/run_x/best.pt --split test
```

### 12.3 Inference + Grad-CAM export
Single image:
```
python -m src.infer --weights outputs/run_x/best.pt --image path/to.jpg --patient 49 --slice 1 --save_gradcam
```

Batch folder:
```
python -m src.infer --weights outputs/run_x/best.pt --split test --save_gradcam --save_overlay
```

### 12.4 Overlay for other datasets
```
python -m src.overlay --heatmaps outputs/gradcam_arrays/test --src_root dataset_img_ich_pcc/test --out_root outputs/overlays/ich_pcc/test
python -m src.overlay --heatmaps outputs/gradcam_arrays/test --src_root dataset_img_ppc_seg/test --out_root outputs/overlays/ppc_seg/test
```

---

## 13) CLUSTER Integration (Training + Inference)

### 13.1 Target CLUSTER path
All project files and datasets must live under:

```
$PROJECT_ROOT
```

> Note: target folder may not exist yet, create it before syncing.

### 13.2 Local → CLUSTER transfer (recommended workflow)

1) Implement locally in `ct_gradcam_project/`
2) Transfer with `rsync`:

```
# on local machine:
rsync -av --progress ct_gradcam_project/ <USER>@cluster:$PROJECT_ROOT/
```

3) Transfer datasets similarly (if not already on CLUSTER). Keep exact folder names.

### 13.3 CLUSTER environment setup (generic)
On CLUSTER:
- load GPU modules as needed (site-specific)
- create a venv/conda env
- install requirements

### 13.4 SLURM scripts (to be created by Coding Agent)

**train.slurm** should:
- request 1 GPU
- set output log path
- run: `python -m src.train --config ...`

**infer_gradcam.slurm** should:
- run inference on test
- export Grad-CAM arrays + overlays
- then run overlay scripts for `ich_pcc` and `ppc_seg`

---

## 14) Acceptance Criteria (What “Done” Means)

1) Training runs end-to-end on local sample and on CLUSTER
2) Subject-independent val split works (no patient leakage)
3) Metrics reported: accuracy, F1, F2 on test set
4) Weights and configs exported reproducibly
5) Grad-CAM arrays are saved and can be loaded by downstream code
6) Overlay images for pcc + ich datasets are generated correctly
7) The pipeline is CLI-driven and documented

---

## 15) Notes / Constraints

- CT orientation / laterality: avoid flips unless medically justified.
- If label is rare (e.g., fracture), F2 thresholding and pos_weight are critical.
- JPGs are not HU; do not claim HU-based preprocessing unless you have DICOM/NIfTI.

---

## 16) Data Files (Local paths during development)

During local development, the CSVs are available at:

- `/mnt/data/hemorrhage_diagnosis_raw_ct.csv`
- `/mnt/data/Patient_demographics.csv`
- `/mnt/data/train_split_rows.csv`
- `/mnt/data/test_split_rows.csv`

The implementation should allow configurable paths so that once transferred to CLUSTER,
the code reads from the project directory instead.

---
