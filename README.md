# Anonymous MICCAI Submission Repository: 2.5D Head CT Fracture Classification

This repository contains the anonymized, submission-ready codebase for slice-level skull fracture classification on head CT with 2.5D context, fixed decision thresholding, test-time augmentation (TTA), and Grad-CAM visualization.

## Environment

- Python 3.10+ (recommended: 3.11)
- Install dependencies:

```bash
pip install -r requirements.txt
```

## Repository Layout

- `src/`: core training, evaluation, inference, Grad-CAM, datasets, models, utilities
- `configs/main/`: canonical paper configs used for the main comparison
- `scripts/main/`: canonical run scripts for training, TTA+ensemble, prediction export, and table generation
- `notebooks/preprocess.ipynb`: HU-to-RGB preprocessing notebook (paper-faithful)
- `data_templates/`: split CSV schema and templates
- `docs/`: reproducibility, anonymization, supplementary mapping, checklist
- `supplementary/`: ablation and legacy materials separated from the main pipeline

## Main Pipeline Quickstart

### 1) Preprocess input data (HU-to-RGB and windowed variants)
Open and run:

- `notebooks/preprocess.ipynb`

The notebook exports three dataset variants expected by the configs:

- `dataset_windowing_img_overall`
- `dataset_windowing_img_skull`
- `dataset_img_ich_brain_bone`

### 2) Train main experiments

```bash
bash scripts/main/run_main_pipeline.sh
```

### 3) Run TTA inference and top-k ensemble

```bash
bash scripts/main/run_tta_ensemble.sh
```

### 4) Build main results table

```bash
python3 scripts/main/generate_table_main.py --outputs outputs_tta --out_csv outputs_tta/table_main.csv --out_md outputs_tta/table_main.md
```

## Data Contract

Use `data_templates/*.csv` as split templates and `data_templates/split_schema.md` for required columns.

No imaging data, masks, checkpoints, or heavy output artifacts are included in this submission-ready structure.

## Reproducibility and Notes

See:

- `docs/REPRODUCIBILITY.md`
- `docs/ANONYMIZATION.md`
- `docs/SUPPLEMENTARY_MAP.md`
- `docs/SUBMISSION_CHECKLIST.md`
