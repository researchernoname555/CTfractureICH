# Reproducibility Guide

## 1) Prepare data

1. Place raw NIfTI CT volumes and metadata in your local data root.
2. Run `notebooks/preprocess.ipynb` to generate derived datasets.
3. Prepare split CSV files using `data_templates/*` and save them at your project root or adjust config paths.

## 2) Train main models

```bash
bash scripts/main/run_main_pipeline.sh
```

Default behavior:
- trains all configs in `configs/main/`
- supports multi-seed via `SEEDS` env var

Example:

```bash
SEEDS="13 42 123" OUTPUT_DIR=outputs bash scripts/main/run_main_pipeline.sh
```

## 3) TTA inference and ensemble

```bash
TOP_K=3 OUTPUT_DIR=outputs TTA_OUT=outputs_tta bash scripts/main/run_tta_ensemble.sh
```

This performs:
- inference with `--tta` (original + horizontal flip)
- `predictions_val.csv` / `predictions_test.csv` export
- top-k probability averaging ensemble per model-dataset setting
- fixed threshold from each config (`metrics.threshold`, default `0.50`)

## 4) Generate summary table

```bash
python3 scripts/main/generate_table_main.py \
  --outputs outputs_tta \
  --out_csv outputs_tta/table_main.csv \
  --out_md outputs_tta/table_main.md
```

## 5) Core checks

```bash
python3 -m py_compile src/train.py src/eval.py src/infer.py src/gradcam.py
python3 -m py_compile scripts/main/export_predictions.py scripts/main/ensemble_single.py scripts/main/generate_table_main.py scripts/main/build_manifest.py
```
