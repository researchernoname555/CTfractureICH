# CLUSTER Workflow: Table-1 (1D) with model-3 = conv_tiny

This workflow trains 9 runs (3 datasets x 3 models):
- Datasets: `Windowing-Overall`, `Windowing-Skull`, `Brain-Bone-ICH`
- Models: `ResNet-50`, `VGG-16`, `model-3` where `model-3` maps to `convnext_tiny` (`conv_tiny`)
- Input mode: 1D (single slice), `in_channels: 1`, `two_point_five_d: false`

## 1) Local: check scripts/configs

```bash
cd $PROJECT_ROOT

ls configs/benchmark_*_1d_*_newds.yaml
ls scripts/run_newdataset_table1_1d.sh
ls scripts/supplementary/legacy/cluster_legacy/train_table1_1d_model3.slurm
```

Default dataset base used by local run script:

```text
$PROJECT_ROOT/dataset
```

## 2) Local: sync code to CLUSTER

```bash
cd $PROJECT_ROOT
bash scripts/supplementary/legacy/cluster_legacy/sync_to_cluster.sh
```

If user/path differs, override env vars:

```bash
REMOTE_USER_HOST=<user>@<cluster_host> \
REMOTE_ROOT=$PROJECT_ROOT \
bash scripts/supplementary/legacy/cluster_legacy/sync_to_cluster.sh
```

## 3) CLUSTER: submit GPU job

```bash
ssh -Y <user>@<cluster_host>
cd $PROJECT_ROOT

mkdir -p logs
sbatch scripts/supplementary/legacy/cluster_legacy/train_table1_1d_model3.slurm
```

Optional label override (`model_3` or `conv_tiny`):

```bash
MODEL3_LABEL=model_3 sbatch scripts/supplementary/legacy/cluster_legacy/train_table1_1d_model3.slurm
# or
MODEL3_LABEL=conv_tiny sbatch scripts/supplementary/legacy/cluster_legacy/train_table1_1d_model3.slurm
```

Optional dataset path override on CLUSTER:

```bash
DATASET_BASE=$PROJECT_ROOT/dataset \
sbatch scripts/supplementary/legacy/cluster_legacy/train_table1_1d_model3.slurm
```

## 4) CLUSTER: monitor

```bash
squeue -u $USER

tail -f logs/table1_1d_<JOBID>.out
```

## 5) CLUSTER: outputs expected

A new folder (default):

```text
outputs_newdataset_table1_1d_<timestamp>/
```

Key files inside:

```text
table1_screenshot_format_1d.csv
table1_screenshot_format_1d.md
table1_screenshot_format_1d.tex
table1_screenshot_format_1d_runs_used.csv
```

## 5.1) CLUSTER: run Grad-CAM for 1D runs

```bash
# Auto-pick latest outputs_newdataset_table1_1d_*
sbatch scripts/supplementary/legacy/cluster_legacy/infer_gradcam_table1_1d.slurm

# Or specify the run root
RUN_ROOT=outputs_newdataset_table1_1d_20260212_002005 sbatch scripts/supplementary/legacy/cluster_legacy/infer_gradcam_table1_1d.slurm
```

Outputs will be written inside each run directory:

```text
<run_dir>/gradcam_arrays/test/<patient>/<slice>.npy
<run_dir>/gradcam_overlays/test/<patient>/<slice>.jpg
<run_dir>/predictions_test.csv
```

## 6) Local: sync results back

```bash
cd $PROJECT_ROOT
bash scripts/supplementary/legacy/cluster_legacy/sync_from_cluster.sh
```

To fetch a specific folder:

```bash
RESULT_DIR=outputs_newdataset_table1_1d_20260211_123456 \
bash scripts/supplementary/legacy/cluster_legacy/sync_from_cluster.sh
```

## 7) Local only: run without SLURM (if needed)

```bash
cd $PROJECT_ROOT
OUTPUT_DIR=outputs_newdataset_table1_1d_local bash scripts/run_newdataset_table1_1d.sh
```

To only regenerate table (no training):

```bash
SKIP_TRAIN=1 OUTPUT_DIR=outputs_newdataset_table1_1d_local bash scripts/run_newdataset_table1_1d.sh
```
