# CLUSTER Training Scripts

Scripts สำหรับ train models บน CLUSTER supercomputer

## ⚠️ สำคัญ: Dataset ที่ใช้

**ใช้เฉพาะ `dataset_windowing_img_overall`**
- ✅ Dataset นี้ preprocessing ถูกต้อง
- ❌ **อย่าใช้** `dataset_img_ppc_seg` มี JPEG artifacts

## 📁 Scripts ที่มี

### 1. `train_single.slurm` - Train โมเดลเดียว
Train โมเดลเดียวจาก config file

**Usage:**
```bash
sbatch scripts/supplementary/legacy/cluster_legacy/train_single.slurm configs/baseline_overall.yaml
sbatch scripts/supplementary/legacy/cluster_legacy/train_single.slurm configs/benchmark_resnet50.yaml
```

**Resources:**
- GPU: 1x
- CPUs: 8
- Memory: 32GB
- Time: 12 hours

---

### 2. `train_benchmarks.slurm` - Train 9 baseline models
Train โมเดล baseline ทั้งหมด (9 models):
- ResNet18, 34, 50
- SimpleCNN
- EfficientNet-B0
- DenseNet121
- ConvNeXt-Tiny
- Swin-T
- ViT-B16

**Usage:**
```bash
sbatch scripts/supplementary/legacy/cluster_legacy/train_benchmarks.slurm
```

**Resources:**
- GPU: 1x
- CPUs: 8
- Memory: 32GB
- Time: 72 hours (~8 hours per model)

---

### 3. `train_extended.slurm` - Train extended benchmarks
Train variants ทั้งหมด (15+ models):
- Augmentation variants
- Focal Loss variants
- Weighted Sampler
- Cosine Scheduler
- Normalization
- 2.5D inputs
- Head Cropping

**Usage:**
```bash
sbatch scripts/supplementary/legacy/cluster_legacy/train_extended.slurm
```

**Resources:**
- GPU: 1x
- CPUs: 8
- Memory: 32GB
- Time: 96 hours

---

### 4. `infer_gradcam.slurm` - Generate GradCAM
สร้าง GradCAM visualizations หลัง train เสร็จ

**Usage:**
```bash
# Auto-find latest model
sbatch scripts/supplementary/legacy/cluster_legacy/infer_gradcam.slurm

# Specify model
sbatch scripts/supplementary/legacy/cluster_legacy/infer_gradcam.slurm outputs/benchmark_resnet18_*/best.pt
```

**Resources:**
- GPU: 1x
- CPUs: 8
- Memory: 32GB
- Time: 12 hours

---

### 5. `train_table1_1d_model3.slurm` - Train 1D table set (ResNet50/VGG16/model-3)
รันชุดทดลองสำหรับตารางแบบ screenshot:
- Datasets: Windowing-Overall, Windowing-Skull, Brain-Bone-ICH
- Models: ResNet-50, VGG-16, ConvNeXt-Tiny (`model-3`)
- Input mode: 1D (single-slice, `in_channels=1`, `two_point_five_d=false`)

**Usage:**
```bash
sbatch scripts/supplementary/legacy/cluster_legacy/train_table1_1d_model3.slurm
```

**Optional env vars:**
```bash
MODEL3_LABEL=model-3
OUTPUT_DIR=outputs_newdataset_table1_1d_custom
SKIP_TRAIN=1
DATASET_BASE=$PROJECT_ROOT/dataset
```

**Resources:**
- GPU: 1x
- CPUs: 8
- Memory: 32GB
- Time: 72 hours

---

### 6. `infer_gradcam_table1_1d.slurm` - Grad-CAM for 1D table runs
สร้าง Grad-CAM arrays + overlay images สำหรับผล 1D ที่ train แล้ว (ในแต่ละ run folder)

**Usage:**
```bash
# Auto-pick latest outputs_newdataset_table1_1d_*
sbatch scripts/supplementary/legacy/cluster_legacy/infer_gradcam_table1_1d.slurm

# Or specify the run root explicitly
RUN_ROOT=outputs_newdataset_table1_1d_20260212_002005 sbatch scripts/supplementary/legacy/cluster_legacy/infer_gradcam_table1_1d.slurm
```

**Optional env vars:**
```bash
SPLITS="test"                 # or "val test"
ONLY_ARCH=convnext_tiny       # or resnet50 / vgg16
SAVE_OVERLAY=1                # 0 disables overlay images
TTA=0                         # 1 enables flip TTA
VIS_DATASET=""                # optional (absolute or relative)
```

**Outputs (inside each run dir):**
```text
<run_dir>/gradcam_arrays/<split>/<patient>/<slice>.npy
<run_dir>/gradcam_overlays/<split>/<patient>/<slice>.jpg
<run_dir>/predictions_<split>.csv
```

---

### 7. `run_newdataset_multiseed_progressive.sh` - End-to-end multiseed (1D+2.5D) + progressive tuning
รัน workflow เต็มตามแผน:
- Baseline multiseed 1D + 2.5D (5 seeds)
- สร้าง baseline table (`table1_screenshot_format_1d`, `newdataset_table`, MICCAI combined)
- Progressive tuning ฝั่ง 2.5D (`quickwins -> medium -> hard if needed`)
- เลือก `BEST_2P5D_TABLE` ด้วย score `0.5*mean(F2)+0.5*mean(PR-AUC)`
- สร้าง MICCAI tuned table และไฟล์ validation/manifest

**Usage (on CLUSTER after activate env):**
```bash
RUN_TAG=$(date +%Y%m%d_%H%M%S) \
SEEDS="13 42 123 202 999" \
TOP_K=3 \
MAX_PARALLEL_FAMILIES=3 \
bash scripts/supplementary/legacy/cluster_legacy/run_newdataset_multiseed_progressive.sh
```

**Key outputs:**
```text
paper_tables/table1_subject_independent_rgbfix_miccai_ms_baseline_<RUN_TAG>.{csv,md,tex}
paper_tables/table1_subject_independent_rgbfix_miccai_ms_tuned_<RUN_TAG>.{csv,md,tex}
paper_tables/newdataset_ms2p5d_candidate_compare_<RUN_TAG>_*.{csv,json,md}
paper_tables/newdataset_ms_manifest_<RUN_TAG>.json
```

ถ้าต้องการ submit แบบแยก jobs ตาม Wave A/B (สูงสุด 3 concurrent jobs) และทำ post-processing ต่อด้วย dependency:
```bash
bash scripts/supplementary/legacy/cluster_legacy/submit_newdataset_multiseed_progressive.sh
```

### 8. `clean_newdataset_multiseed_outputs.sh` - Clean old multiseed artifacts before rerun
ลบผลลัพธ์รอบเก่า (outputs/logs/paper tables ของ multiseed progressive) และยกเลิกคิว `ms_*` ที่ยังค้างอยู่

**Usage:**
```bash
# Preview only
DRY_RUN=1 bash scripts/supplementary/legacy/cluster_legacy/clean_newdataset_multiseed_outputs.sh

# Actually delete
DRY_RUN=0 bash scripts/supplementary/legacy/cluster_legacy/clean_newdataset_multiseed_outputs.sh

# Wipe all outputs/logs/tables in project
SCOPE=all DRY_RUN=0 bash scripts/supplementary/legacy/cluster_legacy/clean_newdataset_multiseed_outputs.sh
```

---

### Sync helpers
```bash
# Upload code to CLUSTER
bash scripts/supplementary/legacy/cluster_legacy/sync_to_cluster.sh

# Download result folders back to local
bash scripts/supplementary/legacy/cluster_legacy/sync_from_cluster.sh
```

---

## 🚀 Quick Start

### Train โมเดลเดียว (แนะนำเริ่มจากนี้)
```bash
# 1. SSH to CLUSTER
ssh <cluster_host>

# 2. Go to project
cd $PROJECT_ROOT

# 3. Submit job
sbatch scripts/supplementary/legacy/cluster_legacy/train_single.slurm configs/baseline_overall.yaml

# 4. Check status
squeue -u $USER

# 5. Check log
tail -f logs/single_*.out
```

### Train หลายโมเดล (benchmarks)
```bash
# Submit benchmark job
sbatch scripts/supplementary/legacy/cluster_legacy/train_benchmarks.slurm

# Check progress
tail -f logs/benchmarks_*.out

# Check results when done
cat outputs/summary_all.csv
```

### Run screenshot table (1D + model-3)
```bash
# Sync local code to CLUSTER (run on local machine)
bash scripts/supplementary/legacy/cluster_legacy/sync_to_cluster.sh

# On CLUSTER
cd $PROJECT_ROOT
sbatch scripts/supplementary/legacy/cluster_legacy/train_table1_1d_model3.slurm

# Monitor
tail -f logs/table1_1d_<JOBID>.out
```

---

## 📊 Check Results

### ดู log แบบ real-time
```bash
# Find latest job ID
JOBID=$(squeue -u $USER -o "%.18i" --noheader | head -1)

# Tail log
tail -f logs/single_${JOBID}.out
```

### ดูผลลัพธ์หลัง train เสร็จ
```bash
# List trained models
ls -lth outputs/

# Check summary
cat outputs/summary_all.csv

# Check specific model
cat outputs/benchmark_resnet18_*/metrics.json
```

---

## ⚙️ Configuration

### ต้องการแก้ path?
แก้ในบรรทัดต้นๆ ของแต่ละ `.slurm` file:

```bash
PROJECT_ROOT=$PROJECT_ROOT
VENV_PATH=$VENV_PATH
TORCH_HOME=$TORCH_HOME
```

### ต้องการเปลี่ยน resources?
แก้ `#SBATCH` directives:

```bash
#SBATCH --gres=gpu:2        # Use 2 GPUs
#SBATCH --mem=64G           # Use 64GB RAM
#SBATCH --time=48:00:00     # 48 hours time limit
```

---

## 🔍 Troubleshooting

### Job failed?
```bash
# Check log
cat logs/single_<JOBID>.out

# Common issues:
# 1. Virtual environment not found
#    -> Check VENV_PATH in script
# 2. Out of memory
#    -> Reduce batch_size in config
# 3. Out of time
#    -> Increase --time in SBATCH
```

### Model not improving?
```bash
# Check if using correct dataset
grep dataset_dir configs/baseline_overall.yaml
# Should show: dataset_windowing_img_overall

# Check training curves
python scripts/plot_history.py outputs/benchmark_*
```

---

## 📈 Expected Results

**Good models (using dataset_windowing_img_overall):**
- Test F2: 0.58 - 0.74
- GradCAM: Clear localization on brain regions
- Training stable, no overfitting

**Bad models (if accidentally used dataset_img_ppc_seg):**
- Test F2: Similar but...
- GradCAM: Scattered, noisy activations ❌
- Model learns artifacts, not anatomy ❌

---

## 📝 Notes

1. **Dataset:** ใช้เฉพาะ `dataset_windowing_img_overall` เท่านั้น
2. **Configs:** ตรวจสอบให้แน่ใจว่า `dataset_dir: dataset_windowing_img_overall`
3. **Resources:** Benchmark ใช้เวลา ~72 hours สำหรับ 9 models
4. **Results:** เก็บใน `outputs/` และ summary ใน `outputs/summary_all.csv`

---

## 🆘 Support

หากมีปัญหา:
1. ตรวจสอบ logs ใน `logs/`
2. ตรวจสอบว่า paths ถูกต้อง
3. ตรวจสอบว่าใช้ dataset ที่ถูกต้อง
