# CLUSTER Quick Start Guide - Multi-Channel Training

## สคริปต์ที่สร้างแล้ว

✅ **Training Scripts:**
- [`train_multichannel_swin_t.sh`](train_multichannel_swin_t.sh) - Train Swin-T เท่านั้น (~3-4 ชม.)
- [`train_multichannel_all.sh`](train_multichannel_all.sh) - Train ทั้ง 4 models (~48-60 ชม.)

✅ **Inference Script:**
- [`infer_multichannel.sh`](infer_multichannel.sh) - Generate GradCAM (~30-60 นาที)

## วิธีใช้งาน

### 1. Sync ไฟล์ขึ้น CLUSTER

```bash
# จากเครื่อง local
rsync -av --progress \
  --exclude outputs* \
  --exclude __pycache__ \
  --exclude .git \
  --exclude "*.pyc" \
  $DATA_ROOT/ct_gradcam_project/ \
  <user>@<cluster_host>:$PROJECT_ROOT/
```

### 2. เข้า CLUSTER

```bash
ssh -Y <user>@<cluster_host>
cd $PROJECT_ROOT
```

### 3. ตรวจสอบไฟล์

```bash
# เช็คว่า sync ครบแล้ว
ls -lh train_multichannel_*.sh infer_multichannel.sh
ls -lh src/data/multichannel_dataset.py
ls -lh configs/multichannel_*.yaml

# สร้าง logs directory
mkdir -p logs
```

### 4. Submit Job

#### Option A: Train Swin-T เท่านั้น (แนะนำสำหรับทดสอบ)

```bash
sbatch train_multichannel_swin_t.sh
```

**รายละเอียด:**
- เวลา: ~3-4 ชม.
- Architecture: Swin Transformer Tiny
- Input: 4 channels (3 CT + 1 bleeding)
- Expected F2: ≥ 0.746

#### Option B: Train ทั้ง 4 models

```bash
sbatch train_multichannel_all.sh
```

**รายละเอียด:**
- เวลา: ~48-60 ชม.
- Models: Swin-T, ResNet50, EfficientNet-B0, ResNet50-Simple
- วิ่งทีละ model ตามลำดับ

### 5. Monitor Jobs

```bash
# เช็คสถานะ
squeue -u <username>

# ดู log real-time
tail -f logs/multichannel_swin_t_<JOB_ID>.out

# หรือ
tail -f logs/multichannel_all_<JOB_ID>.out

# Cancel job (ถ้าจำเป็น)
scancel <JOB_ID>
```

### 6. เช็คผลลัพธ์

```bash
# หา output directory
ls -lth outputs/ | head -10

# ดูเมตริก
cat outputs/multichannel_swin_t_2p5d_*/test_metrics.json

# เช็ค training history
tail outputs/multichannel_swin_t_2p5d_*/history.csv
```

**Target metrics:**
```json
{
  "f2": >= 0.746,           // Main metric
  "accuracy": >= 0.70,
  "roc_auc": >= 0.83,
  "recall": >= 0.88
}
```

### 7. Generate GradCAM

หลังจาก training เสร็จ:

#### วิธีที่ 1: Auto-detect model (แนะนำ)

```bash
sbatch infer_multichannel.sh
```

Script จะหา model ล่าสุดใน `outputs/multichannel_*` อัตโนมัติ

#### วิธีที่ 2: ระบุ model path

```bash
# หา model directory
MODEL_DIR=$(ls -td outputs/multichannel_swin_t_2p5d_* | head -1)

# Submit with specific model
sbatch --export=MODEL_DIR=$MODEL_DIR infer_multichannel.sh
```

### 8. Sync ผลลัพธ์กลับมา Local

```bash
# จากเครื่อง local

# Sync outputs
rsync -av --progress \
  <user>@<cluster_host>:$PROJECT_ROOT/outputs/ \
  $DATA_ROOT/ct_gradcam_project/outputs_multichannel_cluster/

# Sync GradCAM overlays
rsync -av --progress \
  <user>@<cluster_host>:$PROJECT_ROOT/outputs/gradcam_overlays/ \
  $DATA_ROOT/ct_gradcam_project/gradcam_multichannel/

# Sync logs
rsync -av --progress \
  <user>@<cluster_host>:$PROJECT_ROOT/logs/ \
  $DATA_ROOT/ct_gradcam_project/logs/
```

## คำสั่งที่ใช้บ่อย

### เช็คสถานะ & Monitoring

```bash
# เช็คสถานะ job ทั้งหมด
squeue -u <username>

# เช็ค job details
scontrol show job <JOB_ID>

# ดู log แบบ real-time
tail -f logs/multichannel_swin_t_<JOB_ID>.out

# ดู error log
tail -f logs/multichannel_swin_t_<JOB_ID>.err

# เช็คว่า GPU ทำงาน
nvidia-smi  # (ถ้าอยู่ใน compute node)
```

### เช็คผลลัพธ์

```bash
# List outputs ล่าสุด
ls -lth outputs/ | head -10

# ดูเมตริกทั้งหมด
cat outputs/multichannel_swin_t_2p5d_*/test_metrics.json | jq '.'

# เช็ค GradCAM ที่ generate แล้ว
find outputs/gradcam_overlays -name "*.jpg" | wc -l

# ดู sample GradCAM
ls outputs/gradcam_overlays/test/95/
```

### จัดการ Jobs

```bash
# Cancel specific job
scancel <JOB_ID>

# Cancel all your jobs
scancel -u <username>

# Check queue status
sinfo -p gpu

# Check your recent jobs
sacct -u <username> --format=JobID,JobName,State,Elapsed,MaxRSS
```

## Troubleshooting

### ❌ Job ค้างที่ PENDING

```bash
# เช็คเหตุผล
squeue -u <username> --start

# เช็คว่า partition ว่างไหม
sinfo -p gpu
```

**แก้ไข:** รอหรือลด resource requirements

### ❌ Out of Memory Error

แก้ batch size ใน config:

```bash
# จากเครื่อง local, แก้ config
vim configs/multichannel_swin_t_2p5d.yaml

# เปลี่ยน:
train:
  batch_size: 2  # ลดจาก 4
```

จากนั้น sync ขึ้น CLUSTER ใหม่

### ❌ Dataset Not Found

```bash
# เช็คว่ามี dataset
ls -lh ../dataset_windowing_img_overall/
ls -lh ../dataset_img_ich_pcc/

# ถ้าไม่มี ต้อง copy dataset มาก่อน
```

### ❌ Import Error: multichannel_dataset not found

```bash
# เช็คว่าไฟล์ sync แล้ว
ls -lh src/data/multichannel_dataset.py

# ถ้าไม่มี ต้อง sync ใหม่
```

## Timeline & Checkpoints

### เริ่มต้น (Day 1)

```bash
✅ Sync code to CLUSTER
✅ Submit train_multichannel_swin_t.sh
✅ Monitor progress: tail -f logs/multichannel_swin_t_*.out
```

**Checkpoint:** Training epoch 1-5 ควร converge (~30 min)

### กลางๆ (Day 1 - after 3-4 hours)

```bash
✅ Training complete
✅ Check F2 score ≥ 0.746
✅ Submit infer_multichannel.sh
```

**Checkpoint:** Test metrics available in test_metrics.json

### ท้ายสุด (Day 1-2)

```bash
✅ GradCAM generation complete
✅ Sync results to local
✅ Visual inspection of GradCAM quality
```

**Success Criteria:**
- ✅ F2 ≥ 0.746
- ✅ GradCAM focused and smooth (not noisy)
- ✅ Original CT texture visible in overlay

## Expected Output Structure

```
outputs/
├── multichannel_swin_t_2p5d_20260202_120000/
│   ├── best.pt                    # Best model weights
│   ├── config.yaml                # Training config
│   ├── history.csv                # Training history
│   ├── test_metrics.json          # Test performance
│   ├── val_split.csv
│   ├── train_split_used.csv
│   └── test_split_used.csv
│
├── gradcam_overlays/
│   ├── test/
│   │   ├── 95/
│   │   │   ├── 20.jpg
│   │   │   └── ...
│   │   └── ...
│   ├── val/
│   │   └── ...
│   └── single/
│       └── ...
│
├── gradcam_arrays/
│   └── test/
│       └── ...
│
└── predictions_test.csv           # Test predictions
```

## Quick Commands Summary

```bash
# === บน Local ===
# Sync to CLUSTER
rsync -av --exclude outputs* --exclude __pycache__ ./ <user>@<cluster_host>:.../ct_gradcam_project/

# === บน CLUSTER ===
# Submit training
sbatch train_multichannel_swin_t.sh

# Check status
squeue -u <username>

# Monitor log
tail -f logs/multichannel_swin_t_*.out

# Generate GradCAM (after training)
sbatch infer_multichannel.sh

# Check results
cat outputs/multichannel_swin_t_2p5d_*/test_metrics.json

# === บน Local (sync results) ===
rsync -av <user>@<cluster_host>:.../outputs/ ./outputs_multichannel_cluster/
```

## Additional Resources

- **Implementation Details:** [MULTICHANNEL_README.md](MULTICHANNEL_README.md)
- **Full Plan:** `~/.claude/plans/prancy-dreaming-octopus.md`
- **Test Script:** [test_multichannel.sh](test_multichannel.sh)

---

**พร้อมใช้งานแล้ว!** 🚀

เริ่มต้นด้วย:
```bash
sbatch train_multichannel_swin_t.sh
```
