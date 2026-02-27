#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO_ROOT}"

OUTPUT_DIR="${OUTPUT_DIR:-outputs_newdataset_table1_1d_$(date +%Y%m%d_%H%M%S)}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
MODEL3_LABEL="${MODEL3_LABEL:-model-3}"
MODEL3_ARCH="${MODEL3_ARCH:-convnext_tiny}"
DATASET_BASE="${DATASET_BASE:-$PROJECT_ROOT/dataset}"
TMP_CFG_DIR="${TMP_CFG_DIR:-${OUTPUT_DIR}/tmp_configs_1d}"

CONFIGS=(
  configs/benchmark_resnet50_1d_overall_newds.yaml
  configs/benchmark_resnet50_1d_skull_newds.yaml
  configs/benchmark_resnet50_1d_ich_newds.yaml
  configs/benchmark_vgg16_1d_overall_newds.yaml
  configs/benchmark_vgg16_1d_skull_newds.yaml
  configs/benchmark_vgg16_1d_ich_newds.yaml
  configs/benchmark_convnext_tiny_1d_overall_newds.yaml
  configs/benchmark_convnext_tiny_1d_skull_newds.yaml
  configs/benchmark_convnext_tiny_1d_ich_newds.yaml
)

mkdir -p "${OUTPUT_DIR}"
mkdir -p "${TMP_CFG_DIR}"

echo "========================================"
echo "Table-1 1D Benchmark Run"
echo "========================================"
echo "REPO_ROOT=${REPO_ROOT}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "SKIP_TRAIN=${SKIP_TRAIN}"
echo "MODEL3_LABEL=${MODEL3_LABEL} (arch=${MODEL3_ARCH})"
echo "DATASET_BASE=${DATASET_BASE}"
echo "========================================"

if [ "${SKIP_TRAIN}" != "1" ]; then
  for cfg in "${CONFIGS[@]}"; do
    cfg_name="$(basename "${cfg}")"
    cfg_tmp="${TMP_CFG_DIR}/${cfg_name}"
    DATASET_BASE="${DATASET_BASE}" CFG_IN="${cfg}" CFG_OUT="${cfg_tmp}" python3 - <<'PY'
from pathlib import Path
import os
import yaml

cfg_in = Path(os.environ["CFG_IN"])
cfg_out = Path(os.environ["CFG_OUT"])
dataset_base = Path(os.environ["DATASET_BASE"])
cfg = yaml.safe_load(cfg_in.read_text())
data = cfg.get("data", {})
current = Path(str(data.get("dataset_dir", "")))
data["dataset_dir"] = str(dataset_base / current.name)
cfg["data"] = data
cfg_out.parent.mkdir(parents=True, exist_ok=True)
yaml.safe_dump(cfg, cfg_out.open("w"), sort_keys=False)
print(f"Prepared {cfg_out} with dataset_dir={data['dataset_dir']}")
PY
    echo "==> Training ${cfg_tmp}"
    OUTPUT_DIR="${OUTPUT_DIR}" python3 -m src.train --config "${cfg_tmp}"
  done
else
  echo "==> SKIP_TRAIN=1, skip training and only regenerate table from existing runs"
fi

echo "==> Generating screenshot-style table"
python3 scripts/generate_table1_screenshot_1d.py \
  --outputs "${OUTPUT_DIR}" \
  --out_prefix "${OUTPUT_DIR}/table1_screenshot_format_1d" \
  --model3_label "${MODEL3_LABEL}" \
  --model3_arch "${MODEL3_ARCH}"

echo ""
echo "Done. Files:"
echo "  ${OUTPUT_DIR}/table1_screenshot_format_1d.csv"
echo "  ${OUTPUT_DIR}/table1_screenshot_format_1d.md"
echo "  ${OUTPUT_DIR}/table1_screenshot_format_1d.tex"
echo "  ${OUTPUT_DIR}/table1_screenshot_format_1d_runs_used.csv"
