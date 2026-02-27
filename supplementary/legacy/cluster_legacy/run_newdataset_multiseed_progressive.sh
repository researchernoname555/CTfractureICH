#!/bin/bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/require_slurm_job.sh"

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "${PROJECT_ROOT}"

export PYTHONUNBUFFERED=1
export PYTHONPATH="${PROJECT_ROOT}"
export TORCH_HOME="${TORCH_HOME:-$TORCH_HOME}"

RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
SEEDS="${SEEDS:-13 42 123 202 999}"
TOP_K="${TOP_K:-3}"
VAL_SEED="${VAL_SEED:-42}"
VAL_MIN_POS="${VAL_MIN_POS:-2}"
VAL_MIN_NEG="${VAL_MIN_NEG:-2}"
MIN_SCORE_GAIN="${MIN_SCORE_GAIN:-0.01}"
MAX_F2_DROP="${MAX_F2_DROP:-0.03}"
MAX_PARALLEL_FAMILIES="${MAX_PARALLEL_FAMILIES:-3}"

RUN_BASELINE="${RUN_BASELINE:-1}"
RUN_QUICKWINS="${RUN_QUICKWINS:-1}"
RUN_MEDIUM="${RUN_MEDIUM:-1}"
RUN_HARD_IF_NEEDED="${RUN_HARD_IF_NEEDED:-1}"
RUN_HARD_HNM_IF_NEEDED="${RUN_HARD_HNM_IF_NEEDED:-1}"
FORCE_HARD="${FORCE_HARD:-0}"

OUTPUT_1D="${OUTPUT_1D:-outputs_newdataset_ms1d_${RUN_TAG}}"
OUTPUT_2P5D="${OUTPUT_2P5D:-outputs_newdataset_ms2p5d_${RUN_TAG}}"
OUT_TTA_QUICK="${OUT_TTA_QUICK:-outputs_newdataset_ms2p5d_tta_${RUN_TAG}}"
OUTPUT_MEDIUM="${OUTPUT_MEDIUM:-outputs_newdataset_ms2p5d_arch5_${RUN_TAG}}"
OUT_TTA_MEDIUM="${OUT_TTA_MEDIUM:-outputs_newdataset_ms2p5d_arch5_tta_${RUN_TAG}}"
OUTPUT_HARD="${OUTPUT_HARD:-outputs_newdataset_ms2p5d_hard_${RUN_TAG}}"
OUT_TTA_HARD="${OUT_TTA_HARD:-outputs_newdataset_ms2p5d_hard_tta_${RUN_TAG}}"
OUTPUT_HARD_HNM="${OUTPUT_HARD_HNM:-outputs_newdataset_ms2p5d_hard_hnm_${RUN_TAG}}"
OUT_TTA_HARD_HNM="${OUT_TTA_HARD_HNM:-outputs_newdataset_ms2p5d_hard_hnm_tta_${RUN_TAG}}"

BASELINE_MICCAI_PREFIX="paper_tables/table1_subject_independent_rgbfix_miccai_ms_baseline_${RUN_TAG}"
TUNED_MICCAI_PREFIX="paper_tables/table1_subject_independent_rgbfix_miccai_ms_tuned_${RUN_TAG}"
COMPARE_PREFIX="paper_tables/newdataset_ms2p5d_candidate_compare_${RUN_TAG}"
VALIDATION_JSON="paper_tables/newdataset_ms_validation_${RUN_TAG}.json"
VALIDATION_1D_CSV="paper_tables/newdataset_ms_validation_1d_${RUN_TAG}.csv"
VALIDATION_2P5D_CSV="paper_tables/newdataset_ms_validation_2p5d_${RUN_TAG}.csv"
MANIFEST_JSON="paper_tables/newdataset_ms_manifest_${RUN_TAG}.json"

mkdir -p paper_tables logs

if ! [[ "${MAX_PARALLEL_FAMILIES}" =~ ^[0-9]+$ ]] || [ "${MAX_PARALLEL_FAMILIES}" -lt 1 ]; then
  echo "ERROR: MAX_PARALLEL_FAMILIES must be an integer >= 1"
  exit 1
fi

CONFIGS_REQUIRED=(
  configs/benchmark_resnet50_1d_overall_newds.yaml
  configs/benchmark_resnet50_1d_skull_newds.yaml
  configs/benchmark_resnet50_1d_ich_newds.yaml
  configs/benchmark_vgg16_1d_overall_newds.yaml
  configs/benchmark_vgg16_1d_skull_newds.yaml
  configs/benchmark_vgg16_1d_ich_newds.yaml
  configs/benchmark_convnext_tiny_1d_overall_newds.yaml
  configs/benchmark_convnext_tiny_1d_skull_newds.yaml
  configs/benchmark_convnext_tiny_1d_ich_newds.yaml
  configs/benchmark_resnet50_2p5d_overall_newds.yaml
  configs/benchmark_resnet50_2p5d_skull_newds.yaml
  configs/benchmark_resnet50_2p5d_ich_newds.yaml
  configs/benchmark_vgg16_2p5d_overall_newds.yaml
  configs/benchmark_vgg16_2p5d_skull_newds.yaml
  configs/benchmark_vgg16_2p5d_ich_newds.yaml
  configs/benchmark_convnext_tiny_2p5d_overall_newds.yaml
  configs/benchmark_convnext_tiny_2p5d_skull_newds.yaml
  configs/benchmark_convnext_tiny_2p5d_ich_newds.yaml
)

WAVE_1D=(
  "resnet50_1d|configs/benchmark_resnet50_1d_overall_newds.yaml configs/benchmark_resnet50_1d_skull_newds.yaml configs/benchmark_resnet50_1d_ich_newds.yaml"
  "vgg16_1d|configs/benchmark_vgg16_1d_overall_newds.yaml configs/benchmark_vgg16_1d_skull_newds.yaml configs/benchmark_vgg16_1d_ich_newds.yaml"
  "convnext_tiny_1d|configs/benchmark_convnext_tiny_1d_overall_newds.yaml configs/benchmark_convnext_tiny_1d_skull_newds.yaml configs/benchmark_convnext_tiny_1d_ich_newds.yaml"
)

WAVE_2P5D=(
  "resnet50_2p5d|configs/benchmark_resnet50_2p5d_overall_newds.yaml configs/benchmark_resnet50_2p5d_skull_newds.yaml configs/benchmark_resnet50_2p5d_ich_newds.yaml"
  "vgg16_2p5d|configs/benchmark_vgg16_2p5d_overall_newds.yaml configs/benchmark_vgg16_2p5d_skull_newds.yaml configs/benchmark_vgg16_2p5d_ich_newds.yaml"
  "convnext_tiny_2p5d|configs/benchmark_convnext_tiny_2p5d_overall_newds.yaml configs/benchmark_convnext_tiny_2p5d_skull_newds.yaml configs/benchmark_convnext_tiny_2p5d_ich_newds.yaml"
)

run_family() {
  local family="$1"
  local output_dir="$2"
  shift 2
  local cfgs=("$@")
  echo "==> [${family}] output=${output_dir}"
  for cfg in "${cfgs[@]}"; do
    echo "==> [${family}] ${cfg}"
    OUTPUT_DIR="${output_dir}" SEEDS="${SEEDS}" bash scripts/run_single_multiseed.sh "${cfg}"
  done
  echo "==> [${family}] done"
}

run_wave() {
  local wave_name="$1"
  local output_dir="$2"
  shift 2
  local specs=("$@")
  local -a pids=()
  local failed=0

  echo "========================================"
  echo "Wave: ${wave_name}"
  echo "Output: ${output_dir}"
  echo "Max parallel families: ${MAX_PARALLEL_FAMILIES}"
  echo "========================================"

  for spec in "${specs[@]}"; do
    while [ "$(jobs -rp | wc -l | tr -d ' ')" -ge "${MAX_PARALLEL_FAMILIES}" ]; do
      sleep 5
    done
    IFS='|' read -r family cfg_line <<< "${spec}"
    read -r -a cfgs <<< "${cfg_line}"
    (
      run_family "${family}" "${output_dir}" "${cfgs[@]}"
    ) &
    pids+=("$!")
  done

  for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
      failed=1
    fi
  done
  if [ "${failed}" -ne 0 ]; then
    echo "ERROR: ${wave_name} failed."
    exit 1
  fi
}

run_selection() {
  local suffix="$1"
  python3 scripts/select_best_2p5d_candidate.py \
    --baseline "${OUTPUT_2P5D}/newdataset_table.csv" \
    --candidate "quickwins=${OUT_TTA_QUICK}/newdataset_tta_table.csv" \
    --candidate "medium=${OUT_TTA_MEDIUM}/newdataset_arch_upgrade_table.csv" \
    --candidate "hard=${OUT_TTA_HARD}/newdataset_hard_effort_table.csv" \
    --candidate "hard_hnm=${OUT_TTA_HARD_HNM}/newdataset_hard_effort_table.csv" \
    --min_score_gain "${MIN_SCORE_GAIN}" \
    --max_f2_drop "${MAX_F2_DROP}" \
    --out_csv "${COMPARE_PREFIX}_${suffix}.csv" \
    --out_json "${COMPARE_PREFIX}_${suffix}.json" \
    --out_md "${COMPARE_PREFIX}_${suffix}.md"
}

echo "========================================"
echo "Newdataset Multiseed + Progressive Tuning"
echo "========================================"
echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "RUN_TAG=${RUN_TAG}"
echo "SEEDS=${SEEDS}"
echo "TOP_K=${TOP_K}"
echo "OUTPUT_1D=${OUTPUT_1D}"
echo "OUTPUT_2P5D=${OUTPUT_2P5D}"
echo "========================================"

missing_cfg=0
for cfg in "${CONFIGS_REQUIRED[@]}"; do
  if [ ! -f "${cfg}" ]; then
    echo "ERROR: missing config ${cfg}"
    missing_cfg=1
  fi
done
if [ "${missing_cfg}" -ne 0 ]; then
  exit 1
fi

if [ "${RUN_BASELINE}" = "1" ]; then
  run_wave "A (1D)" "${OUTPUT_1D}" "${WAVE_1D[@]}"
  run_wave "B (2.5D)" "${OUTPUT_2P5D}" "${WAVE_2P5D[@]}"
else
  echo "==> RUN_BASELINE=0, skip baseline training waves"
fi

echo "==> Generating baseline tables"
python3 scripts/generate_table1_screenshot_1d.py \
  --outputs "${OUTPUT_1D}" \
  --out_prefix "${OUTPUT_1D}/table1_screenshot_format_1d" \
  --model3_label "model-3" \
  --model3_arch "convnext_tiny"

python3 scripts/generate_newdataset_table.py \
  --outputs "${OUTPUT_2P5D}" \
  --out_dir "${OUTPUT_2P5D}"

python3 scripts/generate_miccai_table1_subject_independent.py \
  --table_2p5d "${OUTPUT_2P5D}/newdataset_table.csv" \
  --table_1d "${OUTPUT_1D}/table1_screenshot_format_1d.csv" \
  --convnext_label_1d "model-3" \
  --out_prefix "${BASELINE_MICCAI_PREFIX}" \
  --latex_style "miccai"

if [ "${RUN_QUICKWINS}" = "1" ]; then
  echo "==> Phase 3: Quickwins"
  BASE_OUTPUT_DIR="${OUTPUT_2P5D}" \
  OUT_TTA="${OUT_TTA_QUICK}" \
  TOP_K="${TOP_K}" \
  VAL_SEED="${VAL_SEED}" \
  VAL_MIN_POS="${VAL_MIN_POS}" \
  VAL_MIN_NEG="${VAL_MIN_NEG}" \
  PROJECT_ROOT="${PROJECT_ROOT}" \
  bash scripts/supplementary/legacy/cluster_legacy/run_newdataset_tta_quickwins.sh
else
  echo "==> RUN_QUICKWINS=0, skip quickwins"
fi

if [ "${RUN_MEDIUM}" = "1" ]; then
  echo "==> Phase 3: Medium"
  OUTPUT_DIR="${OUTPUT_MEDIUM}" \
  OUT_TTA="${OUT_TTA_MEDIUM}" \
  SEEDS="${SEEDS}" \
  TOP_K="${TOP_K}" \
  VAL_SEED="${VAL_SEED}" \
  VAL_MIN_POS="${VAL_MIN_POS}" \
  VAL_MIN_NEG="${VAL_MIN_NEG}" \
  PROJECT_ROOT="${PROJECT_ROOT}" \
  bash scripts/supplementary/legacy/cluster_legacy/run_newdataset_arch_upgrade.sh
else
  echo "==> RUN_MEDIUM=0, skip medium"
fi

run_selection "prehard"
FINAL_SELECT_JSON="${COMPARE_PREFIX}_prehard.json"

MEDIUM_PASS=$(
python3 - <<PY
import pandas as pd
from pathlib import Path
p = Path("${COMPARE_PREFIX}_prehard.csv")
if not p.exists():
    print("0")
else:
    df = pd.read_csv(p)
    row = df[df["label"] == "medium"]
    if row.empty:
        print("0")
    else:
        print("1" if str(row.iloc[0]["passes_all"]).strip().lower() == "true" else "0")
PY
)

SHOULD_RUN_HARD=0
if [ "${FORCE_HARD}" = "1" ]; then
  SHOULD_RUN_HARD=1
elif [ "${RUN_HARD_IF_NEEDED}" = "1" ] && [ "${MEDIUM_PASS}" != "1" ]; then
  SHOULD_RUN_HARD=1
fi

if [ "${SHOULD_RUN_HARD}" = "1" ]; then
  echo "==> Phase 3: Hard (HNM=0)"
  OUTPUT_DIR="${OUTPUT_HARD}" \
  OUT_TTA="${OUT_TTA_HARD}" \
  SEEDS="${SEEDS}" \
  TOP_K="${TOP_K}" \
  HNM="0" \
  GLOBAL_THR_LOCK="0" \
  VAL_SEED="${VAL_SEED}" \
  VAL_MIN_POS="${VAL_MIN_POS}" \
  VAL_MIN_NEG="${VAL_MIN_NEG}" \
  PROJECT_ROOT="${PROJECT_ROOT}" \
  bash scripts/supplementary/legacy/cluster_legacy/run_newdataset_hard_effort.sh

  run_selection "hard0"
  FINAL_SELECT_JSON="${COMPARE_PREFIX}_hard0.json"

  NEED_HNM=$(
  python3 - <<PY
import pandas as pd
from pathlib import Path
p = Path("${COMPARE_PREFIX}_hard0.csv")
if not p.exists():
    print("1")
else:
    df = pd.read_csv(p)
    non_baseline = df[df["label"] != "baseline"]
    passed = non_baseline[non_baseline["passes_all"].astype(str).str.lower() == "true"]
    print("1" if passed.empty else "0")
PY
)

  if [ "${RUN_HARD_HNM_IF_NEEDED}" = "1" ] && [ "${NEED_HNM}" = "1" ]; then
    echo "==> Phase 3: Hard (HNM=1)"
    OUTPUT_DIR="${OUTPUT_HARD_HNM}" \
    OUT_TTA="${OUT_TTA_HARD_HNM}" \
    SEEDS="${SEEDS}" \
    TOP_K="${TOP_K}" \
    HNM="1" \
    GLOBAL_THR_LOCK="0" \
    VAL_SEED="${VAL_SEED}" \
    VAL_MIN_POS="${VAL_MIN_POS}" \
    VAL_MIN_NEG="${VAL_MIN_NEG}" \
    PROJECT_ROOT="${PROJECT_ROOT}" \
    bash scripts/supplementary/legacy/cluster_legacy/run_newdataset_hard_effort.sh

    run_selection "hard1"
    FINAL_SELECT_JSON="${COMPARE_PREFIX}_hard1.json"
  fi
else
  echo "==> Skip hard stage (SHOULD_RUN_HARD=0 | FORCE_HARD=${FORCE_HARD} | RUN_HARD_IF_NEEDED=${RUN_HARD_IF_NEEDED} | MEDIUM_PASS=${MEDIUM_PASS})"
fi

BEST_2P5D_TABLE=$(
python3 - <<PY
import json
from pathlib import Path
p = Path("${FINAL_SELECT_JSON}")
if not p.exists():
    raise SystemExit("Missing selection json")
obj = json.loads(p.read_text())
print(obj["selected_miccai"]["path"])
PY
)

echo "==> BEST_2P5D_TABLE=${BEST_2P5D_TABLE}"

python3 scripts/generate_miccai_table1_subject_independent.py \
  --table_2p5d "${BEST_2P5D_TABLE}" \
  --table_1d "${OUTPUT_1D}/table1_screenshot_format_1d.csv" \
  --convnext_label_1d "model-3" \
  --out_prefix "${TUNED_MICCAI_PREFIX}" \
  --latex_style "miccai"

python3 scripts/validate_newdataset_multiseed.py \
  --output_1d "${OUTPUT_1D}" \
  --output_2p5d "${OUTPUT_2P5D}" \
  --seeds "${SEEDS}" \
  --table_1d "${OUTPUT_1D}/table1_screenshot_format_1d.csv" \
  --table_2p5d "${OUTPUT_2P5D}/newdataset_table.csv" \
  --table_miccai "${TUNED_MICCAI_PREFIX}.csv" \
  --out_json "${VALIDATION_JSON}" \
  --out_csv_1d "${VALIDATION_1D_CSV}" \
  --out_csv_2p5d "${VALIDATION_2P5D_CSV}"

python3 - <<PY
import json
from pathlib import Path

payload = {
    "run_tag": "${RUN_TAG}",
    "seeds": "${SEEDS}",
    "top_k": int("${TOP_K}"),
    "outputs": {
        "output_1d": "${OUTPUT_1D}",
        "output_2p5d": "${OUTPUT_2P5D}",
        "quickwins_out": "${OUT_TTA_QUICK}",
        "medium_out": "${OUT_TTA_MEDIUM}",
        "hard_out": "${OUT_TTA_HARD}",
        "hard_hnm_out": "${OUT_TTA_HARD_HNM}",
    },
    "selection_json": "${FINAL_SELECT_JSON}",
    "best_2p5d_table": "${BEST_2P5D_TABLE}",
    "baseline_miccai_prefix": "${BASELINE_MICCAI_PREFIX}",
    "tuned_miccai_prefix": "${TUNED_MICCAI_PREFIX}",
    "validation_json": "${VALIDATION_JSON}",
}
Path("${MANIFEST_JSON}").write_text(json.dumps(payload, indent=2))
print("Wrote ${MANIFEST_JSON}")
PY

echo "========================================"
echo "Done"
echo "Baseline MICCAI: ${BASELINE_MICCAI_PREFIX}.{csv,md,tex}"
echo "Tuned MICCAI:    ${TUNED_MICCAI_PREFIX}.{csv,md,tex}"
echo "Candidate compare prefix: ${COMPARE_PREFIX}_*.{csv,json,md}"
echo "Manifest: ${MANIFEST_JSON}"
echo "========================================"
