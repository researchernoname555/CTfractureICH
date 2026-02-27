#!/bin/bash
set -euo pipefail

if ! command -v sbatch >/dev/null 2>&1; then
  echo "ERROR: sbatch not found. Run this script on CLUSTER login node."
  exit 1
fi

PROJECT_ROOT="${PROJECT_ROOT:-$PROJECT_ROOT}"
VENV_PATH="${VENV_PATH:-$VENV_PATH}"
TORCH_HOME="${TORCH_HOME:-$TORCH_HOME}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
SEEDS="${SEEDS:-13 42 123 202 999}"
TOP_K="${TOP_K:-3}"
NUM_WORKERS_OVERRIDE="${NUM_WORKERS_OVERRIDE:-}"

PARTITION="${PARTITION:-gpu}"
CPUS_PER_TASK="${CPUS_PER_TASK:-8}"
MEMORY="${MEMORY:-32G}"
FAMILY_TIME="${FAMILY_TIME:-96:00:00}"
POST_TIME="${POST_TIME:-120:00:00}"

RUN_QUICKWINS="${RUN_QUICKWINS:-1}"
RUN_MEDIUM="${RUN_MEDIUM:-1}"
RUN_HARD_IF_NEEDED="${RUN_HARD_IF_NEEDED:-1}"
RUN_HARD_HNM_IF_NEEDED="${RUN_HARD_HNM_IF_NEEDED:-1}"
FORCE_HARD="${FORCE_HARD:-0}"

OUTPUT_1D="${OUTPUT_1D:-outputs_newdataset_ms1d_${RUN_TAG}}"
OUTPUT_2P5D="${OUTPUT_2P5D:-outputs_newdataset_ms2p5d_${RUN_TAG}}"

mkdir -p logs

join_by_colon() {
  local IFS=":"
  echo "$*"
}

submit_job() {
  local job_name="$1"
  local dependency_ids="$2"
  local time_limit="$3"
  local wrap_cmd="$4"
  local -a cmd=(
    sbatch
    --parsable
    --job-name "${job_name}"
    --partition "${PARTITION}"
    --gres gpu:1
    --cpus-per-task "${CPUS_PER_TASK}"
    --mem "${MEMORY}"
    --time "${time_limit}"
    --output "logs/${job_name}_%j.out"
  )
  if [ -n "${dependency_ids}" ]; then
    cmd+=(--dependency "afterok:${dependency_ids}")
  fi
  cmd+=(--wrap "${wrap_cmd}")
  "${cmd[@]}"
}

submit_family_job() {
  local mode="$1"
  local model="$2"
  local output_dir="$3"
  local dependency_ids="$4"
  local job_name="ms_${mode}_${model}_${RUN_TAG}"
  local wrap_cmd="cd '${PROJECT_ROOT}' && source ~/.bashrc && source '${VENV_PATH}/bin/activate' && export TORCH_HOME='${TORCH_HOME}' && export PYTHONUNBUFFERED=1 && export PYTHONPATH='${PROJECT_ROOT}' && export PROJECT_ROOT='${PROJECT_ROOT}' && export OUTPUT_DIR='${output_dir}' && export SEEDS='${SEEDS}' && export NUM_WORKERS_OVERRIDE='${NUM_WORKERS_OVERRIDE}' && bash scripts/supplementary/legacy/cluster_legacy/run_model_family_multiseed.sh '${mode}' '${model}'"
  submit_job "${job_name}" "${dependency_ids}" "${FAMILY_TIME}" "${wrap_cmd}"
}

echo "========================================"
echo "Submit newdataset multiseed progressive pipeline"
echo "RUN_TAG=${RUN_TAG}"
echo "SEEDS=${SEEDS}"
echo "OUTPUT_1D=${OUTPUT_1D}"
echo "OUTPUT_2P5D=${OUTPUT_2P5D}"
echo "========================================"

# Wave A: 1D (3 concurrent jobs)
job_a_resnet=$(submit_family_job "1d" "resnet50" "${OUTPUT_1D}" "")
job_a_vgg=$(submit_family_job "1d" "vgg16" "${OUTPUT_1D}" "")
job_a_conv=$(submit_family_job "1d" "convnext_tiny" "${OUTPUT_1D}" "")
deps_a=$(join_by_colon "${job_a_resnet}" "${job_a_vgg}" "${job_a_conv}")

echo "Submitted Wave A jobs:"
echo "  ${job_a_resnet} (1d/resnet50)"
echo "  ${job_a_vgg} (1d/vgg16)"
echo "  ${job_a_conv} (1d/convnext_tiny)"

# Wave B: 2.5D (3 concurrent jobs), starts after Wave A
job_b_resnet=$(submit_family_job "2p5d" "resnet50" "${OUTPUT_2P5D}" "${deps_a}")
job_b_vgg=$(submit_family_job "2p5d" "vgg16" "${OUTPUT_2P5D}" "${deps_a}")
job_b_conv=$(submit_family_job "2p5d" "convnext_tiny" "${OUTPUT_2P5D}" "${deps_a}")
deps_b=$(join_by_colon "${job_b_resnet}" "${job_b_vgg}" "${job_b_conv}")

echo "Submitted Wave B jobs (after Wave A):"
echo "  ${job_b_resnet} (2p5d/resnet50)"
echo "  ${job_b_vgg} (2p5d/vgg16)"
echo "  ${job_b_conv} (2p5d/convnext_tiny)"

# Phase 2-5 job, starts after Wave B
post_job_name="ms_post_${RUN_TAG}"
post_wrap_cmd="cd '${PROJECT_ROOT}' && source ~/.bashrc && source '${VENV_PATH}/bin/activate' && export TORCH_HOME='${TORCH_HOME}' && export PYTHONUNBUFFERED=1 && export PYTHONPATH='${PROJECT_ROOT}' && export PROJECT_ROOT='${PROJECT_ROOT}' && export NUM_WORKERS_OVERRIDE='${NUM_WORKERS_OVERRIDE}' && RUN_BASELINE=0 RUN_QUICKWINS='${RUN_QUICKWINS}' RUN_MEDIUM='${RUN_MEDIUM}' RUN_HARD_IF_NEEDED='${RUN_HARD_IF_NEEDED}' RUN_HARD_HNM_IF_NEEDED='${RUN_HARD_HNM_IF_NEEDED}' FORCE_HARD='${FORCE_HARD}' RUN_TAG='${RUN_TAG}' SEEDS='${SEEDS}' TOP_K='${TOP_K}' OUTPUT_1D='${OUTPUT_1D}' OUTPUT_2P5D='${OUTPUT_2P5D}' bash scripts/supplementary/legacy/cluster_legacy/run_newdataset_multiseed_progressive.sh"
job_post=$(submit_job "${post_job_name}" "${deps_b}" "${POST_TIME}" "${post_wrap_cmd}")

echo "Submitted post-baseline job (after Wave B): ${job_post}"
echo ""
echo "Track with:"
echo "  squeue -j ${job_a_resnet},${job_a_vgg},${job_a_conv},${job_b_resnet},${job_b_vgg},${job_b_conv},${job_post}"
echo "  tail -f logs/${post_job_name}_${job_post}.out"
echo ""
echo "Final outputs use RUN_TAG=${RUN_TAG}"
