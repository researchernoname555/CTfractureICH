#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REMOTE_USER_HOST="${REMOTE_USER_HOST:-<user>@<cluster_host>}"
REMOTE_ROOT="${REMOTE_ROOT:-$PROJECT_ROOT}"
REMOTE_USER="${REMOTE_USER:-${REMOTE_USER_HOST%@*}}"
MANIFEST="${MANIFEST:-${ROOT_DIR}/scripts/supplementary/legacy/cluster_legacy/files_table1_1d.txt}"

usage() {
  cat <<EOF
Usage:
  bash scripts/supplementary/legacy/cluster_legacy/short_table1_1d.sh upload [--list]
  bash scripts/supplementary/legacy/cluster_legacy/short_table1_1d.sh submit
  bash scripts/supplementary/legacy/cluster_legacy/short_table1_1d.sh status
  bash scripts/supplementary/legacy/cluster_legacy/short_table1_1d.sh logs <JOB_ID>
  bash scripts/supplementary/legacy/cluster_legacy/short_table1_1d.sh fetch [RESULT_DIR_GLOB]

Env override (optional):
  REMOTE_USER_HOST=${REMOTE_USER_HOST}
  REMOTE_ROOT=${REMOTE_ROOT}
  MODEL3_LABEL=model-3
  DATASET_BASE=${REMOTE_ROOT}/dataset
  OUTPUT_DIR=outputs_newdataset_table1_1d_<timestamp>
EOF
}

cmd="${1:-}"
case "${cmd}" in
  upload)
    list_only=0
    if [[ "${2:-}" == "--list" ]]; then
      list_only=1
    fi
    FILES_FILE="${MANIFEST}" \
    LIST_ONLY="${list_only}" \
    REMOTE_USER_HOST="${REMOTE_USER_HOST}" \
    REMOTE_ROOT="${REMOTE_ROOT}" \
    bash "${ROOT_DIR}/scripts/supplementary/legacy/cluster_legacy/sync_to_cluster.sh"
    ;;

  submit)
    MODEL3_LABEL="${MODEL3_LABEL:-model-3}"
    DATASET_BASE="${DATASET_BASE:-${REMOTE_ROOT}/dataset}"
    OUTPUT_DIR="${OUTPUT_DIR:-outputs_newdataset_table1_1d_$(date +%Y%m%d_%H%M%S)}"
    ssh -Y "${REMOTE_USER_HOST}" \
      "cd '${REMOTE_ROOT}' && mkdir -p logs && MODEL3_LABEL='${MODEL3_LABEL}' DATASET_BASE='${DATASET_BASE}' OUTPUT_DIR='${OUTPUT_DIR}' sbatch scripts/supplementary/legacy/cluster_legacy/train_table1_1d_model3.slurm"
    ;;

  status)
    ssh -Y "${REMOTE_USER_HOST}" "squeue -u '${REMOTE_USER}'"
    ;;

  logs)
    job_id="${2:-}"
    if [[ -z "${job_id}" ]]; then
      echo "Missing JOB_ID"
      usage
      exit 1
    fi
    ssh -Y "${REMOTE_USER_HOST}" "tail -f '${REMOTE_ROOT}/logs/table1_1d_${job_id}.out'"
    ;;

  fetch)
    result_dir="${2:-outputs_newdataset_table1_1d_*}"
    RESULT_DIR="${result_dir}" \
    REMOTE_USER_HOST="${REMOTE_USER_HOST}" \
    REMOTE_ROOT="${REMOTE_ROOT}" \
    bash "${ROOT_DIR}/scripts/supplementary/legacy/cluster_legacy/sync_from_cluster.sh"
    ;;

  *)
    usage
    exit 1
    ;;
esac
