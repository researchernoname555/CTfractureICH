#!/bin/bash
set -euo pipefail

LOCAL_ROOT="${LOCAL_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
REMOTE_USER_HOST="${REMOTE_USER_HOST:-<user>@<cluster_host>}"
REMOTE_ROOT="${REMOTE_ROOT:-$PROJECT_ROOT}"
RESULT_DIR="${RESULT_DIR:-outputs_newdataset_table1_1d_*}"

mkdir -p "${LOCAL_ROOT}/outputs_legacy"

echo "Syncing results from CLUSTER"
echo "  REMOTE=${REMOTE_USER_HOST}:${REMOTE_ROOT}/${RESULT_DIR}"
echo "  LOCAL=${LOCAL_ROOT}/outputs_legacy/"

rsync -av --progress \
  "${REMOTE_USER_HOST}:${REMOTE_ROOT}/${RESULT_DIR}" \
  "${LOCAL_ROOT}/outputs_legacy/"

echo "Done"
