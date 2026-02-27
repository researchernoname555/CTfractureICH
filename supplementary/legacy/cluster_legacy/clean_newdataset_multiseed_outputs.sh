#!/bin/bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
DRY_RUN="${DRY_RUN:-1}"              # 1=list only, 0=delete
CANCEL_RUNNING="${CANCEL_RUNNING:-1}" # 1=scancel jobs with name prefix ms_
SCOPE="${SCOPE:-multiseed}"          # multiseed | all

cd "${PROJECT_ROOT}"

if [ "${CANCEL_RUNNING}" = "1" ] && command -v squeue >/dev/null 2>&1; then
  mapfile -t ms_jobs < <(squeue -u "${USER}" -h -o "%i %j" | awk '$2 ~ /^ms_/ {print $1}')
  if [ "${#ms_jobs[@]}" -gt 0 ]; then
    echo "Cancelling running/pending ms_ jobs: ${ms_jobs[*]}"
    if [ "${DRY_RUN}" = "0" ]; then
      scancel "${ms_jobs[@]}"
    fi
  else
    echo "No running/pending ms_ jobs to cancel"
  fi
fi

shopt -s nullglob

targets=()
if [ "${SCOPE}" = "all" ]; then
  targets=(
    output
    outputs
    outputs_*
    outputs_newdataset_*
    logs/*.out
    paper_tables/*.csv
    paper_tables/*.md
    paper_tables/*.tex
    paper_tables/*.json
  )
elif [ "${SCOPE}" = "multiseed" ]; then
  targets=(
    outputs_newdataset_ms1d_*
    outputs_newdataset_ms2p5d_*
    outputs_newdataset_ms2p5d_tta_*
    outputs_newdataset_ms2p5d_arch5_*
    outputs_newdataset_ms2p5d_arch5_tta_*
    outputs_newdataset_ms2p5d_hard_*
    outputs_newdataset_ms2p5d_hard_tta_*
    outputs_newdataset_ms2p5d_hard_hnm_*
    outputs_newdataset_ms2p5d_hard_hnm_tta_*
    logs/ms_*.out
    paper_tables/table1_subject_independent_rgbfix_miccai_ms_baseline_*
    paper_tables/table1_subject_independent_rgbfix_miccai_ms_tuned_*
    paper_tables/newdataset_ms2p5d_candidate_compare_*
    paper_tables/newdataset_ms_validation_*.json
    paper_tables/newdataset_ms_validation_1d_*.csv
    paper_tables/newdataset_ms_validation_2p5d_*.csv
    paper_tables/newdataset_ms_manifest_*.json
  )
else
  echo "ERROR: unsupported SCOPE=${SCOPE} (expected: multiseed | all)"
  exit 1
fi

if [ "${#targets[@]}" -eq 0 ]; then
  echo "No multiseed outputs/logs/tables matched"
  exit 0
fi

echo "Scope=${SCOPE}"
echo "Matched ${#targets[@]} paths for cleanup under ${PROJECT_ROOT}:"
for p in "${targets[@]}"; do
  echo "  ${p}"
done

if command -v du >/dev/null 2>&1; then
  echo ""
  echo "Total matched size:"
  du -sch "${targets[@]}" | tail -n 1 || true
fi

if [ "${DRY_RUN}" = "1" ]; then
  echo ""
  echo "DRY_RUN=1 -> no deletion performed"
  echo "Run with DRY_RUN=0 to delete"
  exit 0
fi

rm -rf -- "${targets[@]}"
echo "Cleanup completed"
