#!/bin/bash
set -euo pipefail

LOCAL_ROOT="${LOCAL_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
REMOTE_USER_HOST="${REMOTE_USER_HOST:-<user>@<cluster_host>}"
REMOTE_ROOT="${REMOTE_ROOT:-$PROJECT_ROOT}"
SYNC_MODE="${SYNC_MODE:-changed}"   # changed | all
DRY_RUN="${DRY_RUN:-0}"             # 1 = rsync --dry-run
LIST_ONLY="${LIST_ONLY:-0}"         # 1 = show files and exit
STAMP_FILE="${STAMP_FILE:-${LOCAL_ROOT}/.last_cluster_sync}"
FILES="${FILES:-}"                  # space-separated relative paths
FILES_FILE="${FILES_FILE:-}"        # text file of relative paths (one per line)

echo "Syncing code to CLUSTER"
echo "  LOCAL_ROOT=${LOCAL_ROOT}"
echo "  REMOTE=${REMOTE_USER_HOST}:${REMOTE_ROOT}"
echo "  SYNC_MODE=${SYNC_MODE}"

_should_skip() {
  local rel="$1"
  case "$rel" in
    .git/*|.venv/*|venv/*|__pycache__/*|*.pyc) return 0 ;;
    dataset/*|old_dataset/*|output/*|outputs/*|outputs_*/*|logs/*|grad-cam_result/*) return 0 ;;
    *.pt|*.pth|*.ckpt|*.onnx|*.safetensors|*.bin|*.h5|*.hdf5|*.npy|*.npz) return 0 ;;
    *.jpg|*.jpeg|*.png|*.gif|*.webp|*.zip|*.tar|*.gz|*.7z) return 0 ;;
  esac
  return 1
}

_collect_files() {
  local out_file="$1"
  : > "${out_file}"

  if [[ -n "${FILES_FILE}" ]]; then
    if [[ ! -f "${FILES_FILE}" ]]; then
      echo "FILES_FILE not found: ${FILES_FILE}" >&2
      exit 1
    fi
    while IFS= read -r rel; do
      [[ -z "${rel}" ]] && continue
      if [[ -f "${LOCAL_ROOT}/${rel}" ]] && ! _should_skip "${rel}"; then
        printf '%s\n' "${rel}" >> "${out_file}"
      fi
    done < "${FILES_FILE}"
    return
  fi

  if [[ -n "${FILES}" ]]; then
    for rel in ${FILES}; do
      if [[ -f "${LOCAL_ROOT}/${rel}" ]] && ! _should_skip "${rel}"; then
        printf '%s\n' "${rel}" >> "${out_file}"
      fi
    done
    return
  fi

  if [[ "${SYNC_MODE}" == "all" ]]; then
    # Full code sync (still excludes models/datasets via _should_skip)
    while IFS= read -r -d '' file; do
      local rel="${file#${LOCAL_ROOT}/}"
      if ! _should_skip "${rel}"; then
        printf '%s\n' "${rel}" >> "${out_file}"
      fi
    done < <(find "${LOCAL_ROOT}" -type f -print0)
    return
  fi

  # Changed-only sync: use timestamp file if available.
  if [[ -f "${STAMP_FILE}" ]]; then
    while IFS= read -r -d '' file; do
      local rel="${file#${LOCAL_ROOT}/}"
      if ! _should_skip "${rel}"; then
        printf '%s\n' "${rel}" >> "${out_file}"
      fi
    done < <(find "${LOCAL_ROOT}" -type f -newer "${STAMP_FILE}" -print0)
  else
    # First run without stamp: sync common code/docs paths only.
    local default_paths=(
      src
      scripts
      configs
      README.md
      requirements.txt
      CLUSTER_*.md
      MULTI*.md
      agent.md
    )
    (
      cd "${LOCAL_ROOT}"
      find "${default_paths[@]}" -type f 2>/dev/null | while IFS= read -r rel; do
        if ! _should_skip "${rel}"; then
          printf '%s\n' "${rel}" >> "${out_file}"
        fi
      done
    )
  fi
}

tmp_files="$(mktemp)"
trap 'rm -f "${tmp_files}"' EXIT
_collect_files "${tmp_files}"

sort -u "${tmp_files}" -o "${tmp_files}"
file_count="$(wc -l < "${tmp_files}" | tr -d ' ')"

if [[ "${file_count}" == "0" ]]; then
  echo "No files to sync."
  exit 0
fi

echo "Files to sync (${file_count}):"
cat "${tmp_files}"

if [[ "${LIST_ONLY}" == "1" ]]; then
  echo "LIST_ONLY=1, skip rsync."
  exit 0
fi

rsync_opts=(-av --progress --files-from="${tmp_files}")
if [[ "${DRY_RUN}" == "1" ]]; then
  rsync_opts+=(--dry-run --itemize-changes)
fi

rsync "${rsync_opts[@]}" \
  "${LOCAL_ROOT}/" \
  "${REMOTE_USER_HOST}:${REMOTE_ROOT}/"

if [[ "${DRY_RUN}" != "1" ]]; then
  touch "${STAMP_FILE}"
  echo "Updated stamp: ${STAMP_FILE}"
fi

echo "Done"
