#!/bin/bash
set -euo pipefail

# Block accidental execution on frontend/login nodes.
# Use ALLOW_NO_SLURM=1 only for explicit local debugging.
if [ -z "${SLURM_JOB_ID:-}" ] && [ "${ALLOW_NO_SLURM:-0}" != "1" ]; then
  cat >&2 <<'EOF'
ERROR: This script must run inside a Slurm job (sbatch/srun), not on frontend/login node.
If you really need local debug, set ALLOW_NO_SLURM=1 explicitly.
EOF
  exit 2
fi
