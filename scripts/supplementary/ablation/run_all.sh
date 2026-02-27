#!/bin/bash
set -euo pipefail

export TORCH_HOME="$TORCH_HOME"

echo "==> Running baseline_overall"
python3 -m src.train --config configs/baseline_overall.yaml

echo "==> Running extended benchmarks"
./scripts/run_benchmarks_extended.sh

echo "==> Summarizing results"
python3 scripts/summarize_runs.py --outputs outputs --out outputs/summary_extended.csv
