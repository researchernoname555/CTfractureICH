#!/bin/bash
set -euo pipefail

export TORCH_HOME="${TORCH_HOME:-$TORCH_HOME}"
export PYTHONUNBUFFERED=1

cd $PROJECT_ROOT
source $VENV_PATH/bin/activate

python3 -m src.train_two_stream --config configs/two_stream_best.yaml
