#!/usr/bin/env bash
# Run from an allocated cluster shell with the project's Python environment.
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:?Usage: bash scripts/check_synthetic.sh artifacts/new-check [cpu|cuda]}"
device="${2:-cpu}"
if [[ -e "$out" ]]; then
    echo "Choose a new output directory. Already exists: $out" >&2
    exit 2
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q
python -m waveform_sae.benchmark --config configs/smoke.toml --device "$device" --output "$out"
