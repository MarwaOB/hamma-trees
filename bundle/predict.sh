#!/usr/bin/env bash
# env: DATA_DIR (test/ or the folder of test jpgs), TEST_CSV, WEIGHTS_DIR, OUT_CSV
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"  # deterministic cuBLAS
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -m hamma.predict --data "$DATA_DIR" --test-csv "$TEST_CSV" \
  --weights "${WEIGHTS_DIR:-$HERE/weights}" --out "$OUT_CSV" --config "$HERE/config.json"
