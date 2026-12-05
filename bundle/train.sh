#!/usr/bin/env bash
# env: DATA_DIR (train_videos/, train_videos.csv, classes.csv), OUT_DIR, SEED
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT_DIR"
exec "${PYTHON:-python}" -m hamma.train --data "$DATA_DIR" --out "$OUT_DIR" --seed "${SEED:-0}" \
  --config "$HERE/config.json" --base "$HERE/base" ${HAMMA_CACHE:+--cache "$HAMMA_CACHE"}
