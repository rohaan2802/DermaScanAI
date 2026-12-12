#!/usr/bin/env bash
# DermaScanAI Final (ONNX ViT). Mid pilot: ./web_app/run_app.sh
#   ./run_app.sh       Final web
#   ./run_app.sh test  Final pytest
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FINAL="$ROOT/final_model"
export DERMASCAN_HOME="$FINAL" PYTHONPATH="$FINAL/src"

if [[ "${1:-}" == "test" ]]; then
  cd "$FINAL"
  exec python -m pytest -q
fi

if [[ ! -f "$FINAL/models/encoder.onnx" ]]; then
  echo "Final encoder.onnx missing. Mid pilot: ./web_app/run_app.sh" >&2
  exit 1
fi
exec python -m dermascan.cli web --host 127.0.0.1 --port 8000
