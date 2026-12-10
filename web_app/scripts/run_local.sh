#!/usr/bin/env bash
# DermaScanAI web app on Linux/macOS.
#   scripts/run_local.sh           set up backend/.venv (first run) and start on http://127.0.0.1:${PORT:-8000}
#   scripts/run_local.sh demo      screen every photo in demo_images/ -> demo_results/demo_screening.csv
#   scripts/run_local.sh test      install the test tools and run pytest + ruff
set -euo pipefail
APP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND="$APP/backend"
VENV="$BACKEND/.venv"
PY="${PYTHON:-python3}"

if [ ! -x "$VENV/bin/python" ]; then
  echo "First run: creating $VENV"
  "$PY" -m venv "$VENV"
fi
VPY="$VENV/bin/python"
"$VPY" -c "import fastapi, uvicorn, cv2, onnxruntime, multipart" 2>/dev/null || "$VPY" -m pip install -q -r "$BACKEND/requirements.txt"

case "${1:-serve}" in
  test)
    "$VPY" -m pip install -q "pytest==8.*" "httpx==0.27.*" "ruff==0.7.*" "pypdf==5.*"
    cd "$BACKEND" && "$VPY" -m ruff check app tests tools ../scripts && "$VPY" -m pytest -q
    ;;
  demo)
    "$VPY" "$APP/scripts/fetch_weights.py"
    cd "$BACKEND" && DERMA_DB="${DERMA_DB:-/tmp/dermascanai_demo.db}" "$VPY" ../scripts/screen_demo_images.py "${@:2}"
    ;;
  serve)
    "$VPY" "$APP/scripts/fetch_weights.py" || echo "No model files: the app will start in demo mode."
    cd "$BACKEND"
    export DERMA_DB="${DERMA_DB:-$BACKEND/reports.db}"
    echo "DermaScanAI on http://127.0.0.1:${PORT:-8000}  (Ctrl+C to stop)"
    exec "$VPY" -m uvicorn app.main:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}"
    ;;
  *) echo "usage: $0 [serve|demo|test]"; exit 2 ;;
esac
