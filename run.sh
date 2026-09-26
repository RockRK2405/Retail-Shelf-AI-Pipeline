#!/usr/bin/env bash
# One-command start: set up if needed, then run the pipeline.
#
#   ./run.sh            single-process mode (default)
#   ./run.sh micro      gateway + detector + grouping as separate services
#   ./run.sh demo       run the batch demo over sample_data/input
#   ./run.sh stop       stop everything
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

VENV="${ROOT}/.venv"
PY="${VENV}/bin/python"

ensure_env() {
  if [[ ! -x "${PY}" ]]; then
    echo "==> Creating virtual environment (.venv)"
    python3 -m venv "${VENV}"
    "${VENV}/bin/pip" install --upgrade pip --quiet
  fi

  if ! "${PY}" -c "import flask, ultralytics, cv2" >/dev/null 2>&1; then
    echo "==> Installing dependencies (this takes a few minutes the first time)"
    "${VENV}/bin/pip" install -r requirements-dev.txt
  fi

  # Ultralytics depends on the GUI build of OpenCV, and both OpenCV
  # distributions install into the same cv2/ directory. On a headless machine
  # (no libGL/libxcb) the import then fails. Reinstalling the headless build
  # alone fixes it; nothing here uses OpenCV's GUI functions.
  if ! "${PY}" -c "import cv2" >/dev/null 2>&1; then
    echo "==> OpenCV needs system GUI libraries; switching to the headless build"
    "${VENV}/bin/pip" uninstall -y --quiet opencv-python opencv-python-headless >/dev/null 2>&1 || true
    "${VENV}/bin/pip" install --quiet --no-deps opencv-python-headless
    "${PY}" -c "import cv2; print('    opencv (headless):', cv2.__version__)"
  fi

  if [[ ! -f "${ROOT}/models/yoloe-11s-seg-pf.pt" ]]; then
    echo "==> Downloading model weights"
    "${PY}" scripts/download_models.py
  fi
}

case "${1:-gateway}" in
  gateway|inproc|"")
    ensure_env
    ./scripts/services.sh start gateway
    echo
    echo "Open http://localhost:8000 in your browser."
    echo "Stop with: ./run.sh stop"
    ;;
  micro|http)
    ensure_env
    ./scripts/services.sh start micro
    echo
    echo "Open http://localhost:8000 in your browser."
    echo "Stop with: ./run.sh stop"
    ;;
  demo)
    ensure_env
    "${PY}" scripts/run_demo.py
    ;;
  test)
    ensure_env
    "${PY}" -m pytest tests/ -q
    ;;
  stop)
    ./scripts/services.sh stop
    ;;
  *)
    echo "usage: $0 {gateway|micro|demo|test|stop}" >&2
    exit 2
    ;;
esac
