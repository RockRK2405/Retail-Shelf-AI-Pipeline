#!/usr/bin/env bash
# Build the submission archive in the parent directory.
#
# Includes: source, tests, docs, web UI, sample inputs AND the generated
# visualisations (the assignment asks for output images to be part of the
# solution).
#
# Excludes: .git, .venv, __pycache__, model weights (~33 MB, re-downloadable
# with scripts/download_models.py), runtime artefacts and local config.
#
# The project directory is left untouched and fully runnable.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME="$(basename "${ROOT}")"
STAMP="$(date +%Y%m%d)"
ARCHIVE="${ROOT}/../${NAME}_${STAMP}.zip"

cd "${ROOT}"

command -v zip >/dev/null 2>&1 || {
  echo "error: 'zip' is not installed." >&2
  echo "  Debian/Ubuntu: sudo apt-get install zip" >&2
  echo "  macOS:         zip ships with the OS" >&2
  echo "  Windows:       right-click the folder -> Send to -> Compressed folder" >&2
  exit 1
}

echo "Verifying the project still works before packaging..."
if [[ -x .venv/bin/python ]]; then
  .venv/bin/python -m pytest tests/ -q >/dev/null 2>&1 \
    && echo "  tests pass" \
    || { echo "  WARNING: tests are failing -- packaging anyway" >&2; }
fi

rm -f "${ARCHIVE}"
echo "Building ${ARCHIVE}"

zip -r -q "${ARCHIVE}" . \
  -x '.git/*' \
  -x '.git' \
  -x '.venv/*' \
  -x '.run/*' \
  -x '*/__pycache__/*' \
  -x '__pycache__/*' \
  -x '*.pyc' \
  -x '.pytest_cache/*' \
  -x '.mypy_cache/*' \
  -x '.ruff_cache/*' \
  -x 'models/*.pt' \
  -x 'models/*.onnx' \
  -x 'outputs/*.jpg' \
  -x '.env' \
  -x '*.zip' \
  -x '*.log' \
  -x 'Dockerfile.sandbox' \
  -x '_sandbox-ca.crt' \
  -x '.DS_Store'

SIZE="$(du -h "${ARCHIVE}" | cut -f1)"
COUNT="$(unzip -l "${ARCHIVE}" | tail -1 | awk '{print $2}')"

echo
echo "  archive : $(cd "$(dirname "${ARCHIVE}")" && pwd)/$(basename "${ARCHIVE}")"
echo "  size    : ${SIZE}"
echo "  files   : ${COUNT}"
echo
echo "Sanity check -- these must all be present:"
for required in README.md SUBMISSION_CHECKLIST.md requirements.txt Dockerfile \
                docker-compose.yml docs/technical_report.md docs/architecture.md \
                docs/api.md app/gateway/app.py web/index.html; do
  if unzip -l "${ARCHIVE}" | grep -q " ${required}$"; then
    echo "  [ok]   ${required}"
  else
    echo "  [MISS] ${required}" >&2
  fi
done

echo
echo "Sample visualisations included:"
unzip -l "${ARCHIVE}" | grep -c "sample_data/output/.*_visualization.jpg" \
  | xargs -I{} echo "  {} annotated image(s)"

echo
echo "Note: model weights are NOT in the archive (~33 MB, and not ours to"
echo "redistribute). The recipient runs: python scripts/download_models.py"
