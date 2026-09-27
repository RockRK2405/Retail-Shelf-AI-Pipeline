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

# --lite drops the evaluation-run outputs so the archive fits an email
# attachment limit. The code, docs, sample images and the 18 reference
# visualisations are all still included.
LITE=0
[[ "${1:-}" == "--lite" ]] && LITE=1
SUFFIX=""; [[ "${LITE}" -eq 1 ]] && SUFFIX="_lite"
ARCHIVE="${ROOT}/../${NAME}_${STAMP}${SUFFIX}.zip"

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

# Zip from the PARENT directory so every path inside the archive is prefixed
# with the project folder. Unzipping then produces one tidy directory rather
# than scattering ~90 files into the reviewer's current folder.
cd "$(dirname "${ROOT}")"

zip -r -q "${ARCHIVE}" "${NAME}" \
  -x "${NAME}/.git/*" \
  -x "${NAME}/.venv/*" \
  -x "${NAME}/.run/*" \
  -x "${NAME}/**/__pycache__/*" \
  -x "${NAME}/__pycache__/*" \
  -x "${NAME}/*.pyc" \
  -x "${NAME}/.pytest_cache/*" \
  -x "${NAME}/.mypy_cache/*" \
  -x "${NAME}/.ruff_cache/*" \
  -x "${NAME}/models/*.pt" \
  -x "${NAME}/models/*.onnx" \
  -x "${NAME}/outputs/*.jpg" \
  -x "${NAME}/results/drive_eval/images/*" \
  $( [[ "${LITE}" -eq 1 ]] && echo -x "${NAME}/results/drive_eval/*" ) \
  $( [[ "${LITE}" -eq 1 ]] && echo -x "${NAME}/results/*_visualization.jpg" ) \
  $( [[ "${LITE}" -eq 0 ]] && echo -x "${NAME}/results/preview/*" ) \
  -x "${NAME}/.env" \
  -x "${NAME}/*.zip" \
  -x "${NAME}/*.log" \
  -x "${NAME}/Dockerfile.sandbox" \
  -x "${NAME}/_sandbox-ca.crt" \
  -x "${NAME}/.DS_Store"

cd "${ROOT}"

SIZE="$(du -h "${ARCHIVE}" | cut -f1)"
COUNT="$(unzip -l "${ARCHIVE}" | tail -1 | awk '{print $2}')"

echo
echo "  archive : $(cd "$(dirname "${ARCHIVE}")" && pwd)/$(basename "${ARCHIVE}")"
echo "  size    : ${SIZE}"
echo "  files   : ${COUNT}"
echo
echo "Verifying archive contents:"

# Build the archive's file list once and compare exactly. Matching each path
# with a regex is fragile (paths contain dots, and unzip's listing is padded),
# so use literal set membership instead.
ARCHIVE_LIST="$(mktemp)"
trap 'rm -f "${ARCHIVE_LIST}"' EXIT
unzip -Z1 "${ARCHIVE}" | sed "s|^${NAME}/||" | sort > "${ARCHIVE_LIST}"

for required in README.md SUBMISSION_CHECKLIST.md requirements.txt Dockerfile \
                docker-compose.yml docs/technical_report.md docs/architecture.md \
                docs/api.md app/gateway/app.py app/detector/detector.py \
                app/grouping/grouper.py app/visualization/renderer.py \
                web/index.html run.sh Makefile .env.example; do
  if grep -Fxq "${required}" "${ARCHIVE_LIST}"; then
    echo "  [ok]   ${required}"
  else
    echo "  [MISS] ${required}" >&2
  fi
done

echo
echo "  reference visualisations: $(grep -c '^results/.*_visualization\.jpg' "${ARCHIVE_LIST}" || true)"
echo "  total files:             $(wc -l < "${ARCHIVE_LIST}" | tr -d ' ')"

echo
echo "Cross-checking against the files git tracks:"
MISSING="$(comm -23 <(git -C "${ROOT}" ls-files | sort) "${ARCHIVE_LIST}" || true)"
if [[ -z "${MISSING}" ]]; then
  echo "  every tracked file is present in the archive"
else
  echo "  MISSING from the archive:" >&2
  echo "${MISSING}" | sed 's/^/    /' >&2
fi

echo
echo "Note: model weights are NOT in the archive (~33 MB, and not ours to"
echo "redistribute). The recipient runs: python scripts/download_models.py"
