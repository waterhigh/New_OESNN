#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_EXE="${PYTHON_EXE:-python}"

"${PYTHON_EXE}" "${SCRIPT_DIR}/run_paper_experiments.py" "$@"
