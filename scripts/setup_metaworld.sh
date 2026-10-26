#!/usr/bin/env bash
# Run inside a new environment created from environment-metaworld.yml.
set -Eeuo pipefail
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    echo 'Usage: bash scripts/setup_metaworld.sh'
    echo 'Activate a fresh Python 3.10 environment first. Installs pinned dependencies and editable OneDemo.'
    exit 0
fi
if [[ $# -ne 0 ]]; then
    echo 'Unexpected arguments; use --help.' >&2
    exit 2
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
PYTHON_BIN="${PYTHON:-python}"
"${PYTHON_BIN}" -c 'import sys, platform; assert sys.version_info[:2] == (3, 10), "Use Python 3.10"; assert sys.platform == "linux" and platform.machine() == "x86_64", "The reproduction environment targets Linux x86_64"'
"${PYTHON_BIN}" -m pip install 'pip==26.1.2' 'setuptools==69.5.1' 'wheel==0.47.0'
"${PYTHON_BIN}" -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.7.1+cu128'
"${PYTHON_BIN}" -m pip install -r requirements/metaworld.txt
"${PYTHON_BIN}" -m pip check
"${PYTHON_BIN}" scripts/verify_metaworld_install.py --smoke
