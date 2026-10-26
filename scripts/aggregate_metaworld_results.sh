#!/usr/bin/env bash
# Aggregate completed runs using the Python environment's NumPy and Matplotlib.
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

# Default: all 15 tasks, seeds 0-4, local run directory, and no baseline.
# Add --compare-baseline for comparison_5v3 tables, curves, and the 3x5 task grid.
# Tasks and update counts come from train_configs/metaworld/ (--config-dir to override).
# Options such as --run-root, --seeds, --output-prefix, and --help are forwarded.
exec "${PYTHON:-python}" -u -m onedemo.analysis.metaworld.aggregate_results "$@"
