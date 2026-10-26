#!/usr/bin/env bash
# Generate least-motion demonstrations and replay videos for Meta-World tasks.
set -Eeuo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/generate_metaworld_references.sh TASK [TASK ...] [OPTIONS]
       scripts/generate_metaworld_references.sh all [OPTIONS]

Examples:
  scripts/generate_metaworld_references.sh pick-place-v3
  scripts/generate_metaworld_references.sh pick-place-v3 push-v3
  scripts/generate_metaworld_references.sh all --workers 3

Activate the onedemo-metaworld environment first, or set PYTHON to its executable.
"all" selects the 15 benchmark tasks. Each task compares 50 initializations by default.
Outputs: data/metaworld/<env-name>/{reference.npz,reference.mp4,selection_report.json}
Existing outputs at those paths are overwritten.

Extra options are forwarded to the Python selector, including:
  --task-count N       Number of candidates per task (default: 50)
  --benchmark-seed N   MT1 benchmark seed (default: 0)
  --workers N         Concurrent task-selection workers (default: 3)
  --output-dir PATH   Output root (default: data/metaworld)
  --no-video          Skip replay videos
  --camera NAME       Video camera (default: corner)
EOF
}

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    usage
    exit 0
fi

tasks=()
while [[ $# -gt 0 && "$1" != -* ]]; do
    tasks+=("$1")
    shift
done
if [[ ${#tasks[@]} -eq 0 ]]; then
    usage >&2
    exit 2
fi

task_args=()
if [[ "${tasks[0]}" == "all" ]]; then
    if [[ ${#tasks[@]} -ne 1 ]]; then
        echo 'Use "all" alone, or specify individual task names.' >&2
        exit 2
    fi
else
    for task in "${tasks[@]}"; do
        if [[ "$task" == "all" ]]; then
            echo 'Use "all" alone, or specify individual task names.' >&2
            exit 2
        fi
    done
    task_args=(--tasks "${tasks[@]}")
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

exec "${PYTHON:-python}" -u -m onedemo.backends.metaworld.select_least_motion_references \
    "${task_args[@]}" "$@"
