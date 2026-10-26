#!/usr/bin/env bash
# Train Meta-World tasks sequentially using their JSON experiment configs.
set -Eeuo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/train_metaworld.sh TASK [TASK ...] [--seeds SEED ...] [TRAIN_OPTIONS]
       scripts/train_metaworld.sh all [--seeds SEED ...] [TRAIN_OPTIONS]

Examples:
  scripts/train_metaworld.sh pick-place-v3 --seeds 1
  scripts/train_metaworld.sh pick-place-v3 --seeds 1 2 3 4
  scripts/train_metaworld.sh pick-place-v3 push-v3 --seeds 0 1
  scripts/train_metaworld.sh pick-place-v3 --seeds 17
  scripts/train_metaworld.sh all
  scripts/train_metaworld.sh all --seeds 1 --dry-run

Activate onedemo-metaworld first, or set PYTHON to its Python executable.
"all" selects every task config in train_configs/metaworld/ (15 tasks).
Seeds may be non-negative integers; the default is 0 1 2 3 4.
Runs execute sequentially and stop on the first failure.
Each run loads its training settings and output path from the task's JSON config.
Existing run directories are preserved; training refuses to overwrite them.

Training options after the tasks/seeds are forwarded to every run, for example:
  --dry-run           Print settings without starting training
  --num-workers N     Override the config's worker count
  --output-dir PATH   Override the output root (relative to the repository root)
  --no-track          Disable SwanLab tracking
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

seeds=(0 1 2 3 4)
if [[ "${1:-}" == "--seeds" ]]; then
    shift
    seeds=()
    while [[ $# -gt 0 && "$1" != -* ]]; do
        if [[ ! "$1" =~ ^(0|[1-9][0-9]*)$ ]]; then
            echo "Invalid seed: $1. Choose a non-negative integer without leading zeros." >&2
            exit 2
        fi
        seeds+=("$1")
        shift
    done
    if [[ ${#seeds[@]} -eq 0 ]]; then
        echo '--seeds requires at least one non-negative integer.' >&2
        exit 2
    fi
fi
if [[ "${1:-}" == "--" ]]; then
    shift
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

if [[ "${tasks[0]}" == "all" && ${#tasks[@]} -eq 1 ]]; then
    tasks=()
    for config in train_configs/metaworld/*.json; do
        [[ -f "${config}" ]] || continue
        task="${config##*/}"
        tasks+=("${task%.json}")
    done
fi

if [[ ${#tasks[@]} -eq 0 ]]; then
    echo 'No Meta-World training configs found.' >&2
    exit 2
fi

declare -A seen_tasks=() seen_seeds=()
for task in "${tasks[@]}"; do
    if [[ ! "$task" =~ ^[a-z0-9]+(-[a-z0-9]+)*-v3$ || ! -f "train_configs/metaworld/${task}.json" ]]; then
        echo "Unknown task: ${task}. Use a configured environment name, or 'all' alone." >&2
        exit 2
    fi
    if [[ -n "${seen_tasks[$task]:-}" ]]; then
        echo "Duplicate task: ${task}" >&2
        exit 2
    fi
    seen_tasks[$task]=1
done
for seed in "${seeds[@]}"; do
    if [[ -n "${seen_seeds[$seed]:-}" ]]; then
        echo "Duplicate seed: ${seed}" >&2
        exit 2
    fi
    seen_seeds[$seed]=1
done

for option in "$@"; do
    case "${option}" in
        --config|--config=*|--task-config|--task-config=*|--seed|--seed=*|--seeds|--seeds=*)
            echo 'Specify tasks and --seeds before the forwarded training options.' >&2
            exit 2
            ;;
        --run-name|--run-name=*|--resume|--resume=*|--checkpoint|--checkpoint=*)
            if [[ $(( ${#tasks[@]} * ${#seeds[@]} )) -gt 1 ]]; then
                echo "${option} can only be used when selecting one task and one seed." >&2
                exit 2
            fi
            ;;
    esac
done

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

for task in "${tasks[@]}"; do
    for seed in "${seeds[@]}"; do
        echo "Training task=${task} seed=${seed} config=train_configs/metaworld/${task}.json" >&2
        "${PYTHON:-python}" -u -m onedemo.backends.metaworld.train \
            --config "train_configs/metaworld/${task}.json" --seed "${seed}" "$@"
    done
done
