#!/usr/bin/env bash
# Submit from the OneDemo repository root after activating the Python environment.
# Usage: sbatch scripts/train_metaworld.sbatch pick-place-v3 --seeds 1
#        sbatch scripts/train_metaworld.sbatch all
# Training uses CPUs. Supply any partition, account, or GPU resource flags
# required by your scheduler at submission time.
#SBATCH --job-name=onedemo-metaworld
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=36
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00

set -Eeuo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    ROOT="${SLURM_SUBMIT_DIR}"
else
    ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi

exec bash "${ROOT}/scripts/train_metaworld.sh" "$@"
