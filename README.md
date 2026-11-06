# OneDemo

OneDemo learns how to replay a reference demonstration using Option-PPO. The policy adjusts phase durations and Cartesian residual warps so the demonstration can adapt to new initializations.

This release contains the complete workflow for **15 MetaWorld V3 tasks**: scripted reference collection and selection, training, checkpoint evaluation, and result aggregation. Each task uses one reference selected from 50 scripted candidates. The default experiment runs five training seeds per task, for 75 runs in total.

The **nine-task DexMimicGen pipeline** is also available: bimanual replay,
Option-PPO training and evaluation, image-dataset generation, and downstream
BC-RNN entry points. It uses a separate simulator environment. See the
[DexMimicGen guide](docs/DEXMIMICGEN.md) for setup, preserved reference choices,
commands, and validation status. Its nine single-demo reference extracts and
checkpoint provenance are in [data/dexmimicgen/references](data/dexmimicgen/references/README.md);
the bundle follows the official dataset card's CC BY-NC-SA 4.0 terms and
documents the different license label in the upstream GitHub README.

## Installation

From the repository root, create a fresh environment and install the pinned dependencies:

```bash
conda env create -f environment-metaworld.yml
conda activate onedemo-metaworld
bash scripts/setup_metaworld.sh
```

The tested environment is Linux x86_64 with Python 3.10.20, PyTorch 2.7.1+cu128, NumPy 1.23.3, and MuJoCo 3.3.0. MetaWorld is pinned to commit `59fc34d7768af9785e4688c3e1db671424f4a6c3`; no external MetaWorld patches are required. See the [installation guide](docs/INSTALL.md) for system libraries, rendering, and version verification.

Keep the checkout available and run the examples from its root: installation is editable, and task configurations and workflow scripts are repository files.

## Try one short run

Select the least-motion successful reference for pick-place, then run one training update with two training episodes and two episodes per evaluation:

```bash
bash scripts/generate_metaworld_references.sh pick-place-v3 --no-video
bash scripts/train_metaworld.sh pick-place-v3 --seeds 0 \
  --num-updates 1 --episodes-per-update 2 --num-workers 1 \
  --eval-episodes 2 --no-track --output-dir runs/install_smoke
```

Reference selection evaluates 50 scripted candidates. It writes `data/metaworld/pick-place-v3/reference.npz` and `selection_report.json`. Training writes checkpoints and `training_summary.json` under:

```text
runs/install_smoke/metaworld_pick_place_v3_disjoint_option_ppo_200k_s0/
```

The run directory name retains the experiment's `200k` label even when the budget is overridden. This command is an installation check; use the full settings below for reproduction. Existing training directories are not overwritten.

## Reproduce the full experiment

On a fresh checkout with no generated references or completed runs:

```bash
bash scripts/generate_metaworld_references.sh all --no-video
bash scripts/train_metaworld.sh all --seeds 0 1 2 3 4 --no-track
bash scripts/aggregate_metaworld_results.sh
```

The training launcher runs tasks and seeds sequentially, using 32 simulator workers within each run. The configs specify 16 PPO updates and task-specific episode counts targeting approximately 200,000 training control steps per run. Evaluation and reference collection steps are separate from that training count.

Runs are saved under `runs/metaworld_15tasks_option_ppo_200k_u16_least_motion/`. Aggregation writes tables, a JSON report, and PNG/PDF learning curves to its `results/` directory. To also plot the included three-seed MoDem reproduction results:

```bash
bash scripts/aggregate_metaworld_results.sh --compare-baseline
```

The saved MoDem baseline uses **MetaWorld V2**, while OneDemo uses **MetaWorld V3**. The comparison uses the saved baseline reports; this command does not train MoDem.

The [reproduction guide](docs/REPRODUCING.md) covers one-task experiments, checkpoint evaluation with matching controller settings, resuming training, subset aggregation, output formats, and the exact seed protocol.

## Compute requirements

Training and policy inference in this MetaWorld implementation run on the CPU. A GPU is useful for EGL video rendering; `--no-video` skips that requirement for reference selection. The pinned installer still installs the CUDA 12.8 PyTorch build used for reproduction.

- A short installation check can use one simulator worker.
- The default experiment uses 32 workers. The supplied Slurm template requests 36 CPU cores and 64 GB RAM; these are allocation settings, not measured minimum requirements.
- The 75 runs execute sequentially. Plan for hours for a complete sweep; runtime depends on the CPU and worker count. Evaluation adds 1,700 episodes per run, including the zero-residual ablation.
- The tested environment occupies about 6.9 GiB, excluding download caches. The reproduced 75-run directory occupies about 642 MiB; videos and online tracking files add storage.

See [compute and storage details](docs/REPRODUCING.md#compute-and-storage) for worker tuning and Slurm submission.

## Repository layout

| Path | Contents |
| --- | --- |
| `onedemo/learning/` | Shared Option-PPO agent, rollouts, schedules, and training runner |
| `onedemo/replay/` | Shared replay contracts and target-plan utilities |
| `onedemo/backends/metaworld/` | MetaWorld collection, replay, workers, training, and evaluation |
| `onedemo/backends/dexmimicgen/` | DexMimicGen single-demo replay, training, evaluation, dataset generation, and BC entry points |
| `onedemo/analysis/metaworld/` | Result tables and learning curves |
| `train_configs/metaworld/` | Task phases, anchors, training settings, and seed schedules |
| `train_configs/dexmimicgen/` | Nine bimanual task programs, fixed demo keys, experiment settings, and BC configs |
| `scripts/` | Setup and workflow launchers |
| `requirements/` | Pinned dependencies and MetaWorld source provenance |
| `tests/` | Configuration, seed schedule, and aggregation checks |

Generated MetaWorld references, runs, videos, and tracking logs are excluded from Git. The compact baseline comparison reports and nine DexMimicGen single-demo reference extracts are included.

## Verify the installation

```bash
python scripts/verify_metaworld_install.py --smoke
python -m unittest discover -s tests -v
```

For EGL rendering:

```bash
MUJOCO_GL=egl python scripts/verify_metaworld_install.py --render
```

## License

Except where otherwise noted, OneDemo's code and documentation are licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/), matching the paper release. See [LICENSE](LICENSE) for the full terms. Third-party materials and dependencies retain their respective licenses.
