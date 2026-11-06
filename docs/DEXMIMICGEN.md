# DexMimicGen pipeline

The port provides reference loading, bimanual target-plan replay, local and
spawned-worker Option-PPO training, deterministic checkpoint evaluation,
successful image-dataset generation, BC-RNN configuration/training/evaluation,
and Option-PPO result aggregation. It uses `onedemo.learning` and
`onedemo.replay`; it does not require the `demo_aug`, `mimicgen`, or
`train_pipeline` Python packages.

## Environment and source dependencies

Use a separate environment from MetaWorld: DexMimicGen uses MuJoCo 3.2.3,
robosuite 1.5.1, and the DexMimicGen robomimic fork. The existing `dexmg`
environment on this machine can run the port directly:

```bash
conda activate dexmg
export DATASET_ROOT="$PWD/data/dexmimicgen/references"
```

For a fresh installation:

```bash
conda env create -f environment-dexmimicgen.yml
conda activate onedemo-dexmimicgen
bash scripts/setup_dexmimicgen.sh
```

The installer clones pinned simulator repositories into
`third_party/dexmimicgen/`, applies the supplied patches, and installs them and
OneDemo in editable mode. Override `DEPENDENCY_ROOT` to choose another
location. Existing repositories must match the recorded revisions and accept
the patch or already contain it; the installer does not reset repositories.
See `requirements/dexmimicgen-sources.json` for revisions and
`requirements/dexmimicgen.txt` for environment pins.

The hand-mount patch restores the Panda DexRH/DexLH mount orientations used in
the original experiments. The robomimic patch adds hierarchical target fields
and absolute target-pose rollout support. OneDemo's BC entry points also install
a process-local target wrapper so an existing patched robomimic checkout can
use the new backend without importing `demo_aug`.

The nine single-demo HDF5 extracts in `data/dexmimicgen/references/` are the
default reference inputs. Together they occupy about 52 MiB, including camera
images, actions, states, interface annotations, and controller metadata. They
retain the original demo keys, and each file contains exactly one episode.
Full interfaced datasets are unnecessary when using these extracts. Override
`DATASET_ROOT` to use another source directory containing the same filenames
and demo IDs. Pretrained checkpoints remain external inputs.

The bundle's [provenance record](../data/dexmimicgen/references/provenance.json)
links each demo to its original Option-PPO checkpoint and generated dataset.
The exporter compares every copied array and episode attribute with its source
and writes SHA-256 checksums. To reproduce the extraction from the original
local artifacts:

```bash
python scripts/export_dexmimicgen_references.py \
  --source-root /path/to/dexmimicgen_data_interfaced \
  --generated-root /path/to/dexmimicgen/datasets/generated \
  --checkpoint-root /path/to/demo_aug/runs \
  --output-dir /path/to/new/reference_bundle
```

This exporter is a provenance utility; consuming the bundle does not require
the old source-selection manifests or original checkout. It does not recreate
the annotation or source-selection experiments.

The [bundle README](../data/dexmimicgen/references/README.md) records the
upstream attribution, OneDemo modifications, and CC BY-NC-SA 4.0 terms used for
the reference HDF5 files, following the official Hugging Face dataset card.
The DexMimicGen GitHub README uses a different dataset license label; the
bundle records that difference. OneDemo's code license does not apply to the
reference data.

Keep this checkout available and run commands from its root. These workflows
use repository configurations as well as installed Python modules.

## Preserved experiment settings

| Task | Selected demo | Updates | Workers | Position scale (m) | Rotation scale (rad) |
| --- | --- | --- | --- | --- | --- |
| assembly | demo_381 | 100 | 16 | 0.03 | 0.5236 |
| threading | demo_144 | 150 | 32 | 0.01 | 0.5236 |
| transport | demo_732 | 150 | 32 | 0.03 | 0.1745 |
| pouring | demo_724 | 100 | 32 | 0.03 | 0.2618 |
| coffee | demo_770 | 100 | 32 | 0.01 | 0.1745 |
| box_cleanup | demo_372 | 100 | 32 | 0.03 | 0.2618 |
| drawer_cleanup | demo_518 | 100 | 32 | 0.03 | 0.2618 |
| tray_lift | demo_683 | 100 | 32 | 0.03 | 0.2618 |
| can_sort | demo_181 | 100 | 32 | 0.03 | 0.2618 |

Each task names exactly one demonstration through `demo_key` in
`experiments.json`. Assembly uses `demo_381` and threading uses `demo_144`,
matching the effective choices in the original experiments. There are no source
pools, selection manifests, or nearest-neighbor selection in this release.
The source model's 16-dimensional singleton embedding is kept internally to
preserve the reproduction architecture and checkpoint compatibility; its demo
ID is always zero. Common settings are 2,048 episodes per update, five-step commit
intervals, anchor-frame six-dimensional residuals, no epsilon exploration or LR
annealing, 32 minibatches, and four PPO epochs. Training starts with four
segmentation updates, followed by cycles of one segmentation and two warp
updates. Evaluation uses 1,024 episodes every five updates and at the last
update. See `experiments.json` and `launch.py` for the full settings.

The default seeds are 1, 2, 3 for all tasks: 27 runs. The old diagonal launcher
only ran the two missing seeds; this launcher can reproduce all three. Later
stages retain `Option-PPO seed N -> generation seed 100+N -> BC seed 200+N`.
Tracking is disabled unless `--track` is supplied.

## Checkpoint configuration audit

`requirements/dexmimicgen-config-audit.json` records an audit of the nine
Option-PPO checkpoints named in the generated datasets' provenance. All nine
task JSON files are byte-for-byte identical to the original files referenced
by those checkpoints. The saved arguments match the release's optimizer,
alternating schedule, rollout/evaluation budgets, workers, residual scales,
controller/transition settings, singleton embedding, and duration-head widths.
The audit also verifies phase ordering and the policy observation layout.

Assembly's original checkpoint used **CPU**, although the later diagonal
launcher used CUDA. The release uses CUDA by choice; this is an intentional
execution-device difference from that checkpoint. The original
checkpoint seeds are **1 for assembly and 2 for all other tasks**. Use those
`--seeds` values to reproduce those particular runs; the default `[1, 2, 3]`
remains a three-seed sweep. Paths, run names, logging defaults, and explicit
assembly/threading demo IDs are intentional release differences.

The nine BC templates retain the source templates' training hyperparameters.
Their only changes are experiment names, input/output paths, and removal of
local hyperparameter-generator path metadata. The saved configs from all 27
original BC runs were also compared with the configs prepared for the same
seeds. Their action, observation, optimizer, recurrent, and rollout settings
match. Pouring's saved seeds 202 and 203 used eight data-loader workers while
its seed-201 template uses four; this does not change the policy or labels.

The Option-PPO checkpoints store JSON paths rather than embedded task JSON
snapshots. The byte comparisons establish equality with the original files
currently at those paths. Regression tests compare the launcher's parsed
arguments, task hashes, observation layouts, and BC hyperparameters against
the audit record without needing the original checkout.

## Validate and train

Validate every reference and simulator without loading the legacy pipeline:

```bash
python scripts/verify_dexmimicgen_install.py --dataset-root "$DATASET_ROOT" --smoke
NUMBA_CACHE_DIR=/tmp/onedemo-dex-tests/numba \
  python -m unittest discover -s tests/dexmimicgen -v
```

The pouring environment writes temporary XML files alongside its installed
object assets, so that dependency checkout must be writable. The launcher sets
writable Numba and Matplotlib caches and limits BLAS threads in workers.

Run a small installation check:

```bash
bash scripts/train_dexmimicgen.sh threading --seeds 1 \
  --device cpu --num-workers 1 --num-updates 1 \
  --episodes-per-update 2 --num-minibatches 1 --eval-episodes 2 \
  --disable-tensorboard --output-dir runs/dexmimicgen_smoke
```

For the full experiment, inspect the commands and then execute them:

```bash
bash scripts/train_dexmimicgen.sh all --dry-run
bash scripts/train_dexmimicgen.sh all
python -m onedemo.analysis.dexmimicgen.aggregate_results
```

Tasks and seeds execute sequentially, using the configured worker pool inside
each run. All nine tasks use CUDA for policy training. Simulator workers use
CPU.
Image generation and BC additionally need working offscreen rendering. The
full settings are substantially larger than the MetaWorld experiment.

Each training run writes `best_ckpt.pt`, `final_ckpt.pt`, and
`training_summary.json`. Existing run directories are refused. The aggregator
reports best and last evaluation success, sample standard deviation across
seeds, and member run paths in CSV/JSON. Partial runs are excluded.
`--checkpoint` loads policy weights/settings; it does not resume optimizer,
update count, or RNG state.

Evaluate a checkpoint with the same launcher settings:

```bash
bash scripts/train_dexmimicgen.sh threading --seeds 1 --device cpu \
  --num-workers 1 --eval-only --eval-episodes 100 \
  --checkpoint runs/dexmimicgen_option_ppo/two_arm_threading_mujoco_alternating_2048_large_residual_seed1/best_ckpt.pt \
  --output-dir runs/dexmimicgen_evaluation
```

This writes `evaluation_summary.json`, including counts and a Wilson interval.
Use the same task, residual settings, and demo key as training.

## Generate a BC dataset

For Option-PPO seed 1, generate 1,000 successful trajectories using seed 101:

```bash
NUMBA_CACHE_DIR=/tmp/onedemo-dex-generation/numba MUJOCO_GL=egl \
python -m onedemo.backends.dexmimicgen.create_dataset \
  --checkpoint runs/dexmimicgen_option_ppo/two_arm_threading_mujoco_alternating_2048_large_residual_seed1/best_ckpt.pt \
  --num-success 1000 --num-workers 4 --seed 101 \
  --output data/dexmimicgen/generated/threading_seed101.hdf5
```

Checkpoint metadata supplies dataset, task config, and reference paths. When
moving old checkpoints to another machine, override `--dataset`, `--config`,
and `--demo-key` explicitly. In particular, old checkpoints may record the old
launcher's placeholder demo key rather than its effective demonstration; use
the task's `demo_key` from `experiments.json`. The original single-demo
checkpoints retain their compatible architecture. Multi-demo checkpoints are
outside this release's scope.

Generation records aligned pre-action states/observations, executed actions,
absolute controller targets, and image observations. It infers camera names
from source observations. Existing outputs are refused. Set
`--max-attempts-per-worker` to bound attempts; zero retries indefinitely until
each worker reaches its quota. Failed jobs retain shards for inspection.

## Train and evaluate BC

Prepare the exact downstream configuration for review:

```bash
python -m onedemo.backends.dexmimicgen.bc threading \
  --dataset data/dexmimicgen/generated/threading_seed101.hdf5 \
  --option-seed 1 --prepare-only
```

Remove `--prepare-only` to train; add `--stop-at-perfect` to stop after safely
saving a periodic checkpoint with 50/50 successful rollouts. BC uses image
observations, recurrent policies, and sequential 50-episode periodic evaluation.
The BC action route depends on the source controller:

| Tasks | Executed actions in generated data | BC labels | Rollout action |
| --- | --- | --- | --- |
| Assembly, threading, transport, box cleanup, drawer cleanup, tray lift | Relative `actions` and `action_dict` | Absolute end-effector pose and gripper in `target_dict` | `TargetPoseActionWrapper` converts predicted poses to delta controller commands |
| Pouring, coffee, can sort | Native absolute `actions` and `action_dict` | Absolute `action_dict` pose and gripper | Native absolute controller action; wrapper disabled |

For box cleanup, the generated episode therefore contains both the executed
delta action and the absolute target pose that produced it. The latter is built
from the recorded planned target pose for each pre-action frame. BC learns that
absolute target with 6D rotation labels; robomimic converts its rotation output
to axis-angle before the wrapper sends a delta action to the controller. The
same distinction applies to the other five relative-action tasks. Do not
interchange these two BC action layouts.

Evaluate using the robomimic fork's supported arguments:

```bash
python -m onedemo.backends.dexmimicgen.evaluate_bc \
  --agent /path/to/model_epoch_100_Task_success_0.98.pth \
  --n_rollouts 150 --seed 300 --no-video --logdir runs/dexmimicgen_bc_eval
```

## Validation status

The migration was checked in the existing `dexmg` environment. All nine
selected references loaded and all nine environments constructed, reset, and
stepped with legacy `mimicgen`/`train_pipeline` imports blocked. Threading passed
local training/evaluation/checkpoint saving and a two-worker run that exercised
both segmentation and warp updates, checkpoint reloading, and JSON result
aggregation. The extracted one-demo files also passed all nine reference
loaders and a threading training/evaluation smoke run without the full source
datasets. The 48 DexMimicGen behavioral tests and 12 existing MetaWorld tests passed.
A standalone 84x84 offscreen frame rendered successfully. The original
threading checkpoint also generated one successful 206-step episode with all
three cameras at 32x32 smoke resolution. That generated dataset passed a CPU
BC-RNN gradient update and checkpoint save, using a 24x24 crop and batch size
two for the small images. That checkpoint also completed a two-step BC rollout
through the target-pose wrapper with zero exceptions. The installed `egl_probe`
helper reports a `GLIBC_2.38` mismatch,
but its fallback allowed offscreen rendering and image generation.
After the ten-update Option-PPO reproduction, the new box-cleanup and can-sort
checkpoints each generated one successful 84x84 trajectory on the first
attempt, using the extracted single-demo references. Both generated datasets
contain every action and observation key required by their release BC config.
The box-cleanup target-pose BC path and can-sort native absolute-action path
each completed a two-epoch robomimic debug run on those datasets (six gradient
steps and four short rollouts), with zero rollout exceptions and a saved
checkpoint. All nine original generated datasets also have the action and
observation keys required by their release BC configs.

A full PPO-to-BC reproduction then completed for box cleanup, pouring, and
transport, one task from each embodiment family. The selected PPO checkpoints
were at updates 25, 10, and 90, with evaluation success 1.000, 1.000, and
0.997, respectively. They generated 1,000 successful trajectories each from
the extracted references. BC trained on those new datasets and reached 50/50
success in periodic rollout evaluation at epoch 100 for all three tasks.
The full 27-run sweep has not been run. An isolated Python 3.10 environment
was created from `environment-dexmimicgen.yml`; `setup_dexmimicgen.sh` applied
its patches to clean clones of the pinned source revisions and installed the
dependencies. `pip check` and all 49 DexMimicGen tests passed in that environment.
The install verifier reset and stepped all nine tasks with legacy imports
blocked, and a one-update CUDA Box Cleanup PPO run completed with periodic
evaluation. Source clones were made from local repositories at the pinned
commits; the Python packages were downloaded from the configured indexes.

Third-party environment-interface and utility code retains the NVIDIA license
in `onedemo/backends/dexmimicgen/NVIDIA_LICENSE`; the BC wrapper retains the
robomimic MIT license in `ROBOMIMIC_LICENSE`.
