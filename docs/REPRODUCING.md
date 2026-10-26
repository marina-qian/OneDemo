# Reproduce the MetaWorld experiments

This guide reproduces the 15-task, five-seed Option-PPO experiment using OneDemo's checked-in task configs. Run commands from the repository root in the `onedemo-metaworld` environment. The [installation guide](INSTALL.md) describes the pinned environment and MetaWorld source revision.

The workflow is reference selection → training → checkpoint evaluation → aggregation. Reference selection, training, and evaluation all have explicit seed settings. A short smoke run checks the installation; the complete reproduction keeps the configured 16 updates and task-specific episode counts.

## Install and verify

```bash
conda env create -f environment-metaworld.yml
conda activate onedemo-metaworld
bash scripts/setup_metaworld.sh
python -m unittest discover -s tests -v
```

If the environment already exists, activate it rather than creating it again. The setup script verifies the pinned dependency versions, the MetaWorld commit, and a simulator reset and step. For video rendering, also run:

```bash
MUJOCO_GL=egl python scripts/verify_metaworld_install.py --render
```

The pinned MetaWorld commit is `59fc34d7768af9785e4688c3e1db671424f4a6c3`, with no external patches. OneDemo's fresh initialization sampling, target replay, and phase interpolation are implemented in `onedemo/backends/metaworld/replay.py`.

## Select reference demonstrations

For one task:

```bash
bash scripts/generate_metaworld_references.sh pick-place-v3 --no-video
```

For all 15 tasks, optionally including replay videos:

```bash
bash scripts/generate_metaworld_references.sh all --no-video
# To generate videos too, omit --no-video on an EGL-capable machine.
```

The default selector uses MetaWorld's official scripted policies with benchmark seed 0 and task indices 0–49. Among successful candidates, it selects the trajectory with the shortest end-effector path through the first successful step. The selected trajectory retains its recorded post-success tail. One reference per task is used for training; the selection pool contains 50 candidates per task.

Selection uses up to three concurrent task workers by default. Set `--workers 1` to reduce concurrency. Keep `--task-count 50` and `--benchmark-seed 0` for the reproduced settings; reducing the candidate count changes the selected reference experiment.

Expected outputs:

```text
data/metaworld/
  selection_summary.json
  pick-place-v3/
    reference.npz
    selection_report.json
    reference.mp4          # only when video rendering is enabled
```

`reference.npz` contains simulator transitions, entity poses, contacts, task data, and the initial simulator state. `selection_report.json` records candidate outcomes, scores, and the selected task index. `selection_summary.json` describes the tasks processed by the latest invocation, rather than accumulating earlier invocations.

Selection replaces outputs at those paths. Keep the references fixed while training, resuming, or evaluating their checkpoints. With the default paths, generation is needed once before training.

## Train one task

Inspect the resolved settings without starting training:

```bash
bash scripts/train_metaworld.sh pick-place-v3 --seeds 0 --dry-run
```

Run the full pick-place budget for seed 0 in a separate output root, so this example does not collide with the later full sweep:

```bash
bash scripts/train_metaworld.sh pick-place-v3 --seeds 0 --no-track \
  --output-dir runs/metaworld_one_task
```

Run all five seeds for just this task by using `--seeds 0 1 2 3 4` in a fresh output root. Omit `--no-track` after configuring SwanLab to enable online tracking. The configs enable tracking by default; the examples disable it so credentials are unnecessary.

The seed-0 example writes:

```text
runs/metaworld_one_task/
  metaworld_pick_place_v3_disjoint_option_ppo_200k_s0/
    option_ppo_latest.pt
    option_ppo_best_eval.pt
    option_ppo.pt
    training_summary.json
```

| File | Meaning |
| --- | --- |
| `option_ppo_latest.pt` | Latest saved state, including optimizer, trainer, and RNG state for resuming |
| `option_ppo_best_eval.pt` | Best policy evaluation checkpoint; ties in success are broken by higher mean goal-achieved steps |
| `option_ppo.pt` | Final saved training checkpoint after the run completes |
| `training_summary.json` | Training updates, policy and zero-residual evaluations, interaction counts, seeds, and checkpoint paths |

A complete run has 16 updates and evaluations at updates 0–16. Each evaluation point runs 50 episodes for the full policy and another 50 for its zero-residual ablation. Update 0 uses an untrained policy; it is not a learned checkpoint.

To test the workflow with a smaller budget, use a distinct output root:

```bash
bash scripts/train_metaworld.sh pick-place-v3 --seeds 0 \
  --num-updates 1 --episodes-per-update 2 --num-workers 1 \
  --eval-episodes 2 --no-track --output-dir runs/install_smoke
```

This checks execution and checkpoint writing. It does not reproduce the full result or satisfy the default aggregation schedule. A fresh run refuses to overwrite an existing run directory; choose another output root or resume an interrupted run.

## Evaluate a checkpoint

For the full one-task seed-0 example above:

```bash
RUN_DIR=runs/metaworld_one_task/metaworld_pick_place_v3_disjoint_option_ppo_200k_s0

python -m onedemo.backends.metaworld.evaluate \
  --reference data/metaworld/pick-place-v3/reference.npz \
  --task-config train_configs/metaworld/pick-place-v3.json \
  --checkpoint "$RUN_DIR/option_ppo_best_eval.pt" \
  --episodes 50 --seed 1000000 --task-set-seed 2 \
  --commit-steps 10 --residual-pos-scale 0.01 \
  --control-mode mocap_target --tracking-correction-alpha 0.0 \
  --action-smoothing-alpha 0.0 --interpolate-phase-transitions \
  --transition-pos-step-size 0.01 \
  --output "$RUN_DIR/evaluation_best.json"
```

The standalone evaluator uses the task config for reference semantics, but does not automatically apply its training controller settings. The explicit controller flags above match the checked-in experiments; the evaluator's defaults differ. Use the same reference used by the checkpoint. For training seed `s`, use evaluation seed `1000000 + 100000*s` and task-set seed `s + 2`.

The evaluator prints aggregate metrics and writes the complete episode rows to the requested JSON file. Replace the checkpoint with `option_ppo.pt` to evaluate the final policy. Add `--zero-residual` to retain learned phase durations while forcing Cartesian residual means to zero. Omitting `--checkpoint` runs fixed-schedule replay; that differs from the table's update-0 random-segmentation baseline.

## Resume interrupted training

Continue the one-task example using its original task, seed, reference, and settings:

```bash
python -m onedemo.backends.metaworld.train \
  --config train_configs/metaworld/pick-place-v3.json --seed 0 \
  --resume "$RUN_DIR/option_ppo_latest.pt" --num-updates 16 --no-track
```

Run the `RUN_DIR=...` assignment from the previous section in the same shell first. `--num-updates 16` is the target total, not 16 additional updates. Resume restores optimizer state, counters, histories, and RNG state and writes to the checkpoint's existing directory. Keep the same reference and config paths; those paths are checked against the checkpoint. Reapply any overrides used by the interrupted run. `--checkpoint` performs a model-only warm start and is a different operation from resume.

## Run all 15 tasks and five seeds

Generate all references first, then inspect and run the complete sweep:

```bash
bash scripts/generate_metaworld_references.sh all --no-video
bash scripts/train_metaworld.sh all --seeds 0 1 2 3 4 --dry-run
bash scripts/train_metaworld.sh all --seeds 0 1 2 3 4 --no-track
```

The launcher processes tasks and seeds sequentially and stops on the first failure. Each run uses its own persistent simulator worker pool. It does not skip existing completed runs automatically. To repeat the sweep, add `--output-dir runs/metaworld_repeat` and pass that root to aggregation later. For an interrupted sweep, resume the interrupted task/seed separately, then launch the remaining task/seed combinations.

All tasks use 16 updates, 32 workers, commit steps of 10, XYZ residual scale 0.01, and alternating segmentation/warp updates. The task-specific episodes per update are:

| Task | Episodes per update |
| --- | ---: |
| assembly-v3 | 114 |
| basketball-v3 | 113 |
| box-close-v3 | 103 |
| coffee-push-v3 | 168 |
| hand-insert-v3 | 170 |
| peg-insert-side-v3 | 138 |
| pick-place-v3 | 159 |
| pick-place-wall-v3 | 119 |
| push-v3 | 174 |
| push-wall-v3 | 136 |
| soccer-v3 | 188 |
| stick-pull-v3 | 100 |
| stick-push-v3 | 133 |
| sweep-into-v3 | 179 |
| sweep-v3 | 133 |

The `200k` label describes the approximate training budget, not a hard step cutoff. `global_step` counts executed training controller steps, including phase-transition interpolation. It excludes reference collection and evaluation. The recorded 75-run reproduction finished between 197,210 and 219,471 training steps per run, totaling about 15.2 million training steps.

### Seed and evaluation protocol

| Setting | Value for training seed `s` |
| --- | --- |
| Reference benchmark seed | 0 |
| Training task-set seed | 1 |
| Training rollout seed base | `100000*s` |
| Evaluation task-set seed | `s + 2` |
| Evaluation episode seed base | `1000000 + 100000*s` |
| Evaluation episode count | 50 at each update, for each policy/ablation |

Replay samples fresh, deterministic initializations from the task-set and episode seeds rather than cycling through the 50 frozen benchmark tasks. Policy evaluations are greedy. The policy and zero-residual ablation use the same evaluation seeds. Keep the checked-in seed schedules when comparing runs.

## Aggregate results

After the complete default sweep:

```bash
bash scripts/aggregate_metaworld_results.sh
```

The default run root is `runs/metaworld_15tasks_option_ppo_200k_u16_least_motion`. Expected outputs under its `results/` directory are:

```text
aggregate_task_table.md
aggregate_task_table.csv
aggregate.csv
aggregate.json
aggregate.png
aggregate.pdf
```

For the full one-task seed-0 example, or a sweep stored elsewhere:

```bash
bash scripts/aggregate_metaworld_results.sh \
  --run-root runs/metaworld_one_task --tasks pick-place-v3 --seeds 0

bash scripts/aggregate_metaworld_results.sh --run-root runs/metaworld_repeat
```

Aggregation reads task and evaluation schedules from `train_configs/metaworld/`. It requires a summary for every requested task/seed and both policy and zero-residual evaluations at the expected updates. Missing or incomplete runs cause an error. If you intentionally change the update budget or evaluation schedule, use matching configs via `--config-dir` rather than aggregating against the original schedule.

For the included three-seed MoDem comparison:

```bash
bash scripts/aggregate_metaworld_results.sh --compare-baseline
```

This writes `comparison_5v3_task_table.{md,csv}`, `comparison_5v3.{csv,json,png,pdf}`, per-task PNG/PDF plots under `comparison_5v3_per_task/`, and a composite `comparison_5v3_per_task_grid.{png,pdf}`. The default baseline files are `data/metaworld/baselines/modem_v2_3seeds/completed_tasks_3seeds.{csv,json}`. They contain saved baseline results; this workflow does not retrain MoDem. OneDemo uses MetaWorld V3 and the baseline uses MetaWorld V2, with five and three seeds respectively; retain those labels when presenting the comparison.

### Interpret tables and curves

- **Naive replay:** the update-0 policy with random phase segmentation and zero residuals.
- **Learned segmentation, zero residual:** the zero-residual ablation at the earliest update with maximum full-policy success.
- **Best eval success:** the highest evaluation success over updates 0–16.
- **Final eval success:** evaluation success at update 16.
- **Interactions to best:** training steps at the earliest maximum-success evaluation.

The saved best checkpoint can select a later tied evaluation with higher goal-achieved occupancy; table selection uses the earliest maximum success. Report best and final success distinctly.

Task tables show the mean and a normal 95% confidence interval across seeds (`1.96 * sample_std / sqrt(n)`). Learning curves interpolate each run onto a common actual-interaction grid, average tasks within each seed, then compute the mean and interval across those seed-level averages. The default grid ends at the shortest completed training budget among the selected runs. A one-seed subset has no across-seed uncertainty estimate, so its reported interval has zero width.

## Compute and storage

The MetaWorld training and inference path uses CPU tensors and CPU MuJoCo simulation. The checked-in installer uses the reproduced CUDA-enabled PyTorch build, but training has no GPU device option. Reference videos use EGL by default and need a working graphics backend; `--no-video` allows collection and training without video rendering.

| Workload | Resources and behavior |
| --- | --- |
| Installation smoke run | One simulator worker, two training episodes, and two episodes per evaluation |
| Reference selection | Up to three concurrent task workers; 50 candidate trajectories per task |
| Default training run | 32 simulator workers plus the main training/evaluation process |
| Supplied Slurm allocation | 36 CPU cores and 64 GB RAM; requested resources, not a measured minimum |
| Full sweep | 75 sequential runs, 16 updates each, about 15 million training steps in total |
| Evaluation overhead | 17 evaluation points × 50 episodes × two policy variants = 1,700 episodes per run, or 127,500 across the sweep |

Plan for hours for a full sweep; the actual wall time depends on the CPU and worker count. The 64 GB template allocation provides room for multiprocessing, but peak memory has not been measured here. On a smaller machine, use `--num-workers 4` or `--num-workers 1`; this changes throughput, while the episode counts and seed schedule remain configured independently. The launcher limits BLAS thread counts to avoid oversubscription.

For Slurm, activate the environment and submit from the repository root:

```bash
sbatch scripts/train_metaworld.sbatch all --seeds 0 1 2 3 4 --no-track
```

Adapt the resource directives to your cluster before submission. The template requests CPUs and memory without assigning a GPU. Supply the partition, account, and resource flags required by your scheduler; some sites require a GPU assignment even for CPU training. The two-day time limit is a scheduling allowance, not a measured runtime.

The fresh installed environment occupies approximately 6.9 GiB before download caches. In the recorded reproduction, generated reference data and reports occupied about 4 MiB, and the 75-run directory including result plots occupied about 642 MiB. Storage varies with summary sizes, videos, tracking, and retained experiments. Leave additional space for package downloads and repeated runs.

Generated data and runs are excluded from Git. Preserve `reference.npz`, selection reports, checkpoints, task configs, the code revision, and dependency provenance when archiving an experiment.
