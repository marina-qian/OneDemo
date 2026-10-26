#!/usr/bin/env python3
"""Train and deterministically evaluate Option-PPO on one Meta-World V3 task."""

import argparse
import json
import os
import random
import sys
from pathlib import Path

# Avoid oversubscribing BLAS threads in the simulator worker pool.
for _thread_variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_variable, "1")

import numpy as np
import torch

# Make direct ``python path/to/script.py`` invocation work without PYTHONPATH.
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from onedemo.backends.metaworld.evaluate import evaluate
from onedemo.backends.metaworld.worker_pool import (
    MetaWorldWorkerPool,
    collect_seeded_rollouts,
)
from onedemo.learning.option_ppo import OptionPPOAgent
from onedemo.learning.runner import OptionPPOTrainingRunner
from onedemo.backends.metaworld.replay import MetaWorldReplay, load_metaworld_program
from onedemo.backends.metaworld.data import load_task_manifest, resolve_reference_path


def parser():
    result = argparse.ArgumentParser()
    result.add_argument(
        "--reference",
        help="overrides the task config's reference path; otherwise defaults to data/metaworld/<env-name>/reference.npz",
    )
    result.add_argument(
        "--config", "--task-config", dest="task_config", required=True,
        help="JSON config containing task semantics and optional training settings",
    )
    result.add_argument("--output-dir", default="runs")
    result.add_argument("--run-name")
    result.add_argument("--seed", type=int, default=0)
    result.add_argument(
        "--train-episode-seed-base",
        type=int,
        help=(
            "first training rollout seed; defaults to seed * 100000 so "
            "different training seeds use disjoint initialization streams"
        ),
    )
    result.add_argument("--train-task-set-seed", type=int, default=1)
    result.add_argument("--eval-task-set-seed", type=int, default=2)
    result.add_argument("--num-updates", type=int, default=1)
    result.add_argument("--episodes-per-update", type=int, default=10)
    result.add_argument("--num-workers", type=int, default=1)
    result.add_argument("--worker-timeout", type=float, default=3600.0)
    result.add_argument("--eval-episodes", type=int, default=50)
    result.add_argument("--eval-seed", type=int, default=0)
    result.add_argument("--eval-every", type=int, default=1)
    result.add_argument(
        "--early-stop-on-perfect-eval",
        action="store_true",
        help="stop immediately after an evaluation reaches success == 1.0",
    )
    result.add_argument("--eval-at-start", dest="eval_at_start", action="store_true", default=True)
    result.add_argument("--no-eval-at-start", dest="eval_at_start", action="store_false")
    result.add_argument(
        "--eval-zero-residual-baselines",
        action="store_true",
        help=(
            "pair each policy evaluation with an ablation that retains the "
            "current segmentation policy but forces residual warping to zero"
        ),
    )
    result.add_argument("--commit-steps", type=int, default=5)
    result.add_argument("--residual-dim", type=int, choices=(3,), default=3)
    result.add_argument("--residual-pos-scale", type=float, default=0.03)
    result.add_argument(
        "--control-mode",
        choices=("hybrid", "target_only", "mocap_target"),
        default="hybrid",
        help=(
            "hybrid adds EEF tracking to demonstrated XYZ actions; target_only "
            "tracks EEF waypoints; mocap_target tracks reconstructed mocap setpoints"
        ),
    )
    result.add_argument(
        "--tracking-correction-alpha",
        type=float,
        default=1.0,
        help=(
            "EMA coefficient for Cartesian tracking feedback; 0 bypasses this "
            "EMA, 1 leaves feedback unchanged, and intermediate values smooth it"
        ),
    )
    result.add_argument(
        "--action-smoothing-alpha",
        type=float,
        default=0.0,
        help=(
            "EMA coefficient applied separately to XYZ and gripper commands "
            "before clipping; 0 disables smoothing and 1 leaves commands unchanged"
        ),
    )
    result.add_argument(
        "--interpolate-phase-transitions",
        dest="interpolate_phase_transitions",
        action="store_true",
        default=True,
        help="bridge discontinuous phase targets while pausing the reference clock (default)",
    )
    result.add_argument(
        "--no-interpolate-phase-transitions",
        dest="interpolate_phase_transitions",
        action="store_false",
        help="switch phase targets without an explicit Cartesian bridge",
    )
    result.add_argument("--transition-pos-step-size", type=float, default=0.01)
    result.add_argument("--residual-logstd-init", type=float, default=-0.7)
    result.add_argument("--hidden-dim", type=int, default=256)
    result.add_argument("--learning-rate", type=float, default=3e-4)
    result.add_argument("--num-minibatches", type=int, default=2)
    result.add_argument("--update-epochs", type=int, default=2)
    result.add_argument("--clip-coef", type=float, default=0.2)
    result.add_argument("--vf-coef", type=float, default=0.5)
    result.add_argument("--ent-coef", type=float, default=0.0)
    result.add_argument("--residual-ent-coef", type=float, default=0.0)
    result.add_argument("--max-grad-norm", type=float, default=0.5)
    result.add_argument("--explore-eps-start", type=float, default=0.2)
    result.add_argument("--explore-eps-end", type=float, default=0.0)
    result.add_argument("--explore-anneal-frac", type=float, default=1.0)
    result.add_argument("--train-component", choices=("auto", "segmentation", "warp", "alternating"), default="auto")
    result.add_argument("--alternating-warmup-seg-updates", type=int, default=0)
    result.add_argument("--alternating-warmup-frozen-warp-rollout-mode", default="mean")
    result.add_argument("--alternating-seg-updates", type=int, default=1)
    result.add_argument("--alternating-seg-updates-final", type=int, default=-1)
    result.add_argument("--alternating-seg-decay-frac", type=float, default=1.0)
    result.add_argument("--alternating-warp-updates", type=int, default=1)
    result.add_argument("--frozen-warp-rollout-mode", choices=("mean", "sample"), default="mean")
    result.add_argument("--anneal-lr", action="store_true")
    result.add_argument("--residual-explore", action="store_true")
    result.add_argument("--residual-explore-scale", type=float, default=0.5)
    result.add_argument("--task-reward", action="store_true")
    result.add_argument("--warp-task-reward", action="store_true")
    result.add_argument("--goal-occupancy-reward", action="store_true")
    result.add_argument("--task-reward-success-weight", type=float, default=2.0)
    result.add_argument("--train-residual-only", action="store_true")
    result.add_argument("--checkpoint", help="model-only warm start (not a resume)")
    result.add_argument("--resume", help="resume a latest/final training checkpoint")
    result.add_argument("--track", action="store_true")
    result.add_argument("--no-track", dest="track", action="store_false")
    result.add_argument("--swanlab-project-name", default="MetaWorldOptionPPO")
    result.add_argument("--swanlab-entity")
    result.add_argument("--max-control-steps", type=int)
    result.add_argument("--num-demo-ids", type=int, default=0)
    result.add_argument("--demo-embedding-dim", type=int, default=16)
    result.add_argument("--dry-run", action="store_true", help="print resolved settings without starting training")
    return result


def parse_args(argv=None):
    """Load config defaults and per-seed settings; explicit CLI options win."""
    result = parser()
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", "--task-config", dest="task_config")
    bootstrap.add_argument("--seed", type=int)
    selected, _ = bootstrap.parse_known_args(argv)
    if selected.task_config is None:
        return result.parse_args(argv)

    manifest = load_task_manifest(selected.task_config)
    settings = manifest.get("training", {})
    if not isinstance(settings, dict):
        result.error("config training must be an object")
    settings = dict(settings)
    seed = selected.seed if selected.seed is not None else settings.get("seed", 0)
    if type(seed) is not int or seed < 0:
        result.error("seed must be a non-negative integer")
    schedule = manifest.get("seed_schedule", {})
    if not isinstance(schedule, dict):
        result.error("config seed_schedule must be an object")
    for name, rule in schedule.items():
        if name == "run_name":
            if not isinstance(rule, str):
                result.error("seed_schedule run_name must be a template string")
            try:
                settings[name] = rule.format(seed=seed)
            except (KeyError, IndexError, AttributeError, ValueError) as exc:
                result.error("invalid run_name template: {}".format(exc))
        elif name in ("train_episode_seed_base", "eval_task_set_seed", "eval_seed"):
            if (not isinstance(rule, dict) or set(rule) != {"offset", "stride"}
                    or any(type(value) is not int for value in rule.values())):
                result.error("seed_schedule {} needs integer offset and stride".format(name))
            settings[name] = rule["offset"] + rule["stride"] * seed
        else:
            result.error("unsupported seed_schedule option: {}".format(name))
    overrides = manifest.get("seed_overrides", {})
    if not isinstance(overrides, dict):
        result.error("config seed_overrides must be an object")
    seed_settings = overrides.get(str(seed), {})
    if not isinstance(seed_settings, dict):
        result.error("each seed override must be an object")
    settings.update(seed_settings)

    actions = {action.dest: action for action in result._actions if action.dest != "help"}
    forbidden = {"task_config", "reference", "resume", "checkpoint", "dry_run"}
    tokens = ["--task-config", selected.task_config]
    for name, value in settings.items():
        if name not in actions or name in forbidden:
            result.error("unsupported training config option: {}".format(name))
        if value is None:
            continue
        action = actions[name]
        if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
            if not isinstance(value, bool):
                result.error("training option {} must be boolean".format(name))
            matching = next((item for item in result._actions if item.dest == name
                             and isinstance(item, (argparse._StoreTrueAction, argparse._StoreFalseAction))
                             and item.const == value), None)
            if matching is not None:
                tokens.append(matching.option_strings[0])
            elif value != result.get_default(name):
                result.error("cannot set training option {} to {}".format(name, value))
        else:
            if isinstance(value, (dict, list, bool)):
                result.error("training option {} must be a scalar".format(name))
            if name == "output_dir":
                path = Path(value).expanduser()
                if not path.is_absolute():
                    path = Path(selected.task_config).expanduser().resolve().parent / path
                value = str(path.resolve())
            tokens.extend([action.option_strings[0], str(value)])

    defaults = result.parse_args(tokens)
    args = result.parse_args(argv, namespace=defaults)
    args.task_config = str(Path(args.task_config).expanduser().resolve())
    return args


def _validate_args(args):
    if args.seed < 0:
        raise ValueError("seed must be non-negative")
    if args.train_episode_seed_base is not None and args.train_episode_seed_base < 0:
        raise ValueError("train-episode-seed-base must be non-negative")
    if args.num_updates < 0:
        raise ValueError("num-updates must be non-negative")
    if args.episodes_per_update <= 0 or args.eval_episodes <= 0:
        raise ValueError("training and evaluation episode counts must be positive")
    if args.num_workers <= 0:
        raise ValueError("num-workers must be positive")
    if args.worker_timeout <= 0.0:
        raise ValueError("worker-timeout must be positive")
    if args.eval_every <= 0:
        raise ValueError("eval-every must be positive")
    if args.train_task_set_seed == args.eval_task_set_seed:
        raise ValueError("train-task-set-seed and eval-task-set-seed must differ")
    if args.resume and args.checkpoint:
        raise ValueError("--resume and --checkpoint are mutually exclusive")
    if args.transition_pos_step_size <= 0.0:
        raise ValueError("transition-pos-step-size must be positive")


def _is_better_evaluation(candidate, incumbent):
    if incumbent is None:
        return True
    return (candidate["success"], candidate["goal_achieved_steps_mean"]) > (
        incumbent["success"],
        incumbent["goal_achieved_steps_mean"],
    )


def _resolve_train_episode_seed_base(args):
    if args.train_episode_seed_base is not None:
        return int(args.train_episode_seed_base)
    return int(args.seed) * 100_000


def _initialize_swanlab(args, run_name, reference, observation_dim):
    if not args.track:
        return None
    try:
        import swanlab
    except ImportError as exc:
        raise RuntimeError("--track requires SwanLab; install it in this environment") from exc
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(
        trajectory_length=reference.trajectory_length,
        observation_dim=int(observation_dim),
        phase_names=list(reference.phase_names),
        evaluation_seeds=[args.eval_seed + index for index in range(args.eval_episodes)],
    )
    init_args = dict(
        project=args.swanlab_project_name,
        sync_tensorboard=False,
        config=config,
        name=run_name,
        save_code=True,
        group="MetaWorldOptionPPO",
        tags=["option_ppo", "metaworld", reference.env_name, args.train_component],
    )
    if args.swanlab_entity:
        init_args["entity"] = args.swanlab_entity
    swanlab.init(**init_args)
    return swanlab


def _checkpoint_args_compatible(args, payload):
    saved = payload.get("args", {})
    exact = (
        "commit_steps",
        "residual_dim",
        "hidden_dim",
        "train_task_set_seed",
        "eval_task_set_seed",
        "interpolate_phase_transitions",
        "transition_pos_step_size",
    )
    for name in exact:
        if name in saved and saved[name] != getattr(args, name):
            raise ValueError(
                "resume argument mismatch for {}: checkpoint={!r}, requested={!r}".format(
                    name, saved[name], getattr(args, name)
                )
            )
    for name in ("reference", "task_config"):
        if name in saved and Path(saved[name]).expanduser().resolve() != Path(getattr(args, name)).expanduser().resolve():
            raise ValueError("resume argument mismatch for {}".format(name))


def _restore_rng(payload):
    if "python_random_state" in payload:
        random.setstate(payload["python_random_state"])
    if "numpy_random_state" in payload:
        np.random.set_state(payload["numpy_random_state"])
    if "torch_rng_state" in payload:
        torch.set_rng_state(payload["torch_rng_state"])


def _evaluation_record(update, global_step, result):
    return {"update": int(update), "global_step": int(global_step), **result}


def main():
    args = parse_args()
    _validate_args(args)
    args.reference = str(resolve_reference_path(args.task_config, args.reference))
    if args.dry_run:
        print(json.dumps(vars(args), indent=2, sort_keys=True))
        return
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_episode_seed_base = _resolve_train_episode_seed_base(args)

    reference = load_metaworld_program(args.reference, args.task_config)
    resume_path = Path(args.resume).expanduser().resolve() if args.resume else None
    run_name = args.run_name or (
        resume_path.parent.name
        if resume_path
        else "metaworld_{}".format(reference.env_name.replace("-", "_"))
    )
    if resume_path:
        if not resume_path.is_file():
            raise FileNotFoundError(resume_path)
        if args.run_name and args.run_name != resume_path.parent.name:
            raise ValueError("run-name must match the resumed checkpoint directory")
        run_dir = resume_path.parent
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_dir = Path(args.output_dir).expanduser().resolve() / run_name
        if run_dir.exists():
            raise FileExistsError("refusing to overwrite {}".format(run_dir))
        run_dir.mkdir(parents=True)

    duration_bins = int(np.ceil(reference.trajectory_length / float(args.commit_steps)))
    replay_kwargs = {
        "residual_pos_scale": args.residual_pos_scale,
        "control_mode": args.control_mode,
        "tracking_correction_alpha": args.tracking_correction_alpha,
        "action_smoothing_alpha": args.action_smoothing_alpha,
        "task_set_seed": args.train_task_set_seed,
        "interpolate_phase_transitions": args.interpolate_phase_transitions,
        "transition_pos_step_size": args.transition_pos_step_size,
    }
    replay = None
    worker_pool = None
    if args.num_workers == 1:
        replay = MetaWorldReplay(reference, **replay_kwargs)
        observation_dim = replay.observation_dim
    else:
        worker_pool = MetaWorldWorkerPool(
            reference_path=Path(args.reference).expanduser().resolve(),
            task_config_path=Path(args.task_config).expanduser().resolve(),
            replay_kwargs=replay_kwargs,
            num_workers=args.num_workers,
            num_transforms=len(reference.phase_names),
            num_duration_bins=duration_bins,
            residual_dim=args.residual_dim,
            residual_logstd_init=args.residual_logstd_init,
            hidden_dim=args.hidden_dim,
            num_demo_ids=args.num_demo_ids,
            demo_embedding_dim=args.demo_embedding_dim,
            policy_seed=args.seed,
            timeout=args.worker_timeout,
        )
        observation_dim = int(worker_pool.metadata["observation_dim"])
        if int(worker_pool.metadata["trajectory_length"]) != reference.trajectory_length:
            raise RuntimeError("MetaWorld worker trajectory length mismatch")
        if tuple(worker_pool.metadata["phase_names"]) != tuple(reference.phase_names):
            raise RuntimeError("MetaWorld worker phase metadata mismatch")
    swanlab = _initialize_swanlab(args, run_name, reference, observation_dim)
    agent = OptionPPOAgent(
        args,
        observation_dim,
        len(reference.phase_names),
        duration_bins,
        run_name,
        enable_logging=False,
    )
    episode_counter = [0]
    updates = []
    evaluations = []
    zero_residual_evaluations = []
    best_evaluation = None
    stopped_early = False

    def collect(manager, request):
        first_episode_seed = train_episode_seed_base + episode_counter[0]
        episode_counter[0] += int(request.episodes)
        if worker_pool is not None:
            return worker_pool.collect(
                manager, request, first_episode_seed=first_episode_seed
            )
        return collect_seeded_rollouts(
            replay=replay,
            manager=manager,
            request=request,
            first_episode_seed=first_episode_seed,
            policy_seed=args.seed,
            preserve_rng=True,
        )

    runner = OptionPPOTrainingRunner(agent, args, reference.trajectory_length, collect)
    latest_path = run_dir / "option_ppo_latest.pt"
    best_path = run_dir / "option_ppo_best_eval.pt"
    final_path = run_dir / "option_ppo.pt"
    summary_path = run_dir / "training_summary.json"

    def trainer_state():
        return {
            "last_update": runner.last_update,
            "global_step": runner.global_step,
            "episode_counter": episode_counter[0],
            "train_episode_seed_base": train_episode_seed_base,
            "updates": updates,
            "evaluations": evaluations,
            "zero_residual_evaluations": zero_residual_evaluations,
            "best_evaluation": best_evaluation,
        }

    def save_checkpoint(path):
        agent.save(
            path,
            optimizer_state=agent.optimizer.state_dict(),
            trainer_state=trainer_state(),
            python_random_state=random.getstate(),
            numpy_random_state=np.random.get_state(),
            torch_rng_state=torch.get_rng_state(),
        )

    def write_summary():
        best_success = (
            None if not evaluations else max(row["success"] for row in evaluations)
        )
        updates_to_best = (
            None
            if best_success is None
            else min(
                row["update"]
                for row in evaluations
                if row["success"] == best_success
            )
        )
        summary = {
            "reference": str(Path(args.reference).expanduser().resolve()),
            "task_config": str(Path(args.task_config).expanduser().resolve()),
            "reference_task_set_seed": reference.benchmark_seed,
            "train_task_set_seed": args.train_task_set_seed,
            "train_episode_seed_base": train_episode_seed_base,
            "eval_task_set_seed": args.eval_task_set_seed,
            "num_workers": args.num_workers,
            "updates": updates,
            "evaluations": evaluations,
            "zero_residual_evaluations": zero_residual_evaluations,
            "best_evaluation": best_evaluation,
            "best_evaluation_success": best_success,
            "updates_to_best_evaluation": updates_to_best,
            "stopped_early": stopped_early,
            "latest_checkpoint": str(latest_path),
            "best_checkpoint": str(best_path) if best_evaluation is not None else None,
            "final_checkpoint": str(final_path) if final_path.exists() else None,
        }
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    def evaluate_latest(*, zero_residual):
        return evaluate(
            args.reference,
            args.task_config,
            args.eval_episodes,
            args.eval_seed,
            args.residual_pos_scale,
            checkpoint=str(latest_path),
            commit_steps=args.commit_steps,
            task_set_seed=args.eval_task_set_seed,
            control_mode=args.control_mode,
            tracking_correction_alpha=args.tracking_correction_alpha,
            action_smoothing_alpha=args.action_smoothing_alpha,
            interpolate_phase_transitions=args.interpolate_phase_transitions,
            transition_pos_step_size=args.transition_pos_step_size,
            zero_residual=zero_residual,
        )

    def run_evaluation(update, *, policy=True, zero_residual_baseline=None):
        nonlocal best_evaluation, stopped_early
        if zero_residual_baseline is None:
            zero_residual_baseline = args.eval_zero_residual_baselines
        # Evaluation constructs a separate policy and simulator. Keep any RNG
        # they consume from changing the subsequent training trajectory.
        rng_state = (
            random.getstate(),
            np.random.get_state(),
            torch.get_rng_state(),
        )
        try:
            result = evaluate_latest(zero_residual=False) if policy else None
            baseline_result = (
                evaluate_latest(zero_residual=True)
                if zero_residual_baseline
                else None
            )
        finally:
            random.setstate(rng_state[0])
            np.random.set_state(rng_state[1])
            torch.set_rng_state(rng_state[2])
        if policy:
            record = _evaluation_record(update, runner.global_step, result)
            evaluations.append(record)
            if _is_better_evaluation(record, best_evaluation):
                best_evaluation = record
                save_checkpoint(best_path)
            if args.early_stop_on_perfect_eval and record["success"] >= 1.0:
                stopped_early = True
            if swanlab is not None:
                swanlab.log(
                    {
                        "eval/success": record["success"],
                        "eval/successes": record["successes"],
                        "eval/tracking_position_error_mean": record["tracking_position_error_mean"],
                        "eval/goal_achieved_steps_mean": record["goal_achieved_steps_mean"],
                        "eval/update": int(update),
                    },
                    step=runner.global_step,
                )
            print(json.dumps({key: value for key, value in record.items() if key != "rows"}, sort_keys=True))
        if baseline_result is not None:
            baseline_record = _evaluation_record(
                update, runner.global_step, baseline_result
            )
            baseline_record["baseline"] = (
                "random_segmentation_zero_residual"
                if int(update) == 0
                else "learned_segmentation_zero_residual"
            )
            zero_residual_evaluations.append(baseline_record)
            if swanlab is not None:
                swanlab.log(
                    {
                        "eval_zero_residual/success": baseline_record["success"],
                        "eval_zero_residual/successes": baseline_record["successes"],
                        "eval_zero_residual/update": int(update),
                    },
                    step=runner.global_step,
                )
            print(
                json.dumps(
                    {
                        key: value
                        for key, value in baseline_record.items()
                        if key != "rows"
                    },
                    sort_keys=True,
                )
            )
        save_checkpoint(latest_path)
        write_summary()

    try:
        if resume_path:
            raw_payload = torch.load(resume_path, map_location="cpu", weights_only=False)
            _checkpoint_args_compatible(args, raw_payload)
            payload = agent.load(resume_path)
            if "optimizer_state" not in payload or "trainer_state" not in payload:
                raise ValueError("resume checkpoint lacks optimizer/trainer state")
            agent.optimizer.load_state_dict(payload["optimizer_state"])
            state = payload["trainer_state"]
            runner.last_update = int(state["last_update"])
            runner.global_step = int(state["global_step"])
            episode_counter[0] = int(state["episode_counter"])
            saved_seed_base = int(
                state.get("train_episode_seed_base", int(args.seed))
            )
            if saved_seed_base != train_episode_seed_base:
                raise ValueError(
                    "resume train episode seed base mismatch: "
                    f"checkpoint={saved_seed_base}, requested={train_episode_seed_base}"
                )
            updates.extend(state.get("updates", []))
            evaluations.extend(state.get("evaluations", []))
            zero_residual_evaluations.extend(
                state.get("zero_residual_evaluations", [])
            )
            best_evaluation = state.get("best_evaluation")
            stopped_early = bool(
                args.early_stop_on_perfect_eval
                and any(row["success"] >= 1.0 for row in evaluations)
            )
            _restore_rng(payload)
            if runner.last_update > args.num_updates:
                raise ValueError("num-updates is below the checkpoint's completed update count")
            evaluation_due = (
                (runner.last_update == 0 and args.eval_at_start)
                or (
                    runner.last_update > 0
                    and runner.last_update % args.eval_every == 0
                )
            )
            last_evaluation_update = (
                None if not evaluations else evaluations[-1]["update"]
            )
            if evaluation_due and last_evaluation_update != runner.last_update:
                save_checkpoint(latest_path)
                run_evaluation(runner.last_update)
            elif args.eval_zero_residual_baselines and not any(
                int(row["update"]) == runner.last_update
                for row in zero_residual_evaluations
            ):
                # Backfill the paired ablation when resuming an older checkpoint
                # whose policy evaluation was already complete.
                save_checkpoint(latest_path)
                run_evaluation(
                    runner.last_update,
                    policy=False,
                    zero_residual_baseline=True,
                )
        else:
            save_checkpoint(latest_path)
            if args.eval_at_start:
                run_evaluation(0)

        if not stopped_early:
            for result in runner.run_updates():
                update_record = {
                    "update": result.request.update,
                    "active_component": result.request.active_component,
                    "success": result.success,
                    "success_stderr": result.metrics["train/success_stderr"],
                    "global_step": result.global_step,
                    "losses": result.losses,
                }
                updates.append(update_record)
                if swanlab is not None:
                    swanlab.log(
                        {
                            "train/success": result.success,
                            "train/success_stderr": result.metrics[
                                "train/success_stderr"
                            ],
                            "train/update": result.request.update,
                            "train/active_component": result.metrics[
                                "train/active_component"
                            ],
                        },
                        step=result.global_step,
                    )
                print(
                    json.dumps(
                        {
                            "event": "train_rollout",
                            **update_record,
                        },
                        sort_keys=True,
                    )
                )
                save_checkpoint(latest_path)
                if result.request.update % args.eval_every == 0 or result.request.update == args.num_updates:
                    run_evaluation(result.request.update)
                else:
                    write_summary()
                if stopped_early:
                    break

        if not evaluations or evaluations[-1]["update"] != runner.last_update:
            save_checkpoint(latest_path)
            run_evaluation(runner.last_update)
        save_checkpoint(final_path)
        write_summary()
    finally:
        if replay is not None:
            replay.close()
        if worker_pool is not None:
            worker_pool.close()
        agent.close()
        if swanlab is not None:
            swanlab.finish()

    print(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "completed_updates": runner.last_update,
                "evaluation_success": evaluations[-1]["success"],
                "best_evaluation_success": best_evaluation["success"],
                "best_evaluation_update": min(
                    record["update"]
                    for record in evaluations
                    if record["success"] == max(
                        candidate["success"] for candidate in evaluations
                    )
                ),
                "stopped_early": stopped_early,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
