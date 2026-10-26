#!/usr/bin/env python3
"""Deterministic fixed-schedule or Option-PPO evaluation for Meta-World V3."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from onedemo.learning.option_ppo import PhaseManager
from onedemo.learning.option_rollout import collect_option_rollout
from onedemo.backends.metaworld.replay import MetaWorldReplay, load_metaworld_program


def fixed_schedule_rollout(replay, seed):
    replay.reset(seed=seed)
    starts = replay.reference.phase_start_indices
    for phase_index in range(len(starts)):
        replay.set_phase_target_plan(phase_index, np.zeros(3))
        end = starts[phase_index + 1] if phase_index + 1 < len(starts) else replay.trajectory_length
        while replay.reference_cursor < end:
            replay.step()
    return replay.terminal_success(), replay.episode_diagnostics()


def load_manager(checkpoint, replay, commit_steps):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    args = payload.get("args", {})
    manager = PhaseManager(
        replay.observation_dim,
        len(replay.reference.phase_names),
        int(np.ceil(replay.trajectory_length / float(commit_steps))),
        residual_dim=int(args.get("residual_dim", 3)),
        residual_logstd_init=float(args.get("residual_logstd_init", -0.7)),
        hidden_dim=int(args.get("hidden_dim", 256)),
    )
    manager.load_state_dict(payload["model"])
    return manager


def evaluate(
    reference_path,
    task_config,
    episodes,
    seed,
    residual_pos_scale,
    checkpoint=None,
    commit_steps=5,
    task_set_seed=None,
    control_mode="hybrid",
    tracking_correction_alpha=1.0,
    action_smoothing_alpha=0.0,
    interpolate_phase_transitions=True,
    transition_pos_step_size=0.01,
    zero_residual=False,
):
    reference = load_metaworld_program(reference_path, task_config)
    replay = MetaWorldReplay(
        reference,
        residual_pos_scale=residual_pos_scale,
        task_set_seed=task_set_seed,
        control_mode=control_mode,
        tracking_correction_alpha=tracking_correction_alpha,
        action_smoothing_alpha=action_smoothing_alpha,
        interpolate_phase_transitions=interpolate_phase_transitions,
        transition_pos_step_size=transition_pos_step_size,
    )
    manager = None if checkpoint is None else load_manager(checkpoint, replay, commit_steps)
    if manager is not None and zero_residual:
        if manager.residual_dim <= 0:
            raise ValueError("zero-residual evaluation requires a residual head")
        with torch.no_grad():
            manager.residual_head[-1].weight.zero_()
            manager.residual_head[-1].bias.zero_()
    rows = []
    try:
        for episode in range(int(episodes)):
            episode_seed = int(seed) + episode
            if manager is None:
                success, diagnostics = fixed_schedule_rollout(replay, episode_seed)
            else:
                rollout = collect_option_rollout(
                    replay, manager, commit_steps, greedy=True, reset_seed=episode_seed
                )
                success, diagnostics = rollout.terminal_success, rollout.episode_diagnostics
            rows.append({"episode": episode, "seed": episode_seed, "success": bool(success), **diagnostics})
    finally:
        replay.close()
    goal_steps = [row["replay_goal_achieved_steps"] for row in rows]
    return {
        "task_set_seed": replay.task_set_seed,
        "zero_residual": bool(zero_residual),
        "episodes": len(rows),
        "successes": int(sum(row["success"] for row in rows)),
        "success": float(np.mean([row["success"] for row in rows])),
        "tracking_position_error_mean": float(np.mean([row["tracking_position_error_mean"] for row in rows])),
        "goal_achieved_steps_mean": float(np.mean(goal_steps)),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--task-config", required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task-set-seed", type=int)
    parser.add_argument("--residual-pos-scale", type=float, default=0.03)
    parser.add_argument(
        "--control-mode",
        choices=("hybrid", "target_only", "mocap_target"),
        default="hybrid",
    )
    parser.add_argument("--tracking-correction-alpha", type=float, default=1.0)
    parser.add_argument("--action-smoothing-alpha", type=float, default=0.0)
    parser.add_argument(
        "--interpolate-phase-transitions",
        dest="interpolate_phase_transitions",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no-interpolate-phase-transitions",
        dest="interpolate_phase_transitions",
        action="store_false",
    )
    parser.add_argument("--transition-pos-step-size", type=float, default=0.01)
    parser.add_argument("--checkpoint")
    parser.add_argument(
        "--zero-residual",
        action="store_true",
        help="retain learned phase durations but force Cartesian residual means to zero",
    )
    parser.add_argument("--commit-steps", type=int, default=5)
    parser.add_argument("--output")
    args = parser.parse_args()
    result = evaluate(
        args.reference,
        args.task_config,
        args.episodes,
        args.seed,
        args.residual_pos_scale,
        checkpoint=args.checkpoint,
        commit_steps=args.commit_steps,
        task_set_seed=args.task_set_seed,
        control_mode=args.control_mode,
        tracking_correction_alpha=args.tracking_correction_alpha,
        action_smoothing_alpha=args.action_smoothing_alpha,
        interpolate_phase_transitions=args.interpolate_phase_transitions,
        transition_pos_step_size=args.transition_pos_step_size,
        zero_residual=args.zero_residual,
    )
    encoded = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        output = Path(args.output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(encoded + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, sort_keys=True))


if __name__ == "__main__":
    main()
