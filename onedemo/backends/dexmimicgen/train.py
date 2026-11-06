"""Train constrained Option-PPO with local or multiprocessing robosuite replay."""

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time

# Avoid BLAS thread oversubscription in simulator workers.
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from onedemo.backends.dexmimicgen.replay import make_robosuite_warp_replay_env
from onedemo.replay.target_plan import resolve_residual_scale_table
from onedemo.backends.dexmimicgen.reference import (
    load_target_plan_reference,
    phase_anchor_pose,
)
from onedemo.learning import (
    OptionPPOAgent,
    collect_option_rollout,
    phase_duration_summary,
    validate_training_schedule,
)
from onedemo.backends.dexmimicgen.worker_pool import RobosuiteWorkerPool
from onedemo.learning.runner import (
    OptionPPOTrainingRunner,
    episode_diagnostic_metrics,
    episode_diagnostic_summary,
    unique_initialization_count,
    wilson_interval,
)
from onedemo.learning.option_ppo import (
    override_requests_session_user_agent,
    pin_hostname_to_ip,
)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Train fixed-phase Option-PPO with parallel robosuite workers."
    )
    parser.add_argument(
        "--config",
        required=True,
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--demo-key", default="demo_0")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--output-dir", default="runs")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--track", action="store_true")
    parser.add_argument("--swanlab-project-name", default="MimicGen")
    parser.add_argument("--swanlab-entity", default=None)
    parser.add_argument(
        "--swanlab-user-agent",
        default=None,
        help="override User-Agent for new requests sessions before SwanLab starts",
    )
    parser.add_argument(
        "--swanlab-api-ip",
        default=None,
        help="pin api.swanlab.cn to this IP before SwanLab starts",
    )

    parser.add_argument("--num-updates", type=int, default=100)
    parser.add_argument(
        "--episodes-per-update",
        "--batch-size",
        dest="episodes_per_update",
        type=int,
        default=1,
        help="episodes collected per PPO update; distributed across workers",
    )
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--commit-steps", type=int, default=5)
    parser.add_argument("--max-phase-bins", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--num-minibatches", type=int, default=1)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--anneal-lr", dest="anneal_lr", action="store_true")
    parser.add_argument("--no-anneal-lr", dest="anneal_lr", action="store_false")
    parser.set_defaults(anneal_lr=True)

    parser.add_argument(
        "--train-component",
        choices=("auto", "segmentation", "warp", "alternating"),
        default="auto",
    )
    parser.add_argument("--alternating-warmup-seg-updates", type=int, default=0)
    parser.add_argument(
        "--alternating-warmup-frozen-warp-rollout-mode",
        choices=("mean", "sample"),
        default="mean",
    )
    parser.add_argument("--alternating-seg-updates", type=int, default=1)
    parser.add_argument("--alternating-seg-updates-final", type=int, default=-1)
    parser.add_argument("--alternating-seg-decay-frac", type=float, default=1.0)
    parser.add_argument("--alternating-warp-updates", type=int, default=1)
    parser.add_argument(
        "--frozen-warp-rollout-mode",
        choices=("mean", "sample"),
        default="mean",
    )

    parser.add_argument("--residual-dim", choices=(0, 6), type=int, default=6)
    parser.add_argument("--residual-pos-scale", type=float, default=0.03)
    parser.add_argument("--residual-rot-scale", type=float, default=0.26)
    parser.add_argument(
        "--residual-rot-scale-xyz",
        type=float,
        nargs=3,
        default=None,
        metavar=("RX", "RY", "RZ"),
        help="per-axis rotation scales in radians; overrides --residual-rot-scale",
    )
    parser.add_argument(
        "--phase-residual-scale",
        action="append",
        type=float,
        nargs=7,
        default=None,
        metavar=("PHASE", "DX", "DY", "DZ", "RX", "RY", "RZ"),
        help="override six physical residual scales for a zero-based phase",
    )
    parser.add_argument(
        "--residual-frame",
        choices=("world", "anchor"),
        default="world",
        help="coordinate frame and pivot used to apply target-plan residuals",
    )
    parser.add_argument(
        "--fixed-settle-steps",
        type=int,
        default=None,
        help="override each phase's num_fixed_steps during target replay",
    )
    parser.add_argument(
        "--transition-interpolation-mode",
        choices=("last_target", "current_tcp_feedback"),
        default="last_target",
    )
    parser.add_argument("--transition-pos-step-size", type=float, default=0.01)
    parser.add_argument(
        "--transition-rot-step-size-deg", type=float, default=5.0
    )
    parser.add_argument("--transition-pos-tolerance", type=float, default=0.01)
    parser.add_argument(
        "--transition-rot-tolerance-deg", type=float, default=5.0
    )
    parser.add_argument("--transition-max-steps", type=int, default=50)
    parser.add_argument("--residual-logstd-init", type=float, default=-1.6)
    parser.add_argument("--residual-ent-coef", type=float, default=0.0)
    parser.add_argument("--residual-explore", action="store_true")
    parser.add_argument("--residual-explore-scale", type=float, default=0.5)
    parser.add_argument(
        "--train-yaw-distance-band-deg",
        type=float,
        nargs=2,
        default=None,
        metavar=("A", "B"),
        help="train only on wrapped absolute yaw distances A through B degrees",
    )

    parser.add_argument("--explore-eps-start", type=float, default=1.0)
    parser.add_argument("--explore-eps-end", type=float, default=0.15)
    parser.add_argument("--explore-anneal-frac", type=float, default=0.6)

    parser.add_argument(
        "--task-reward",
        "--milestone-reward",
        dest="task_reward",
        action="store_true",
        help="train every component with one-time grasp and lift milestones",
    )
    parser.add_argument(
        "--warp-task-reward",
        "--warp-milestone-reward",
        dest="warp_task_reward",
        action="store_true",
        help="use milestone returns only while the warp component is active",
    )
    parser.add_argument("--task-reward-success-weight", type=float, default=2.0)

    parser.add_argument("--checkpoint", default=None)
    interpolation_group = parser.add_mutually_exclusive_group()
    interpolation_group.add_argument(
        "--interpolate-from-last-target-pose",
        dest="interpolate_from_last_target_pose",
        action="store_true",
    )
    interpolation_group.add_argument(
        "--no-interpolate-from-last-target-pose",
        dest="interpolate_from_last_target_pose",
        action="store_false",
    )
    parser.set_defaults(interpolate_from_last_target_pose=None)
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="load --checkpoint and run deterministic evaluation without training",
    )
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--save-model", dest="save_model", action="store_true")
    parser.add_argument("--no-save-model", dest="save_model", action="store_false")
    parser.set_defaults(save_model=True)
    parser.add_argument("--disable-tensorboard", action="store_true")
    parser.add_argument("--eval-video-dir", default=None)
    parser.add_argument(
        "--eval-trace-dir",
        default=None,
        help="write per-step target/EEF tracking JSON for local evaluation",
    )
    parser.add_argument("--eval-video-episodes", type=int, default=0)
    parser.add_argument("--video-camera", default="agentview")
    parser.add_argument("--video-height", type=int, default=512)
    parser.add_argument("--video-width", type=int, default=512)
    parser.add_argument("--video-fps", type=int, default=20)
    parser.add_argument("--video-skip", type=int, default=1)
    return parser


def validate_args(args):
    validate_training_schedule(args)
    for name in (
        "num_updates",
        "episodes_per_update",
        "num_workers",
        "commit_steps",
        "update_epochs",
        "num_minibatches",
    ):
        if int(getattr(args, name)) <= 0:
            raise ValueError("{} must be positive".format(name))
    if args.max_phase_bins < 0:
        raise ValueError("max_phase_bins must be non-negative")
    if args.fixed_settle_steps is not None and args.fixed_settle_steps < 0:
        raise ValueError("fixed_settle_steps must be non-negative")
    for name in (
        "transition_pos_step_size",
        "transition_rot_step_size_deg",
        "transition_pos_tolerance",
        "transition_rot_tolerance_deg",
        "transition_max_steps",
    ):
        if float(getattr(args, name)) <= 0.0:
            raise ValueError("{} must be positive".format(name))
    if args.eval_every < 0 or args.eval_episodes <= 0:
        raise ValueError("eval_every must be non-negative and eval_episodes positive")
    if args.eval_video_episodes < 0:
        raise ValueError("eval_video_episodes must be non-negative")
    if args.eval_video_episodes > 0 and args.eval_every <= 0 and not args.eval_only:
        raise ValueError("eval videos require --eval-every greater than zero")
    if args.eval_only and args.checkpoint is None:
        raise ValueError("--eval-only requires --checkpoint")
    for name in ("video_height", "video_width", "video_fps", "video_skip"):
        if int(getattr(args, name)) <= 0:
            raise ValueError("{} must be positive".format(name))
    if args.residual_explore_scale < 0.0:
        raise ValueError("residual_explore_scale must be non-negative")
    if args.residual_rot_scale_xyz is not None and any(
        value < 0.0 for value in args.residual_rot_scale_xyz
    ):
        raise ValueError("residual_rot_scale_xyz values must be non-negative")
    seen_phase_scales = set()
    for override in args.phase_residual_scale or ():
        phase_value = override[0]
        phase_index = int(phase_value)
        if phase_value != phase_index or phase_index < 0:
            raise ValueError("phase residual scale index must be a non-negative integer")
        if phase_index in seen_phase_scales:
            raise ValueError("phase residual scale indices must be unique")
        if any(value < 0.0 for value in override[1:]):
            raise ValueError("phase residual scales must be non-negative")
        seen_phase_scales.add(phase_index)
    if args.train_yaw_distance_band_deg is not None:
        band_min, band_max = args.train_yaw_distance_band_deg
        if not (0.0 <= band_min < band_max <= 180.0):
            raise ValueError("yaw distance band must satisfy 0 <= A < B <= 180")
    if args.task_reward and args.warp_task_reward:
        raise ValueError("--task-reward and --warp-task-reward are mutually exclusive")
    if args.warp_task_reward and args.train_component not in {"warp", "alternating"}:
        raise ValueError(
            "--warp-task-reward requires --train-component warp or alternating"
        )
    if args.task_reward_success_weight < 0.0:
        raise ValueError("task_reward_success_weight must be non-negative")
    if args.train_component in {"warp", "alternating"} and args.residual_dim == 0:
        raise ValueError("warp training requires --residual-dim 6")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable")
    for path_name in ("config", "dataset"):
        path = Path(getattr(args, path_name)).expanduser()
        if not path.is_file():
            raise FileNotFoundError("{} does not exist: {}".format(path_name, path))


def _write_local_video(frames, output_dir, prefix, fps):
    if not frames:
        return None
    import imageio

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / (prefix + ".mp4")
    writer = imageio.get_writer(str(path), fps=int(fps))
    try:
        for frame in frames:
            writer.append_data(np.asarray(frame))
    finally:
        writer.close()
    return str(path)


def evaluate(
    manager,
    replay,
    commit_steps,
    device,
    num_episodes,
    video_episodes=0,
    video_dir=None,
    video_prefix="eval",
    video_camera="agentview",
    video_height=512,
    video_width=512,
    video_fps=20,
    video_skip=1,
    trace_dir=None,
):
    successes = []
    rollouts = []
    video_paths = []
    for episode_index in range(int(num_episodes)):
        frames = []
        if episode_index < int(video_episodes):
            frame_index = [0]

            def capture_frame(current_replay):
                if frame_index[0] % max(1, int(video_skip)) == 0:
                    frames.append(
                        current_replay.env.render(
                            mode="rgb_array",
                            height=int(video_height),
                            width=int(video_width),
                            camera_name=video_camera,
                        )
                    )
                frame_index[0] += 1

            callback = capture_frame
        else:
            callback = None
        rollout = collect_option_rollout(
            replay=replay,
            manager=manager,
            commit_steps=commit_steps,
            device=device,
            greedy=True,
            frame_callback=callback,
        )
        rollouts.append(rollout)
        successes.append(rollout.terminal_success)
        if trace_dir is not None:
            trace_path = Path(trace_dir)
            trace_path.mkdir(parents=True, exist_ok=True)
            with open(
                trace_path / "{}_episode{}_tracking.json".format(
                    video_prefix, episode_index
                ),
                "w",
            ) as trace_file:
                json.dump(
                    {
                        "episode_index": int(episode_index),
                        "terminal_success": bool(rollout.terminal_success),
                        "episode_diagnostics": getattr(
                            rollout, "episode_diagnostics", {}
                        ),
                        "tracking_trace": getattr(
                            rollout, "tracking_trace", []
                        ),
                    },
                    trace_file,
                    indent=2,
                )
        if callback is not None:
            path = _write_local_video(
                frames,
                video_dir,
                "{}_episode{}_{}".format(
                    video_prefix,
                    episode_index,
                    "success" if rollout.terminal_success else "failure",
                ),
                video_fps,
            )
            if path is not None:
                video_paths.append(path)
    return float(np.mean(successes)), video_paths, rollouts


def _phase_zero_yaw_delta_deg(rollout, policy_observation_metadata):
    slices = policy_observation_metadata.get("feature_slices", {})
    live_bounds = slices.get("phase_0_live_anchor_pose")
    reference_bounds = slices.get("phase_0_reference_anchor_pose")
    if live_bounds is None or reference_bounds is None:
        return None
    observation = rollout.observations[0]
    live = observation[slice(*live_bounds)].reshape(3, 4)[:, :3]
    reference = observation[slice(*reference_bounds)].reshape(3, 4)[:, :3]
    relative = live.dot(reference.T)
    return float(np.degrees(np.arctan2(relative[1, 0], relative[0, 0])))


def yaw_conditioned_eval_metrics(
    rollouts,
    policy_observation_metadata,
    residual_pos_scale,
    residual_rot_scale,
    residual_rot_scale_xyz=None,
    phase_residual_scales=None,
):
    """Return deterministic milestone and residual means for each yaw mode."""
    groups = {"negative": [], "positive": [], "zero": []}
    for rollout in rollouts:
        yaw_delta = _phase_zero_yaw_delta_deg(
            rollout, policy_observation_metadata
        )
        if yaw_delta is None:
            return {}, []
        label = (
            "negative"
            if yaw_delta < -1e-6
            else "positive"
            if yaw_delta > 1e-6
            else "zero"
        )
        groups[label].append((rollout, yaw_delta))

    component_names = ("dx", "dy", "dz", "rx", "ry", "rz")
    metrics = {}
    summaries = []
    for label in ("negative", "positive", "zero"):
        selected = groups[label]
        if not selected:
            continue
        selected_rollouts = [item[0] for item in selected]
        yaw_values = [item[1] for item in selected]
        diagnostics = [
            getattr(rollout, "episode_diagnostics", {})
            for rollout in selected_rollouts
        ]
        grasp_rate = float(
            np.mean([float(item.get("ever_grasp", 0.0)) for item in diagnostics])
        )
        lift_rate = float(
            np.mean(
                [
                    float(
                        item.get(
                            "phase0_anchor_grasped_and_lifted_3cm", 0.0
                        )
                    )
                    for item in diagnostics
                ]
            )
        )
        prefix = "eval/yaw_{}".format(label)
        metrics[prefix + "/episodes"] = float(len(selected_rollouts))
        metrics[prefix + "/yaw_delta_deg_mean"] = float(np.mean(yaw_values))
        metrics[prefix + "/grasp_rate"] = grasp_rate
        metrics[prefix + "/lift_3cm_rate"] = lift_rate
        phase_summaries = []
        max_decisions = max(rollout.max_decisions for rollout in selected_rollouts)
        physical_scale_table = resolve_residual_scale_table(
            num_phases=max_decisions,
            residual_pos_scale=residual_pos_scale,
            residual_rot_scale=residual_rot_scale,
            residual_rot_scale_xyz=residual_rot_scale_xyz,
            phase_residual_scales=phase_residual_scales,
        )
        for transform_id in range(max_decisions):
            physical_scale = physical_scale_table[transform_id]
            transform_records = []
            for rollout in selected_rollouts:
                slots = np.flatnonzero(
                    (rollout.masks > 0.5)
                    & (rollout.transform_ids == transform_id)
                )
                if slots.size:
                    transform_records.append((rollout, int(slots[0])))
            if not transform_records:
                continue
            normalized = np.stack(
                [rollout.residuals[slot] for rollout, slot in transform_records],
                axis=0,
            ).astype(np.float64)
            if normalized.shape[-1] == 0:
                phase_summaries.append("p{}_residual=disabled".format(transform_id))
                continue
            if normalized.shape[-1] != len(component_names):
                raise ValueError(
                    "yaw-conditioned residual logging expects 0 or {} dimensions, got {}".format(
                        len(component_names), normalized.shape[-1]
                    )
                )
            normalized_mean = normalized.mean(axis=0)
            physical_mean = (
                np.clip(normalized, -1.0, 1.0) * physical_scale
            ).mean(axis=0)
            phase_prefix = prefix + "/phase{}/residual".format(transform_id)
            for component_index, component_name in enumerate(component_names):
                metrics[
                    phase_prefix + "/{}_norm_mean".format(component_name)
                ] = float(normalized_mean[component_index])
                if component_index < 3:
                    metrics[
                        phase_prefix + "/{}_m_mean".format(component_name)
                    ] = float(physical_mean[component_index])
                else:
                    metrics[
                        phase_prefix + "/{}_deg_mean".format(component_name)
                    ] = float(np.degrees(physical_mean[component_index]))
            phase_summaries.append(
                "p{}_norm={} xyz_m={} rot_deg={}".format(
                    transform_id,
                    np.array2string(normalized_mean, precision=4, separator=","),
                    np.array2string(
                        physical_mean[:3], precision=4, separator=","
                    ),
                    np.array2string(
                        np.degrees(physical_mean[3:]),
                        precision=3,
                        separator=",",
                    ),
                )
            )
        summaries.append(
            "yaw={} n={} yaw_deg={:.2f} grasp={:.3f} lift_3cm={:.3f} {}".format(
                label,
                len(selected_rollouts),
                float(np.mean(yaw_values)),
                grasp_rate,
                lift_rate,
                " ".join(phase_summaries),
            )
        )
    return metrics, summaries


def controlled_yaw_success_summary(rollouts, policy_observation_metadata):
    """Summarize success by phase-zero live/reference anchor yaw sign."""
    slices = policy_observation_metadata.get("feature_slices", {})
    live_bounds = slices.get("phase_0_live_anchor_pose")
    reference_bounds = slices.get("phase_0_reference_anchor_pose")
    if live_bounds is None or reference_bounds is None:
        return "unavailable"
    groups = {"negative": [], "positive": [], "zero": []}
    for rollout in rollouts:
        yaw_delta = np.radians(
            _phase_zero_yaw_delta_deg(rollout, policy_observation_metadata)
        )
        label = "negative" if yaw_delta < -1e-6 else "positive" if yaw_delta > 1e-6 else "zero"
        groups[label].append(float(rollout.terminal_success))
    parts = []
    for label in ("negative", "positive", "zero"):
        values = groups[label]
        if values:
            parts.append("{}:{:.3f}/{}".format(label, float(np.mean(values)), len(values)))
    return ",".join(parts) if parts else "unavailable"


def yaw_bin_success_summary(rollouts, policy_observation_metadata, width_deg=15.0):
    """Report phase-zero success in fixed-width live/reference yaw bins."""
    slices = policy_observation_metadata.get("feature_slices", {})
    live_bounds = slices.get("phase_0_live_anchor_pose")
    reference_bounds = slices.get("phase_0_reference_anchor_pose")
    if live_bounds is None or reference_bounds is None:
        return "unavailable"
    bins = {}
    for rollout in rollouts:
        observation = rollout.observations[0]
        live = observation[slice(*live_bounds)].reshape(3, 4)[:, :3]
        reference = observation[slice(*reference_bounds)].reshape(3, 4)[:, :3]
        relative = live.dot(reference.T)
        yaw_deg = float(np.degrees(np.arctan2(relative[1, 0], relative[0, 0])))
        lower = width_deg * math.floor(yaw_deg / width_deg)
        bins.setdefault(lower, []).append(float(rollout.terminal_success))
    return ",".join(
        "[{:.0f},{:.0f}):{:.3f}/{}".format(
            lower, lower + width_deg, float(np.mean(values)), len(values)
        )
        for lower, values in sorted(bins.items())
    )


def reference_phase_zero_yaw(reference):
    phase = reference.phases[0]
    if phase.object_ref is None:
        raise ValueError("yaw-distance sampling requires a phase-zero object_ref")
    anchor_pose = phase_anchor_pose(
        phase, reference.object_poses[phase.object_ref][0]
    )
    return float(np.arctan2(anchor_pose[1, 0], anchor_pose[0, 0]))


def yaw_distance_band_ranges(distance_band_deg, center_yaw):
    """Return the two absolute-yaw intervals at wrapped distances [A, B]."""
    band_min, band_max = np.radians(
        np.asarray(distance_band_deg, dtype=np.float64)
    )
    return (
        (float(center_yaw - band_max), float(center_yaw - band_min)),
        (float(center_yaw + band_min), float(center_yaw + band_max)),
    )


def checkpoint_metadata(replay, args, update, eval_success=None, metadata=None):
    if replay is not None:
        replay_metadata = {
            "demo_key": replay.reference.demo_key,
            "trajectory_length": replay.trajectory_length,
            "arm_names": list(replay.reference.arm_names),
            "fixed_phase_sequences": [
                list(sequence) for sequence in replay.reference.phase_sequences
            ],
            "policy_observation": replay.policy_observation_layout.checkpoint_metadata(),
        }
    else:
        replay_metadata = {
            "demo_key": metadata["demo_key"],
            "trajectory_length": metadata["trajectory_length"],
            "arm_names": list(metadata["arm_names"]),
            "fixed_phase_sequences": [
                list(sequence) for sequence in metadata["phase_sequences"]
            ],
            "policy_observation": metadata["policy_observation"],
        }
    result = {
        "update": int(update),
        "dataset": str(Path(args.dataset).expanduser().resolve()),
        "config": str(Path(args.config).expanduser().resolve()),
        **replay_metadata,
        "commit_steps": args.commit_steps,
        "num_duration_bins": args.num_duration_bins,
        "train_component": args.train_component,
    }
    if eval_success is not None:
        result["eval_success"] = float(eval_success)
    return result


def main():
    args = build_parser().parse_args()
    validate_args(args)
    # The source experiments used a 16-dimensional singleton embedding. Keep
    # that architecture for reproduction; every episode uses the same demo ID.
    args.num_demo_ids = 1
    args.demo_embedding_dim = 16
    if args.checkpoint is not None:
        checkpoint_payload = torch.load(
            args.checkpoint, map_location="cpu", weights_only=False
        )
        checkpoint_args = (
            checkpoint_payload.get("args", {})
            if isinstance(checkpoint_payload, dict)
            else {}
        )
        checkpoint_duration_bins = int(
            checkpoint_payload.get(
                "num_duration_bins", checkpoint_args.get("num_duration_bins", 0)
            )
        )
        if checkpoint_duration_bins > 0:
            args.max_phase_bins = checkpoint_duration_bins
        if (int(checkpoint_args.get("num_demo_ids", 1)) != 1
                or int(checkpoint_args.get("demo_embedding_dim", 16)) != 16):
            raise ValueError("checkpoint must use the single-demo reproduction architecture")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)

    if args.run_name is None:
        task_name = Path(args.config).stem
        args.run_name = "{}__train_option_ppo__{}__{}".format(
            task_name,
            args.seed,
            time.strftime("%Y-%m-%d-%H%M%S"),
        )
    run_dir = Path(args.output_dir).expanduser() / args.run_name
    if run_dir.exists() and not args.eval_only:
        raise FileExistsError(f"refusing to overwrite existing run: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=args.eval_only)
    if args.eval_video_episodes > 0 and args.eval_video_dir is None:
        args.eval_video_dir = str(run_dir / "eval_videos")
    video_requested = args.eval_video_episodes > 0

    replay = None
    worker_pool = None
    agent = None
    swanlab_module = None
    swanlab_initialized = False
    try:
        if args.num_workers == 1:
            replay = make_robosuite_warp_replay_env(
                dataset_path=args.dataset,
                config_path=args.config,
                demo_key=args.demo_key,
                residual_pos_scale=args.residual_pos_scale,
                residual_rot_scale=args.residual_rot_scale,
                residual_rot_scale_xyz=args.residual_rot_scale_xyz,
                phase_residual_scales=args.phase_residual_scale,
                residual_frame=args.residual_frame,
                fixed_settle_steps=args.fixed_settle_steps,
                interpolate_from_last_target_pose=args.interpolate_from_last_target_pose,
                transition_interpolation_mode=args.transition_interpolation_mode,
                transition_pos_step_size=args.transition_pos_step_size,
                transition_rot_step_size=np.deg2rad(
                    args.transition_rot_step_size_deg
                ),
                transition_pos_tolerance=args.transition_pos_tolerance,
                transition_rot_tolerance=np.deg2rad(
                    args.transition_rot_tolerance_deg
                ),
                transition_max_steps=args.transition_max_steps,
                render_offscreen=video_requested,
            )
            worker_metadata = None
            num_transforms = replay.reference.num_transforms
            num_arms = replay.reference.num_arms
            trajectory_length = replay.trajectory_length
            observation_dim = replay.observation_dim
        else:
            reference = load_target_plan_reference(
                args.dataset, args.config, args.demo_key
            )
            reference_trajectory_length = reference.trajectory_length
            worker_pool = RobosuiteWorkerPool(
                dataset_path=args.dataset,
                config_path=args.config,
                demo_key=args.demo_key,
                num_workers=args.num_workers,
                num_duration_bins=(
                    args.max_phase_bins
                    if args.max_phase_bins > 0
                    else int(
                        math.ceil(
                            reference_trajectory_length / float(args.commit_steps)
                        )
                    )
                ),
                residual_dim=args.residual_dim,
                residual_logstd_init=args.residual_logstd_init,
                residual_pos_scale=args.residual_pos_scale,
                residual_rot_scale=args.residual_rot_scale,
                residual_rot_scale_xyz=args.residual_rot_scale_xyz,
                phase_residual_scales=args.phase_residual_scale,
                residual_frame=args.residual_frame,
                fixed_settle_steps=args.fixed_settle_steps,
                interpolate_from_last_target_pose=args.interpolate_from_last_target_pose,
                transition_interpolation_mode=args.transition_interpolation_mode,
                transition_pos_step_size=args.transition_pos_step_size,
                transition_rot_step_size=np.deg2rad(
                    args.transition_rot_step_size_deg
                ),
                transition_pos_tolerance=args.transition_pos_tolerance,
                transition_rot_tolerance=np.deg2rad(
                    args.transition_rot_tolerance_deg
                ),
                transition_max_steps=args.transition_max_steps,
                seed=args.seed,
                capture_video=video_requested,
            )
            worker_metadata = worker_pool.metadata
            num_transforms = sum(
                len(sequence) for sequence in worker_metadata["phase_sequences"]
            )
            num_arms = len(worker_metadata["arm_names"])
            trajectory_length = worker_metadata["trajectory_length"]
            observation_dim = worker_metadata["observation_dim"]
        args.num_duration_bins = (
            args.max_phase_bins
            if args.max_phase_bins > 0
            else int(math.ceil(trajectory_length / float(args.commit_steps)))
        )
        training_reference = replay.reference if replay is not None else reference
        training_center_yaw = (
            reference_phase_zero_yaw(training_reference)
            if args.train_yaw_distance_band_deg is not None
            else None
        )
        args.train_residual_only = args.train_component == "warp"
        if args.track:
            pin_hostname_to_ip("api.swanlab.cn", args.swanlab_api_ip)
            if args.swanlab_api_ip is not None:
                print("swanlab_api_ip={}".format(args.swanlab_api_ip))
            override_requests_session_user_agent(args.swanlab_user_agent)
            if args.swanlab_user_agent is not None:
                print(
                    "swanlab_requests_user_agent={}".format(
                        args.swanlab_user_agent
                    )
                )
            try:
                import swanlab
            except ImportError as exc:
                raise RuntimeError(
                    "--track requires SwanLab; install it with `pip install swanlab`"
                ) from exc
            swanlab_module = swanlab
            reference_metadata = (
                {
                    "demo_key": replay.reference.demo_key,
                    "trajectory_length": replay.trajectory_length,
                    "arm_names": list(replay.reference.arm_names),
                    "phase_sequence": list(replay.reference.phase_sequence),
                    "phase_sequences": [
                        list(sequence)
                        for sequence in replay.reference.phase_sequences
                    ],
                    "policy_observation": replay.policy_observation_layout.checkpoint_metadata(),
                }
                if replay is not None
                else dict(worker_metadata)
            )
            swanlab.init(
                project=args.swanlab_project_name,
                entity=args.swanlab_entity,
                sync_tensorboard=False,
                config={
                    **vars(args),
                    "reference": reference_metadata,
                    "schedule_logp_mode": "duration",
                },
                name=args.run_name,
                save_code=True,
                group="ConstrainedOptionPPO",
                tags=["option_ppo", "robosuite", "fixed_sequence"],
            )
            swanlab_initialized = True
        agent = OptionPPOAgent(
            args=args,
            obs_dim=observation_dim,
            num_transforms=num_transforms,
            num_duration_bins=args.num_duration_bins,
            run_name=args.run_name,
            enable_logging=not args.disable_tensorboard,
            num_arms=num_arms,
        ).to(device)

        print("run_dir={}".format(run_dir.resolve()))
        print(
            "demo={} horizon={} obs_dim={} arms={} phases={} duration_bins={} commit_steps={}".format(
                replay.reference.demo_key
                if replay is not None
                else worker_metadata["demo_key"],
                trajectory_length,
                observation_dim,
                list(replay.reference.arm_names)
                if replay is not None
                else list(worker_metadata["arm_names"]),
                [list(sequence) for sequence in replay.reference.phase_sequences]
                if replay is not None
                else [list(sequence) for sequence in worker_metadata["phase_sequences"]],
                args.num_duration_bins,
                args.commit_steps,
            )
        )
        print(
            "train_component={} batch_size={} workers={} device={}".format(
                args.train_component,
                args.episodes_per_update,
                args.num_workers,
                device,
            )
        )
        if args.train_yaw_distance_band_deg is not None:
            print(
                "train_yaw_distance_band center_deg={:.3f} abs_delta_deg=[{:.1f},{:.1f}]".format(
                    np.degrees(training_center_yaw),
                    args.train_yaw_distance_band_deg[0],
                    args.train_yaw_distance_band_deg[1],
                )
            )
        if args.task_reward or args.warp_task_reward:
            scope = "warp" if args.warp_task_reward else "all"
            print(
                "reward_objective={}:milestones+{}*terminal_success".format(
                    scope, args.task_reward_success_weight
                )
            )

        if args.eval_only:
            if worker_pool is None:
                replay.set_nut_yaw_range(None)
                eval_success, video_paths, eval_rollouts = evaluate(
                    manager=agent.manager,
                    replay=replay,
                    commit_steps=args.commit_steps,
                    device=device,
                    num_episodes=args.eval_episodes,
                    video_episodes=args.eval_video_episodes,
                    video_dir=args.eval_video_dir,
                    video_prefix="eval_only",
                    video_camera=args.video_camera,
                    video_height=args.video_height,
                    video_width=args.video_width,
                    video_fps=args.video_fps,
                    video_skip=args.video_skip,
                    trace_dir=args.eval_trace_dir,
                )
                policy_observation_metadata = (
                    replay.policy_observation_layout.checkpoint_metadata()
                )
            else:
                eval_rollouts, video_paths = worker_pool.collect(
                    manager=agent.manager,
                    episodes=args.eval_episodes,
                    commit_steps=args.commit_steps,
                    epsilon=0.0,
                    active_component="auto",
                    frozen_residual_mode="mean",
                    uniform_residual_exploration=False,
                    residual_explore_scale=args.residual_explore_scale,
                    greedy=True,
                    video_episodes=args.eval_video_episodes,
                    video_dir=args.eval_video_dir,
                    video_prefix="eval_only",
                    video_camera=args.video_camera,
                    video_height=args.video_height,
                    video_width=args.video_width,
                    video_fps=args.video_fps,
                    video_skip=args.video_skip,
                )
                eval_success = float(
                    np.mean([rollout.terminal_success for rollout in eval_rollouts])
                )
                policy_observation_metadata = worker_metadata["policy_observation"]
            success_count = int(
                sum(bool(rollout.terminal_success) for rollout in eval_rollouts)
            )
            ci_low, ci_high = wilson_interval(success_count, len(eval_rollouts))
            print(
                "eval_only episodes={} successes={} success={:.4f} ci95=[{:.4f},{:.4f}] "
                "phase_durations={} initializations={}/{} yaw_success={} videos={}".format(
                    len(eval_rollouts),
                    success_count,
                    eval_success,
                    ci_low,
                    ci_high,
                    phase_duration_summary(eval_rollouts, args.commit_steps),
                    unique_initialization_count(eval_rollouts),
                    len(eval_rollouts),
                    controlled_yaw_success_summary(
                        eval_rollouts, policy_observation_metadata
                    ),
                    len(video_paths),
                )
            )
            print(
                "eval_only yaw_bins={}".format(
                    yaw_bin_success_summary(
                        eval_rollouts, policy_observation_metadata
                    )
                )
            )
            print(
                "eval_only diagnostics={}".format(
                    episode_diagnostic_summary(eval_rollouts)
                )
            )
            _, yaw_summaries = yaw_conditioned_eval_metrics(
                eval_rollouts,
                policy_observation_metadata,
                args.residual_pos_scale,
                args.residual_rot_scale,
                args.residual_rot_scale_xyz,
                args.phase_residual_scale,
            )
            for summary in yaw_summaries:
                print("eval_only {}".format(summary))
            (run_dir / "evaluation_summary.json").write_text(json.dumps({
                "checkpoint": str(args.checkpoint), "episodes": len(eval_rollouts),
                "successes": success_count, "success": eval_success,
                "ci95": [ci_low, ci_high], "args": vars(args),
            }, indent=2) + "\n")
            return

        history = []
        best_eval = -1.0
        train_nut_yaw_ranges = (
            yaw_distance_band_ranges(
                args.train_yaw_distance_band_deg, training_center_yaw
            )
            if args.train_yaw_distance_band_deg is not None
            else None
        )

        def collect_training_rollouts(manager, request):
            if worker_pool is None:
                replay.set_nut_yaw_range(None)
                if train_nut_yaw_ranges is not None:
                    replay.set_nut_yaw_ranges(train_nut_yaw_ranges)
                return [
                    collect_option_rollout(
                        replay=replay,
                        manager=manager,
                        commit_steps=request.commit_steps,
                        device=device,
                        greedy=False,
                        epsilon=request.epsilon,
                        active_component=request.active_component,
                        frozen_residual_mode=request.frozen_residual_mode,
                        uniform_residual_exploration=(
                            request.uniform_residual_exploration
                        ),
                        residual_explore_scale=request.residual_explore_scale,
                        use_milestone_rewards=request.use_milestone_rewards,
                        terminal_success_weight=(
                            request.terminal_success_weight
                        ),
                    )
                    for _ in range(request.episodes)
                ]
            rollouts, _ = worker_pool.collect(
                manager=manager,
                episodes=request.episodes,
                commit_steps=request.commit_steps,
                epsilon=request.epsilon,
                active_component=request.active_component,
                frozen_residual_mode=request.frozen_residual_mode,
                uniform_residual_exploration=(
                    request.uniform_residual_exploration
                ),
                residual_explore_scale=request.residual_explore_scale,
                use_milestone_rewards=request.use_milestone_rewards,
                terminal_success_weight=request.terminal_success_weight,
                nut_yaw_ranges=train_nut_yaw_ranges,
            )
            return rollouts

        runner = OptionPPOTrainingRunner(
            agent=agent,
            args=args,
            trajectory_length=trajectory_length,
            collect_rollouts=collect_training_rollouts,
            device=device,
        )
        for result in runner.run_updates():
            request = result.request
            update = request.update
            global_step = result.global_step
            component = request.active_component
            rollouts = result.rollouts
            success = result.success
            train_metrics = dict(result.metrics)
            train_metrics.update(
                {
                    "train/yaw_band_center_deg": (
                        float(np.degrees(training_center_yaw))
                        if args.train_yaw_distance_band_deg is not None
                        else float("nan")
                    ),
                    "train/yaw_band_min_deg": (
                        args.train_yaw_distance_band_deg[0]
                        if args.train_yaw_distance_band_deg is not None
                        else float("nan")
                    ),
                    "train/yaw_band_max_deg": (
                        args.train_yaw_distance_band_deg[1]
                        if args.train_yaw_distance_band_deg is not None
                        else float("nan")
                    ),
                }
            )
            agent.logger.add_scalars(train_metrics, global_step)

            eval_success = None
            eval_text = ""
            if args.eval_every > 0 and (
                update % args.eval_every == 0 or update == args.num_updates
            ):
                if worker_pool is None:
                    replay.set_nut_yaw_range(None)
                    eval_success, _, eval_rollouts = evaluate(
                        manager=agent.manager,
                        replay=replay,
                        commit_steps=args.commit_steps,
                        device=device,
                        num_episodes=args.eval_episodes,
                        video_episodes=args.eval_video_episodes,
                        video_dir=args.eval_video_dir,
                        video_prefix="eval_update{:05d}".format(update),
                        video_camera=args.video_camera,
                        video_height=args.video_height,
                        video_width=args.video_width,
                        video_fps=args.video_fps,
                        video_skip=args.video_skip,
                    )
                else:
                    eval_rollouts, _ = worker_pool.collect(
                        manager=agent.manager,
                        episodes=args.eval_episodes,
                        commit_steps=args.commit_steps,
                        epsilon=0.0,
                        active_component="auto",
                        frozen_residual_mode="mean",
                        uniform_residual_exploration=False,
                        residual_explore_scale=args.residual_explore_scale,
                        greedy=True,
                        video_episodes=args.eval_video_episodes,
                        video_dir=args.eval_video_dir,
                        video_prefix="eval_update{:05d}".format(update),
                        video_camera=args.video_camera,
                        video_height=args.video_height,
                        video_width=args.video_width,
                        video_fps=args.video_fps,
                        video_skip=args.video_skip,
                    )
                    eval_success = float(
                        np.mean(
                            [rollout.terminal_success for rollout in eval_rollouts]
                        )
                    )
                agent.logger.add_scalar("eval/success", eval_success, global_step)
                eval_diagnostics = episode_diagnostic_metrics(eval_rollouts)
                for key, (all_value, _) in eval_diagnostics.items():
                    agent.logger.add_scalar(
                        "eval/diagnostic/{}".format(key), all_value, global_step
                    )
                policy_observation_metadata = (
                    replay.policy_observation_layout.checkpoint_metadata()
                    if replay is not None
                    else worker_metadata["policy_observation"]
                )
                eval_yaw_metrics, _ = yaw_conditioned_eval_metrics(
                    eval_rollouts,
                    policy_observation_metadata,
                    args.residual_pos_scale,
                    args.residual_rot_scale,
                    args.residual_rot_scale_xyz,
                    args.phase_residual_scale,
                )
                for key, value in eval_yaw_metrics.items():
                    agent.logger.add_scalar(key, value, global_step)
                eval_stderr = float(
                    np.sqrt(
                        max(eval_success * (1.0 - eval_success), 0.0)
                        / args.eval_episodes
                    )
                )
                agent.logger.add_scalar(
                    "eval/success_stderr", eval_stderr, global_step
                )
                eval_text = " eval_success={:.3f}".format(eval_success)
                improved = eval_success > best_eval
                best_eval = max(best_eval, eval_success)
                if args.save_model and improved:
                    agent.save(
                        str(run_dir / "best_ckpt.pt"),
                        **checkpoint_metadata(
                            replay,
                            args,
                            update,
                            eval_success=eval_success,
                            metadata=worker_metadata,
                        )
                    )

            print(
                "update={}/{} step={} train_success={:.3f} phase_durations={}{}".format(
                    update,
                    args.num_updates,
                    global_step,
                    success,
                    phase_duration_summary(rollouts, args.commit_steps),
                    eval_text,
                )
            )
            history.append({"update": update, "global_step": global_step,
                            "component": component, "train_success": success,
                            "eval_success": eval_success})
            (run_dir / "training_summary.json").write_text(json.dumps({
                "completed": update == args.num_updates, "args": vars(args),
                "best_eval_success": best_eval if best_eval >= 0 else None,
                "history": history,
            }, indent=2) + "\n")

        if args.save_model:
            agent.save(
                str(run_dir / "final_ckpt.pt"),
                **checkpoint_metadata(
                    replay,
                    args,
                    args.num_updates,
                    metadata=worker_metadata,
                ),
            )
    finally:
        if agent is not None:
            agent.close()
        if worker_pool is not None:
            worker_pool.close()
        if replay is not None:
            replay.close()
        if (
            swanlab_initialized
            and swanlab_module is not None
            and hasattr(swanlab_module, "finish")
        ):
            swanlab_module.finish()


if __name__ == "__main__":
    main()
