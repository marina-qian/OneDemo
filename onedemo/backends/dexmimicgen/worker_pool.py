"""Spawned robosuite workers for parallel target-plan rollouts."""

import random
import traceback
from pathlib import Path
import multiprocessing as mp

import numpy as np
import torch

from onedemo.backends.dexmimicgen.replay import make_robosuite_warp_replay_env
from onedemo.learning.option_ppo import PhaseManager
from onedemo.learning.option_rollout import collect_option_rollout


def _write_video(frames, output_dir, prefix, fps):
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


def _worker_main(connection, worker_id, init_kwargs):
    replay = None
    try:
        # MuJoCo should not inherit the parent's OpenMP thread pool.
        torch.set_num_threads(1)
        seed = int(init_kwargs["seed"]) + int(worker_id) * 100003
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        replay = make_robosuite_warp_replay_env(**init_kwargs["env_kwargs"])
        manager = PhaseManager(
            obs_dim=replay.observation_dim,
            num_transforms=init_kwargs["num_transforms"],
            num_duration_bins=init_kwargs["num_duration_bins"],
            residual_dim=init_kwargs["residual_dim"],
            residual_logstd_init=init_kwargs["residual_logstd_init"],
            num_arms=init_kwargs["num_arms"],
            num_demo_ids=1,
            demo_embedding_dim=16,
        )
        connection.send(
            {
                "type": "ready",
                "worker_id": worker_id,
                "metadata": {
                    "observation_dim": replay.observation_dim,
                    "trajectory_length": replay.trajectory_length,
                    "demo_key": replay.reference.demo_key,
                    "arm_names": replay.reference.arm_names,
                    "phase_sequence": tuple(replay.reference.phase_sequence),
                    "phase_sequences": tuple(replay.reference.phase_sequences),
                    "policy_observation": replay.policy_observation_layout.checkpoint_metadata(),
                },
            }
        )
        while True:
            command = connection.recv()
            if command["type"] == "close":
                break
            if command["type"] != "collect":
                raise ValueError("unknown worker command {!r}".format(command["type"]))

            state_dict = {
                key: torch.from_numpy(value)
                for key, value in command["state_dict"].items()
            }
            manager.load_state_dict(state_dict, strict=True)
            manager.eval()
            replay.set_nut_yaw_range(command.get("nut_yaw_range"))
            if command.get("nut_yaw_ranges") is not None:
                replay.set_nut_yaw_ranges(command["nut_yaw_ranges"])
            results = []
            video_paths = []
            capture_count = int(command.get("capture_video_count", 0))
            for episode_index in range(int(command["episodes"])):
                frames = []
                if episode_index < capture_count:
                    frame_skip = max(1, int(command.get("video_skip", 1)))
                    frame_index = [0]

                    def capture_frame(current_replay):
                        if frame_index[0] % frame_skip == 0:
                            frames.append(
                                current_replay.env.render(
                                    mode="rgb_array",
                                    height=int(command["video_height"]),
                                    width=int(command["video_width"]),
                                    camera_name=command["video_camera"],
                                )
                            )
                        frame_index[0] += 1

                    callback = capture_frame
                else:
                    callback = None
                rollout = collect_option_rollout(
                    replay=replay,
                    manager=manager,
                    commit_steps=command["commit_steps"],
                    device="cpu",
                    greedy=command["greedy"],
                    epsilon=command["epsilon"],
                    active_component=command["active_component"],
                    frozen_residual_mode=command["frozen_residual_mode"],
                    uniform_residual_exploration=command["uniform_residual_exploration"],
                    residual_explore_scale=command["residual_explore_scale"],
                    use_milestone_rewards=command["use_milestone_rewards"],
                    terminal_success_weight=command["terminal_success_weight"],
                    frame_callback=callback,
                )
                results.append(rollout)
                if callback is not None:
                    path = _write_video(
                        frames,
                        command["video_dir"],
                        "{}_worker{}_episode{}_{}".format(
                            command["video_prefix"],
                            worker_id,
                            episode_index,
                            "success" if rollout.terminal_success else "failure",
                        ),
                        command["video_fps"],
                    )
                    if path is not None:
                        video_paths.append(path)
            connection.send(
                {
                    "type": "result",
                    "worker_id": worker_id,
                    "rollouts": results,
                    "video_paths": video_paths,
                }
            )
    except Exception:
        try:
            connection.send(
                {
                    "type": "error",
                    "worker_id": worker_id,
                    "traceback": traceback.format_exc(),
                }
            )
        except Exception:
            pass
    finally:
        if replay is not None:
            replay.close()
        connection.close()


class RobosuiteWorkerPool(object):
    """Persistent spawn workers, one independent replay env per process."""

    def __init__(
        self,
        dataset_path,
        config_path,
        demo_key,
        num_workers,
        num_duration_bins,
        residual_dim,
        residual_logstd_init,
        residual_pos_scale,
        residual_rot_scale,
        residual_rot_scale_xyz=None,
        phase_residual_scales=None,
        residual_frame="world",
        fixed_settle_steps=None,
        interpolate_from_last_target_pose=None,
        transition_interpolation_mode="last_target",
        transition_pos_step_size=0.01,
        transition_rot_step_size=0.0872664626,
        transition_pos_tolerance=0.01,
        transition_rot_tolerance=0.0872664626,
        transition_max_steps=50,
        seed=1,
        capture_video=False,
    ):
        self.num_workers = int(num_workers)
        if self.num_workers <= 0:
            raise ValueError("num_workers must be positive")
        self._connections = []
        self._processes = []
        context = mp.get_context("spawn")
        env_kwargs = {
            "dataset_path": dataset_path,
            "config_path": config_path,
            "demo_key": demo_key,
            "residual_pos_scale": residual_pos_scale,
            "residual_rot_scale": residual_rot_scale,
            "residual_rot_scale_xyz": residual_rot_scale_xyz,
            "phase_residual_scales": phase_residual_scales,
            "residual_frame": residual_frame,
            "fixed_settle_steps": fixed_settle_steps,
            "interpolate_from_last_target_pose": interpolate_from_last_target_pose,
            "transition_interpolation_mode": transition_interpolation_mode,
            "transition_pos_step_size": transition_pos_step_size,
            "transition_rot_step_size": transition_rot_step_size,
            "transition_pos_tolerance": transition_pos_tolerance,
            "transition_rot_tolerance": transition_rot_tolerance,
            "transition_max_steps": transition_max_steps,
            "render": False,
            "render_offscreen": bool(capture_video),
        }
        init_kwargs = {
            "env_kwargs": env_kwargs,
            "num_transforms": None,
            "num_arms": None,
            "num_duration_bins": int(num_duration_bins),
            "residual_dim": int(residual_dim),
            "residual_logstd_init": float(residual_logstd_init),
            "seed": int(seed),
        }
        # The phase count is read from the same JSON by every worker. Passing
        # None here avoids duplicating task parsing in the parent.
        from onedemo.backends.dexmimicgen.reference import load_target_plan_reference

        reference = load_target_plan_reference(dataset_path, config_path, demo_key)
        init_kwargs["num_transforms"] = reference.num_transforms
        init_kwargs["num_arms"] = reference.num_arms
        for worker_id in range(self.num_workers):
            parent, child = context.Pipe()
            process = context.Process(
                target=_worker_main,
                args=(child, worker_id, init_kwargs),
                daemon=True,
            )
            process.start()
            child.close()
            self._connections.append(parent)
            self._processes.append(process)
        ready = []
        for worker_id, connection in enumerate(self._connections):
            if not connection.poll(120.0):
                self.close()
                raise RuntimeError(
                    "timed out waiting for robosuite worker {}".format(worker_id)
                )
            ready.append(connection.recv())
        for message in ready:
            if message.get("type") != "ready":
                self.close()
                raise RuntimeError("worker failed to initialize: {}".format(message))
        self.metadata = ready[0]["metadata"]
        for message in ready[1:]:
            if message["metadata"] != self.metadata:
                self.close()
                raise RuntimeError("worker metadata mismatch")

    @staticmethod
    def _counts(total, workers):
        total = int(total)
        if total < 0:
            raise ValueError("episode count must be non-negative")
        base, remainder = divmod(total, int(workers))
        return [base + (index < remainder) for index in range(int(workers))]

    @staticmethod
    def _state_dict_cpu(manager):
        return {
            key: value.detach().cpu().numpy().copy()
            for key, value in manager.state_dict().items()
        }

    def collect(
        self,
        manager,
        episodes,
        commit_steps,
        epsilon,
        active_component,
        frozen_residual_mode,
        uniform_residual_exploration,
        residual_explore_scale,
        use_milestone_rewards=False,
        terminal_success_weight=2.0,
        greedy=False,
        video_episodes=0,
        video_dir=None,
        video_prefix="eval",
        video_camera="agentview",
        video_height=512,
        video_width=512,
        video_fps=20,
        video_skip=1,
        nut_yaw_range=None,
        nut_yaw_ranges=None,
    ):
        if int(video_episodes) > 0 and video_dir is None:
            raise ValueError("video_dir is required when video_episodes is positive")
        counts = self._counts(episodes, self.num_workers)
        remaining_video = int(video_episodes)
        state_dict = self._state_dict_cpu(manager)
        for worker_id, (connection, count) in enumerate(zip(self._connections, counts)):
            capture_count = min(count, max(0, remaining_video))
            remaining_video -= capture_count
            if count <= 0:
                continue
            connection.send(
                {
                    "type": "collect",
                    "state_dict": state_dict,
                    "episodes": count,
                    "commit_steps": int(commit_steps),
                    "epsilon": float(epsilon),
                    "active_component": active_component,
                    "frozen_residual_mode": frozen_residual_mode,
                    "uniform_residual_exploration": bool(uniform_residual_exploration),
                    "residual_explore_scale": float(residual_explore_scale),
                    "use_milestone_rewards": bool(use_milestone_rewards),
                    "terminal_success_weight": float(terminal_success_weight),
                    "greedy": bool(greedy),
                    "capture_video_count": capture_count,
                    "video_dir": video_dir,
                    "video_prefix": video_prefix,
                    "video_camera": video_camera,
                    "video_height": int(video_height),
                    "video_width": int(video_width),
                    "video_fps": int(video_fps),
                    "video_skip": int(video_skip),
                    "nut_yaw_range": nut_yaw_range,
                    "nut_yaw_ranges": nut_yaw_ranges,
                }
            )
        rollouts = []
        video_paths = []
        for connection, count in zip(self._connections, counts):
            if count <= 0:
                continue
            message = connection.recv()
            if message.get("type") == "error":
                raise RuntimeError(
                    "robosuite worker {} failed:\n{}".format(
                        message.get("worker_id"), message.get("traceback")
                    )
                )
            if message.get("type") != "result":
                raise RuntimeError("unexpected worker response: {}".format(message))
            rollouts.extend(message["rollouts"])
            video_paths.extend(message.get("video_paths", []))
        return rollouts, video_paths

    def close(self):
        for connection in self._connections:
            try:
                connection.send({"type": "close"})
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process in self._processes:
            process.join(timeout=10.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5.0)
        for connection in self._connections:
            connection.close()
        self._connections = []
        self._processes = []
