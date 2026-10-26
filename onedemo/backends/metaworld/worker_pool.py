"""Persistent spawned workers for deterministic MetaWorld rollout collection."""

from __future__ import annotations

import multiprocessing as mp
import random
import traceback

import numpy as np
import torch

from onedemo.learning.option_ppo import PhaseManager
from onedemo.learning.option_rollout import collect_option_rollout
from onedemo.backends.metaworld.replay import MetaWorldReplay, load_metaworld_program


def episode_policy_seed(base_seed, episode_seed):
    """Map a rollout identity to a stable, positive torch-compatible seed."""
    modulus = 2**31 - 1
    return int(
        (int(base_seed) * 1_000_003 + int(episode_seed) * 9_176 + 12_345)
        % modulus
    )


def _seed_policy_rng(base_seed, episode_seed):
    seed = episode_policy_seed(base_seed, episode_seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _rollout_kwargs(request):
    return {
        "commit_steps": int(request.commit_steps),
        "device": "cpu",
        "greedy": False,
        "epsilon": float(request.epsilon),
        "active_component": request.active_component,
        "frozen_residual_mode": request.frozen_residual_mode,
        "uniform_residual_exploration": bool(
            request.uniform_residual_exploration
        ),
        "residual_explore_scale": float(request.residual_explore_scale),
        "use_milestone_rewards": bool(request.use_milestone_rewards),
        "use_goal_occupancy_reward": bool(request.use_goal_occupancy_reward),
        "terminal_success_weight": float(request.terminal_success_weight),
    }


def collect_seeded_rollouts(
    replay,
    manager,
    request,
    first_episode_seed,
    policy_seed,
    preserve_rng=True,
):
    """Collect a contiguous, scheduling-independent episode seed range."""
    rng_state = None
    if preserve_rng:
        rng_state = (
            random.getstate(),
            np.random.get_state(),
            torch.get_rng_state(),
        )
    try:
        kwargs = _rollout_kwargs(request)
        rollouts = []
        for episode_index in range(int(request.episodes)):
            reset_seed = int(first_episode_seed) + episode_index
            _seed_policy_rng(policy_seed, reset_seed)
            rollouts.append(
                collect_option_rollout(
                    replay=replay,
                    manager=manager,
                    reset_seed=reset_seed,
                    **kwargs,
                )
            )
        return rollouts
    finally:
        if rng_state is not None:
            random.setstate(rng_state[0])
            np.random.set_state(rng_state[1])
            torch.set_rng_state(rng_state[2])


def _worker_main(connection, worker_id, init_kwargs):
    replay = None
    try:
        torch.set_num_threads(1)
        worker_seed = int(init_kwargs["policy_seed"]) + int(worker_id) * 100_003
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)
        reference = load_metaworld_program(
            init_kwargs["reference_path"], init_kwargs["task_config_path"]
        )
        replay = MetaWorldReplay(reference, **init_kwargs["replay_kwargs"])
        manager = PhaseManager(
            obs_dim=replay.observation_dim,
            num_transforms=init_kwargs["num_transforms"],
            num_duration_bins=init_kwargs["num_duration_bins"],
            residual_dim=init_kwargs["residual_dim"],
            residual_logstd_init=init_kwargs["residual_logstd_init"],
            hidden_dim=init_kwargs["hidden_dim"],
            num_arms=1,
            num_demo_ids=init_kwargs["num_demo_ids"],
            demo_embedding_dim=init_kwargs["demo_embedding_dim"],
        )
        connection.send(
            {
                "type": "ready",
                "worker_id": worker_id,
                "metadata": {
                    "observation_dim": replay.observation_dim,
                    "trajectory_length": replay.trajectory_length,
                    "phase_names": tuple(reference.phase_names),
                },
            }
        )
        while True:
            command = connection.recv()
            if command["type"] == "close":
                break
            if command["type"] != "collect":
                raise ValueError("unknown worker command {!r}".format(command["type"]))
            manager.load_state_dict(
                {
                    key: torch.from_numpy(value)
                    for key, value in command["state_dict"].items()
                },
                strict=True,
            )
            manager.eval()
            request = command["request"]
            rollouts = collect_seeded_rollouts(
                replay=replay,
                manager=manager,
                request=request,
                first_episode_seed=command["first_episode_seed"],
                policy_seed=init_kwargs["policy_seed"],
                preserve_rng=False,
            )
            connection.send(
                {
                    "type": "result",
                    "worker_id": worker_id,
                    "rollouts": rollouts,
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


class MetaWorldWorkerPool:
    """Collect MetaWorld episodes concurrently with one env per process."""

    def __init__(
        self,
        reference_path,
        task_config_path,
        replay_kwargs,
        num_workers,
        num_transforms,
        num_duration_bins,
        residual_dim,
        residual_logstd_init,
        hidden_dim,
        num_demo_ids,
        demo_embedding_dim,
        policy_seed,
        timeout=3600.0,
    ):
        self.num_workers = int(num_workers)
        if self.num_workers <= 1:
            raise ValueError("MetaWorldWorkerPool requires at least two workers")
        self.timeout = float(timeout)
        if self.timeout <= 0.0:
            raise ValueError("worker timeout must be positive")
        self._connections = []
        self._processes = []
        init_kwargs = {
            "reference_path": str(reference_path),
            "task_config_path": str(task_config_path),
            "replay_kwargs": dict(replay_kwargs),
            "num_transforms": int(num_transforms),
            "num_duration_bins": int(num_duration_bins),
            "residual_dim": int(residual_dim),
            "residual_logstd_init": float(residual_logstd_init),
            "hidden_dim": int(hidden_dim),
            "num_demo_ids": int(num_demo_ids),
            "demo_embedding_dim": int(demo_embedding_dim),
            "policy_seed": int(policy_seed),
        }
        context = mp.get_context("spawn")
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
        try:
            ready = [
                self._receive(connection, "initialization")
                for connection in self._connections
            ]
            for message in ready:
                self._check_message(message, "ready")
            self.metadata = ready[0]["metadata"]
            if any(
                message["metadata"] != self.metadata for message in ready[1:]
            ):
                raise RuntimeError("MetaWorld worker metadata mismatch")
        except Exception:
            self.close()
            raise

    @staticmethod
    def _counts(total, workers):
        total = int(total)
        workers = int(workers)
        if total < 0:
            raise ValueError("episode count must be non-negative")
        if workers <= 0:
            raise ValueError("worker count must be positive")
        base, remainder = divmod(total, workers)
        return [base + int(index < remainder) for index in range(workers)]

    @staticmethod
    def _state_dict_cpu(manager):
        return {
            key: value.detach().cpu().numpy().copy()
            for key, value in manager.state_dict().items()
        }

    def _receive(self, connection, operation):
        if not connection.poll(self.timeout):
            raise RuntimeError("timed out during MetaWorld worker {}".format(operation))
        return connection.recv()

    @staticmethod
    def _check_message(message, expected):
        if message.get("type") == "error":
            raise RuntimeError(
                "MetaWorld worker {} failed:\n{}".format(
                    message.get("worker_id"), message.get("traceback")
                )
            )
        if message.get("type") != expected:
            raise RuntimeError("unexpected MetaWorld worker response: {}".format(message))

    def collect(self, manager, request, first_episode_seed):
        counts = self._counts(request.episodes, self.num_workers)
        offsets = np.cumsum([0] + counts[:-1]).tolist()
        state_dict = self._state_dict_cpu(manager)
        for connection, count, offset in zip(self._connections, counts, offsets):
            if count <= 0:
                continue
            worker_request = type(request)(
                **{
                    **request.__dict__,
                    "episodes": count,
                }
            )
            connection.send(
                {
                    "type": "collect",
                    "state_dict": state_dict,
                    "request": worker_request,
                    "first_episode_seed": int(first_episode_seed) + offset,
                }
            )
        rollouts = []
        for connection, count in zip(self._connections, counts):
            if count <= 0:
                continue
            message = self._receive(connection, "collection")
            self._check_message(message, "result")
            rollouts.extend(message["rollouts"])
        return rollouts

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
