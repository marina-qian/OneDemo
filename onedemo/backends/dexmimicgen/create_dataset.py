"""Generate a robomimic dataset from a trained Option-PPO checkpoint."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path
import random
import shutil
import sys
import tempfile

import h5py
import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from onedemo.backends.dexmimicgen.trajectory_dataset import (
    ReplayEpisodeRecorder,
    RobomimicDatasetWriter,
    merge_dataset_shards,
)
from onedemo.backends.dexmimicgen.replay import make_robosuite_warp_replay_env
from onedemo.learning import collect_option_rollout
from onedemo.learning.option_ppo import PhaseManager


def build_parser():
    parser = argparse.ArgumentParser(
        description="Generate successful robomimic trajectories from Option-PPO."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--demo-key", default=None)
    parser.add_argument("--num-success", type=int, default=1000)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--max-attempts-per-worker",
        type=int,
        default=0,
        help="zero keeps trying until each worker reaches its success quota",
    )
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument(
        "--camera-names",
        nargs="+",
        default=None,
        help="camera names to render; default infers all image observations from the source demo",
    )
    parser.add_argument("--camera-height", type=int, default=84)
    parser.add_argument("--camera-width", type=int, default=84)
    return parser


def _load_checkpoint(path):
    payload = torch.load(
        str(path), map_location="cpu", weights_only=False
    )
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError("checkpoint must contain a model state dictionary")
    return payload


def _resolve_path(cli_value, payload, payload_key, args_key):
    value = cli_value
    if value is None:
        value = payload.get(payload_key)
    if value is None:
        value = payload.get("args", {}).get(args_key)
    if value is None:
        raise ValueError("could not resolve {} from CLI or checkpoint".format(args_key))
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError("{} does not exist: {}".format(args_key, path))
    return path


def _checkpoint_spec(args, payload):
    checkpoint_args = dict(payload.get("args", {}))
    dataset = _resolve_path(args.dataset, payload, "dataset", "dataset")
    config = _resolve_path(args.config, payload, "config", "config")
    demo_key = args.demo_key or payload.get("demo_key") or checkpoint_args.get(
        "demo_key", "demo_0"
    )
    required = (
        "commit_steps",
        "num_duration_bins",
        "residual_dim",
        "residual_logstd_init",
        "residual_pos_scale",
        "residual_rot_scale",
        "residual_frame",
    )
    missing = [key for key in required if key not in checkpoint_args and key not in payload]
    if missing:
        raise KeyError("checkpoint is missing generation settings {}".format(missing))

    def setting(key, default=None):
        return checkpoint_args.get(key, payload.get(key, default))

    if int(setting("num_demo_ids", 1)) != 1 or int(setting("demo_embedding_dim", 16)) != 16:
        raise ValueError("checkpoint must use the single-demo reproduction architecture")

    camera_names = args.camera_names
    if camera_names is None:
        with h5py.File(dataset, "r") as source:
            obs_path = "data/{}/obs".format(demo_key)
            if obs_path not in source:
                raise KeyError("source dataset is missing {}".format(obs_path))
            camera_names = [
                key[:-len("_image")]
                for key in source[obs_path]
                if key.endswith("_image")
            ]
        if not camera_names:
            raise KeyError(
                "source observation schema has no image observations; "
                "pass --camera-names explicitly"
            )

    with h5py.File(dataset, "r") as source:
        action_keys = set(source["data/{}/action_dict".format(demo_key)])
    uses_absolute_actions = "right_abs_pos" in action_keys

    return {
        "checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
        "dataset": str(dataset),
        "config": str(config),
        "demo_key": str(demo_key),
        "commit_steps": int(setting("commit_steps")),
        "num_duration_bins": int(setting("num_duration_bins")),
        "residual_dim": int(setting("residual_dim")),
        "residual_logstd_init": float(setting("residual_logstd_init")),
        "residual_pos_scale": float(setting("residual_pos_scale")),
        "residual_rot_scale": float(setting("residual_rot_scale")),
        "residual_rot_scale_xyz": setting("residual_rot_scale_xyz"),
        "phase_residual_scales": setting("phase_residual_scale"),
        "residual_frame": str(setting("residual_frame")),
        "camera_names": tuple(camera_names),
        "camera_height": int(args.camera_height),
        "camera_width": int(args.camera_width),
        "progress_every": int(args.progress_every),
        "max_attempts": int(args.max_attempts_per_worker),
        "action_layout": "whole_body" if uses_absolute_actions else "interleaved",
        "action_representation": "absolute" if uses_absolute_actions else "relative",
    }


def _observation_spec(dataset_path, demo_key):
    with h5py.File(dataset_path, "r") as dataset:
        episode_path = "data/{}".format(demo_key)
        if episode_path not in dataset:
            raise KeyError("source dataset is missing {}".format(episode_path))
        observations = dataset[episode_path + "/obs"]
        # Robomimic stores ``object`` as a dataset-only concatenation of raw
        # object observations. Its environment wrapper does not expose that
        # aggregate key during replay, and image BC policies consume the
        # individual robot and camera observations instead.
        keys = tuple(sorted(key for key in observations if key != "object"))
        defaults = {}
        for key in keys:
            values = observations[key]
            sample_shape = values.shape[1:]
            feature_size = int(np.prod(sample_shape, dtype=np.int64))
            if feature_size <= 256 and not np.any(values[:]):
                defaults[key] = np.zeros(sample_shape, dtype=values.dtype)
        return keys, defaults


def _output_env_args(dataset_path, config_path):
    """Describe the environment actually used to generate output episodes.

    Source-demo metadata can name a fixed task variant even when the task
    config intentionally overrides it (for example, a blue Can Sort source
    demonstration replayed in ``TwoArmCanSortRandom``). Keep the source
    controller and rendering kwargs, but record the configured task name and
    environment overrides so downstream robomimic rollouts reconstruct the
    generation environment rather than the source environment.
    """
    with h5py.File(dataset_path, "r") as source:
        raw_env_args = source["data"].attrs["env_args"]
    if isinstance(raw_env_args, bytes):
        raw_env_args = raw_env_args.decode("utf-8")
    env_args = json.loads(str(raw_env_args))
    if not isinstance(env_args, dict):
        raise TypeError("source env_args must decode to an object")

    with open(config_path, "r") as stream:
        config = json.load(stream)
    task_config = config.get("experiment", {}).get("task", {})
    configured_name = task_config.get("name")
    if configured_name is not None:
        env_args["env_name"] = configured_name
    env_kwargs = env_args.setdefault("env_kwargs", {})
    env_kwargs.update(task_config.get("env_meta_update_kwargs", {}))
    return json.dumps(env_args)


def _make_manager(replay, spec):
    manager = PhaseManager(
        obs_dim=replay.observation_dim,
        num_transforms=replay.reference.num_transforms,
        num_duration_bins=spec["num_duration_bins"],
        residual_dim=spec["residual_dim"],
        residual_logstd_init=spec["residual_logstd_init"],
        num_arms=replay.reference.num_arms,
        num_demo_ids=1,
        demo_embedding_dim=16,
    )
    payload = _load_checkpoint(spec["checkpoint"])
    manager.load_state_dict(payload["model"], strict=True)
    manager.eval()
    return manager


def _worker_generate(
    worker_id,
    quota,
    shard_path,
    spec,
    observation_keys,
    observation_defaults,
    env_args,
    seed,
):
    torch.set_num_threads(1)
    worker_seed = int(seed) + int(worker_id) * 100003
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)
    replay = None
    attempts = 0
    successes = 0
    try:
        replay = make_robosuite_warp_replay_env(
            dataset_path=spec["dataset"],
            config_path=spec["config"],
            demo_key=spec["demo_key"],
            render=False,
            render_offscreen=True,
            camera_names=spec["camera_names"],
            camera_height=spec["camera_height"],
            camera_width=spec["camera_width"],
            use_image_obs=True,
            residual_pos_scale=spec["residual_pos_scale"],
            residual_rot_scale=spec["residual_rot_scale"],
            residual_rot_scale_xyz=spec["residual_rot_scale_xyz"],
            phase_residual_scales=spec["phase_residual_scales"],
            residual_frame=spec["residual_frame"],
        )
        manager = _make_manager(replay, spec)
        with RobomimicDatasetWriter(
            shard_path,
            env_args=env_args,
            metadata={"worker_id": worker_id, "worker_seed": worker_seed},
            action_layout=spec["action_layout"],
            action_representation=spec["action_representation"],
        ) as writer:
            while successes < int(quota):
                if spec["max_attempts"] > 0 and attempts >= spec["max_attempts"]:
                    raise RuntimeError(
                        "worker {} reached {} attempts with {}/{} successes".format(
                            worker_id, attempts, successes, quota
                        )
                    )
                recorder = ReplayEpisodeRecorder(
                    observation_keys,
                    observation_defaults=observation_defaults,
                    record_datagen_info=True,
                )
                rollout = collect_option_rollout(
                    replay=replay,
                    manager=manager,
                    commit_steps=spec["commit_steps"],
                    device="cpu",
                    greedy=True,
                    frame_callback=recorder,
                )
                attempts += 1
                if rollout.terminal_success:
                    writer.add_episode(recorder.episode())
                    successes += 1
                    if (
                        spec["progress_every"] > 0
                        and successes % spec["progress_every"] == 0
                    ) or successes == quota:
                        print(
                            "worker {} successes={}/{} attempts={} rate={:.3f}".format(
                                worker_id,
                                successes,
                                quota,
                                attempts,
                                successes / float(attempts),
                            ),
                            flush=True,
                        )
        return {
            "worker_id": worker_id,
            "shard_path": str(shard_path),
            "successes": successes,
            "attempts": attempts,
        }
    finally:
        if replay is not None:
            replay.close()


def _quotas(total, workers):
    base, remainder = divmod(int(total), int(workers))
    return [base + (index < remainder) for index in range(int(workers))]


def main():
    args = build_parser().parse_args()
    if args.num_success <= 0 or args.num_workers <= 0:
        raise ValueError("num-success and num-workers must be positive")
    for name in ("camera_height", "camera_width"):
        if int(getattr(args, name)) <= 0:
            raise ValueError("{} must be positive".format(name.replace("_", "-")))
    if args.max_attempts_per_worker < 0 or args.progress_every < 0:
        raise ValueError("attempt and progress limits must be non-negative")

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError("checkpoint does not exist: {}".format(checkpoint))
    output = Path(args.output).expanduser().resolve()
    if output.exists():
        raise FileExistsError("output already exists: {}".format(output))
    output.parent.mkdir(parents=True, exist_ok=True)

    payload = _load_checkpoint(checkpoint)
    spec = _checkpoint_spec(args, payload)
    observation_keys, observation_defaults = _observation_spec(
        spec["dataset"], spec["demo_key"]
    )
    expected_image_keys = {"{}_image".format(name) for name in spec["camera_names"]}
    missing_images = sorted(expected_image_keys - set(observation_keys))
    if missing_images:
        raise KeyError("source observation schema is missing {}".format(missing_images))
    env_args = _output_env_args(spec["dataset"], spec["config"])

    worker_count = min(int(args.num_workers), int(args.num_success))
    quotas = _quotas(args.num_success, worker_count)
    staging = Path(
        tempfile.mkdtemp(prefix=".{}_shards_".format(output.stem), dir=str(output.parent))
    )
    print(
        "checkpoint={}\nsource={}::{}\noutput={}\nsuccesses={} workers={} cameras={}".format(
            checkpoint,
            spec["dataset"],
            spec["demo_key"],
            output,
            args.num_success,
            worker_count,
            list(spec["camera_names"]),
        )
    )
    results = []
    completed = False
    try:
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=worker_count, mp_context=context) as pool:
            futures = []
            for worker_id, quota in enumerate(quotas):
                shard = staging / "worker_{}.hdf5".format(worker_id)
                futures.append(
                    pool.submit(
                        _worker_generate,
                        worker_id,
                        quota,
                        shard,
                        spec,
                        observation_keys,
                        observation_defaults,
                        env_args,
                        args.seed,
                    )
                )
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                print(
                    "completed worker {worker_id}: {successes} successes in {attempts} attempts".format(
                        **result
                    ),
                    flush=True,
                )

        results.sort(key=lambda value: value["worker_id"])
        attempts = sum(value["attempts"] for value in results)
        shard_paths = [value["shard_path"] for value in results]
        count, total = merge_dataset_shards(
            shard_paths,
            output,
            metadata={
                "generator": "option_ppo",
                "generator_checkpoint": str(checkpoint),
                "source_dataset": spec["dataset"],
                "source_demo": spec["demo_key"],
                "generation_seed": int(args.seed),
                "generation_attempts": int(attempts),
            },
        )
        if count != int(args.num_success):
            raise RuntimeError("merged {} episodes, expected {}".format(count, args.num_success))
        completed = True
        print(
            "wrote {} successful trajectories ({} samples) from {} attempts to {}".format(
                count, total, attempts, output
            )
        )
    finally:
        if completed:
            shutil.rmtree(staging)
        else:
            print("generation did not complete; worker shards retained at {}".format(staging))


if __name__ == "__main__":
    main()
