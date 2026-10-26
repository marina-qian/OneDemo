"""Config loading and seed selection for the published pick-place experiment."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from onedemo.backends.metaworld.data import resolve_reference_path
from onedemo.backends.metaworld.train import parse_args


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "train_configs/metaworld/pick-place-v3.json"


class TrainingConfigTests(unittest.TestCase):
    def test_original_seed_settings(self):
        for seed in range(5):
            with self.subTest(seed=seed):
                args = parse_args(["--config", str(CONFIG), "--seed", str(seed)])
                self.assertEqual(args.num_updates, 16)
                self.assertEqual(args.episodes_per_update, 159)
                self.assertEqual(args.num_workers, 32)
                self.assertEqual(args.control_mode, "mocap_target")
                self.assertEqual(args.train_component, "alternating")
                self.assertEqual(args.train_episode_seed_base, seed * 100000)
                self.assertEqual(args.eval_task_set_seed, seed + 2)
                self.assertEqual(args.eval_seed, 1000000 + seed * 100000)
                self.assertTrue(args.run_name.endswith("_s{}".format(seed)))
                self.assertEqual(
                    resolve_reference_path(CONFIG),
                    ROOT / "data/metaworld/pick-place-v3/reference.npz",
                )

    def test_explicit_overrides(self):
        args = parse_args([
            "--task-config", str(CONFIG), "--seed", "2", "--num-updates", "1",
            "--no-track", "--no-eval-at-start", "--output-dir", "/tmp/custom-run",
        ])
        self.assertEqual(args.num_updates, 1)
        self.assertFalse(args.track)
        self.assertFalse(args.eval_at_start)
        self.assertEqual(args.output_dir, "/tmp/custom-run")
        self.assertEqual(args.eval_seed, 1200000)

    def test_invalid_settings_are_rejected(self):
        for settings in ({"num_updats": 16}, {"num_updates": "wrong"},
                         {"control_mode": "wrong"}, {"track": "false"}):
            with self.subTest(settings=settings), tempfile.TemporaryDirectory() as tmp:
                manifest = json.loads(CONFIG.read_text())
                manifest["training"] = settings
                manifest.pop("seed_schedule")
                path = Path(tmp) / "config.json"
                path.write_text(json.dumps(manifest))
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parse_args(["--config", str(path)])

    def test_seed_17_uses_original_seed_schedule(self):
        args = parse_args(["--config", str(CONFIG), "--seed", "17"])
        self.assertEqual(args.seed, 17)
        self.assertEqual(args.train_episode_seed_base, 1700000)
        self.assertEqual(args.eval_task_set_seed, 19)
        self.assertEqual(args.eval_seed, 2700000)
        self.assertTrue(args.run_name.endswith("_s17"))

    def test_explicit_options_override_seed_schedule(self):
        args = parse_args([
            "--config", str(CONFIG), "--seed", "17", "--eval-seed", "123",
            "--train-episode-seed-base", "456", "--run-name", "custom",
        ])
        self.assertEqual(args.eval_seed, 123)
        self.assertEqual(args.train_episode_seed_base, 456)
        self.assertEqual(args.run_name, "custom")

    def test_negative_seed_is_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--config", str(CONFIG), "--seed", "-1"])

    def test_invalid_seed_rule_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = json.loads(CONFIG.read_text())
            manifest["seed_schedule"]["eval_seed"]["stride"] = "100000"
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(manifest))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(["--config", str(path)])


if __name__ == "__main__":
    unittest.main()
