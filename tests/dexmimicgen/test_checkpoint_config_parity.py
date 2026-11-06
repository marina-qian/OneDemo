"""Guard release settings against snapshots read from the original checkpoints."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import unittest

from onedemo.backends.dexmimicgen.launch import ROOT, experiment_commands
from onedemo.backends.dexmimicgen.policy_observation import make_policy_observation_layout
from onedemo.backends.dexmimicgen.reference import load_target_plan_reference
from onedemo.backends.dexmimicgen.train import build_parser


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class CheckpointConfigParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = json.loads((ROOT / "requirements/dexmimicgen-config-audit.json").read_text())

    def test_all_nine_task_programs_and_training_arguments_match_checkpoints(self):
        for task, record in self.audit["tasks"].items():
            with self.subTest(task=task):
                expected = dict(self.audit["expected_common_args"], **record["expected_args_overrides"])
                expected.update(record.get("release_args_overrides", {}))
                workflow = argparse.Namespace(
                    task=task, seeds=[record["recorded_training_seed"]],
                    dataset_root=str(ROOT / "data/dexmimicgen/references"),
                    output_dir="runs/checkpoint_config_test", track=False,
                )
                command = next(experiment_commands(workflow, []))
                actual = vars(build_parser().parse_args(command[3:]))
                for key in expected.keys() & actual.keys():
                    self.assertEqual(actual[key], expected[key], f"{task}: {key}")
                self.assertEqual(expected.keys() - actual.keys(), {
                    "num_demo_ids", "demo_embedding_dim", "num_duration_bins", "train_residual_only",
                })
                config = Path(actual["config"])
                self.assertEqual(hashlib.sha256(config.read_bytes()).hexdigest(), record["task_json_sha256"])
                reference = load_target_plan_reference(actual["dataset"], config, actual["demo_key"])
                self.assertEqual([list(sequence) for sequence in reference.phase_sequences], record["phase_sequences"])
                bins = actual["max_phase_bins"] or math.ceil(reference.trajectory_length / actual["commit_steps"])
                self.assertEqual(bins, expected["num_duration_bins"])
                layout = make_policy_observation_layout(reference)
                self.assertEqual(layout.observation_dim, record["observation_dim"])
                self.assertEqual(canonical_sha(layout.checkpoint_metadata()), record["policy_observation_sha256"])

    def test_bc_training_hyperparameters_match_source_templates(self):
        for task, record in self.audit["tasks"].items():
            with self.subTest(task=task):
                config = json.loads((ROOT / "train_configs/dexmimicgen/bc" / (task + ".json")).read_text())
                config["experiment"].pop("name")
                config["train"].pop("data")
                config["train"].pop("output_dir")
                config.get("meta", {}).pop("hp_base_config_file", None)
                self.assertEqual(canonical_sha(config), record["bc_template"]["hyperparameters_sha256"])


if __name__ == "__main__":
    unittest.main()
