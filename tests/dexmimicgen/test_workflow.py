import argparse
import h5py
import json
from pathlib import Path
import unittest

from onedemo.backends.dexmimicgen.launch import CONFIG_ROOT, experiment_commands
from onedemo.backends.dexmimicgen.bc import prepare_config
from onedemo.backends.dexmimicgen.reference import load_phase_specs


class WorkflowTest(unittest.TestCase):
    def test_all_27_runs_have_consistent_source_configs(self):
        args = argparse.Namespace(task="all", seeds=None, dataset_root="data/dexmimicgen", output_dir="runs/test", track=False)
        commands = list(experiment_commands(args, []))
        self.assertEqual(len(commands), 27)
        identities = set()
        for command in commands:
            value = lambda flag: command[command.index(flag) + 1]
            config = Path(value("--config"))
            self.assertRegex(value("--demo-key"), r"^demo_\d+$")
            self.assertNotIn("--source-demo-manifest", command)
            arms, phases = load_phase_specs(config)
            self.assertEqual(len(arms), 2)
            self.assertGreater(len(phases), 2)
            identities.add(value("--run-name"))
        self.assertEqual(len(identities), 27)

    def test_reference_choices_and_seed_mapping_match_source(self):
        specs = json.loads((CONFIG_ROOT / "experiments.json").read_text())["tasks"]
        self.assertEqual(specs["assembly"]["demo_key"], "demo_381")
        self.assertEqual(specs["threading"]["demo_key"], "demo_144")
        for task in specs:
            config = prepare_config(task, "dataset.hdf5", "runs/bc", option_seed=3)
            self.assertEqual(config["train"]["seed"], 203)
            self.assertEqual(config["experiment"]["rollout"]["n"], 50)
            if task in {"coffee", "pouring", "can_sort"}:
                self.assertFalse(config["train"].get("target_pose", {}).get("enabled", False))
                self.assertTrue(all(key.startswith("action_dict/") for key in config["train"]["action_keys"]))
            else:
                self.assertTrue(config["train"]["target_pose"]["enabled"])
            self.assertFalse(config["experiment"]["rollout"]["batched"])
            self.assertTrue(Path(config["train"]["data"]).is_absolute())

    def test_bc_action_route_matches_reference_controller_actions(self):
        specs = json.loads((CONFIG_ROOT / "experiments.json").read_text())["tasks"]
        for task, spec in specs.items():
            reference = Path("data/dexmimicgen/references") / spec["dataset"]
            with self.subTest(task=task), h5py.File(reference, "r") as dataset:
                source_keys = dataset[f"data/{spec['demo_key']}/action_dict"]
                source_is_relative = "right_rel_pos" in source_keys
                config = prepare_config(task, "dataset.hdf5", "runs/bc", 1)
                action_keys = config["train"]["action_keys"]
                target_pose = config["train"].get("target_pose", {})
                if source_is_relative:
                    self.assertTrue(all(key.startswith("target_dict/") for key in action_keys))
                    self.assertTrue(target_pose["enabled"])
                    self.assertEqual(target_pose["controller_input_type"], "delta")
                else:
                    self.assertIn("right_abs_pos", source_keys)
                    self.assertTrue(all(key.startswith("action_dict/") for key in action_keys))
                    self.assertFalse(target_pose.get("enabled", False))


if __name__ == "__main__":
    unittest.main()
