"""Result aggregation gets tasks and evaluation schedules from train configs."""

import json
from pathlib import Path
import tempfile
import unittest

from onedemo.analysis.metaworld.aggregate_results import DEFAULT_CONFIG_DIR, load_task_configs


class AnalysisConfigTests(unittest.TestCase):
    def test_default_roster_and_schedules(self):
        rows = load_task_configs(DEFAULT_CONFIG_DIR)
        self.assertEqual(len(rows), 15)
        self.assertEqual([row['task_key'] for row in rows], sorted(row['task_key'] for row in rows))
        for row in rows:
            self.assertEqual(row['expected_updates'], list(range(17)))

    def test_independent_task_budgets_and_evaluation_intervals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for env, updates, interval in [('push-v3', 5, 2), ('pick-place-v3', 3, 1)]:
                config = {'env_name': env, 'training': {'num_updates': updates,
                          'eval_every': interval, 'eval_zero_residual_baselines': True}}
                (root / (env + '.json')).write_text(json.dumps(config))
            rows = {row['task_key']: row for row in load_task_configs(root)}
            self.assertEqual(rows['push']['expected_updates'], [0, 2, 4, 5])
            self.assertEqual(rows['pick_place']['expected_updates'], [0, 1, 2, 3])

    def test_empty_config_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'no task configs'):
                load_task_configs(Path(tmp))


if __name__ == '__main__':
    unittest.main()
