"""Task selection must compare against the matching baseline task subset."""

import unittest

import numpy as np

from onedemo.analysis.metaworld.aggregate_results import baseline_for_tasks


class BaselineSubsetTests(unittest.TestCase):
    def setUp(self):
        self.report = {
            "seeds": [0, 1],
            "task_seed_curves": {
                "pick-place": {"0": [0.2, 0.4], "1": [0.6, 0.8]},
                "push": {"0": [0.8, 0.6], "1": [0.4, 0.2]},
            },
        }

    def test_single_task_uses_only_that_task(self):
        mean, lower, upper = baseline_for_tasks(self.report, ["pick_place"])
        np.testing.assert_allclose(mean, [0.4, 0.6])
        np.testing.assert_allclose(lower, [0.008, 0.208])
        np.testing.assert_allclose(upper, [0.792, 0.992])

    def test_tasks_are_averaged_within_each_seed(self):
        mean, lower, upper = baseline_for_tasks(self.report, ["pick_place", "push"])
        for values in (mean, lower, upper):
            np.testing.assert_allclose(values, [0.5, 0.5])


if __name__ == "__main__":
    unittest.main()
