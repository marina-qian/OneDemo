import unittest

from onedemo.backends.dexmimicgen.worker_pool import RobosuiteWorkerPool


class WorkerPoolTest(unittest.TestCase):
    def test_balanced_episode_counts(self):
        self.assertEqual(RobosuiteWorkerPool._counts(8, 4), [2, 2, 2, 2])
        self.assertEqual(RobosuiteWorkerPool._counts(10, 4), [3, 3, 2, 2])
        self.assertEqual(RobosuiteWorkerPool._counts(2, 4), [1, 1, 0, 0])

    def test_negative_episode_count_rejected(self):
        with self.assertRaises(ValueError):
            RobosuiteWorkerPool._counts(-1, 2)


if __name__ == "__main__":
    unittest.main()
