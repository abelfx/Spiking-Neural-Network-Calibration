import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from confirmation import assess_candidate  # noqa: E402
from experiment import run_confirmed_afdc  # noqa: E402


class ConfirmationTest(unittest.TestCase):
    def test_requires_both_noninferiority_and_spike_savings(self):
        correct = np.ones(2048, dtype=bool)
        worse = correct.copy()
        worse[:64] = False
        checkpoint = (4096, correct)

        accepted = assess_candidate(checkpoint, (2048, correct), max_drop=0.01, alpha=0.05)
        self.assertTrue(accepted.accepted)
        self.assertGreater(accepted.upper_drop, 0)
        self.assertLessEqual(accepted.upper_drop, 0.01)

        rejected = assess_candidate(checkpoint, (2048, worse), max_drop=0.01, alpha=0.05)
        self.assertFalse(rejected.accepted)
        self.assertGreater(rejected.upper_drop, rejected.mean_drop)
        no_savings = assess_candidate(checkpoint, checkpoint, max_drop=0.01, alpha=0.05)
        self.assertFalse(no_savings.accepted)

    def test_repeated_recordings_do_not_increase_independent_sample_size(self):
        baseline = np.ones(4096, dtype=bool)
        groups = np.repeat(np.arange(4), 1024)
        decision = assess_candidate(
            (4096, baseline), (2048, baseline), max_drop=0.01, alpha=0.05, groups=groups,
        )
        self.assertEqual(decision.n_units, 4)
        self.assertFalse(decision.accepted)

    def test_group_means_receive_equal_weight(self):
        baseline = np.ones(4, dtype=bool)
        calibrated = np.array([False, False, False, True])
        decision = assess_candidate(
            (4, baseline), (2, calibrated), max_drop=0.01, alpha=0.05,
            groups=["first", "first", "first", "second"],
        )
        self.assertEqual(decision.mean_drop, 0.5)

    def test_rejects_shared_groups_even_with_disjoint_recordings(self):
        with self.assertRaisesRegex(ValueError, "groups must be disjoint"):
            run_confirmed_afdc(
                None, np.zeros(4), None, [0, 1], [2, 3],
                seed=0, groups=[0, 1, 1, 2],
            )


if __name__ == "__main__":
    unittest.main()
