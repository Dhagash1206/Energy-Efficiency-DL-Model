import unittest

from hardware_aware_selective_feedback.selector import Action, Selector


def run(selector, action, j_per_token, tokens=100):
    selector.update(action, {"energy_j": j_per_token * tokens, "latency_s": 1.0},
                    {"tokens": [0] * tokens, "cycles": []})


class SelectorPriorTests(unittest.TestCase):
    """Replays the E1 failure: one expensive first request rules d4_k3 out for good."""

    def costs(self, selector):
        # First request of every arm; d4_k3 lands on a long, looping prompt.
        for arm in selector.arms:
            first = {(0, 0): 1.40, (4, 1): 1.35, (4, 3): 2.28, (8, 1): 1.50, (8, 3): 1.45}
            run(selector, arm, first[arm.key])

    def test_without_priors_one_bad_sample_excludes_the_best_arm(self):
        selector = Selector(depths=(4, 8), lengths=(1, 3), objective="energy")
        self.costs(selector)
        self.assertNotEqual(selector.choose().key, (4, 3))  # never tried again

    def test_priors_keep_the_calibrated_best_arm(self):
        priors = {(0, 0): 1.40, (4, 1): 1.33, (4, 3): 1.26, (8, 1): 1.45, (8, 3): 1.30}
        selector = Selector(depths=(4, 8), lengths=(1, 3), objective="energy",
                            priors=priors, prior_weight=3)
        self.costs(selector)
        chosen = selector.choose().key
        self.assertNotEqual(chosen, (0, 0))
        # Repeated real evidence still overrides a wrong prior.
        for _ in range(12):
            run(selector, Action(*chosen), 1.80)
        self.assertNotEqual(selector.choose().key, chosen)

    def test_priors_let_unexecuted_arms_start_from_calibration(self):
        selector = Selector(depths=(4,), lengths=(3,), objective="energy",
                            priors={(0, 0): 1.40, (4, 3): 1.26}, prior_weight=3)
        self.assertEqual(selector.choose().key, (4, 3))
        self.assertEqual(selector.summary()["prior_weight"], 3.0)


if __name__ == "__main__":
    unittest.main()
