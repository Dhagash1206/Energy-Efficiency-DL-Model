import unittest

from hardware_aware_selective_feedback.review_analysis import (
    _t_cdf,
    analyze,
    sign_flip_p,
    tost,
)


class ReviewAnalysisTests(unittest.TestCase):
    def test_four_clusters_cannot_reach_significance(self):
        # Exact sign-flip floor with n=4 is 2/16: the reviewer's point 1.
        self.assertAlmostEqual(sign_flip_p([5.0, 6.0, 7.0, 8.0]), 0.125)

    def test_many_consistent_clusters_are_significant(self):
        self.assertLess(sign_flip_p([1.0 + 0.01 * i for i in range(20)]), 0.001)

    def test_t_cdf_reference_values(self):
        self.assertAlmostEqual(_t_cdf(0.0, 5), 0.5, places=6)
        self.assertAlmostEqual(_t_cdf(2.228, 10), 0.975, places=3)

    def test_tost_equivalence(self):
        tight = [0.01 * ((-1) ** i) for i in range(40)]
        self.assertTrue(tost(tight, margin=0.5)["equivalent"])
        self.assertFalse(tost([3.0, -3.0, 2.0, -2.5], margin=0.5)["equivalent"])

    def test_analyze_pairs_by_prompt_and_reports_lengths(self):
        rows = []
        for i in range(8):
            for policy, energy in (("ordinary", 50.0 + i), ("fixed", 40.0 + i), ("adaptive", 40.5 + i)):
                rows.append({
                    "split": "test", "policy": policy, "prompt_id": f"p{i}", "repeat": 0,
                    "dataset": "gsm8k", "energy_j": energy, "latency_s": 1.0,
                    "generated_tokens": 40, "finish_reason": "stop_string",
                })
        result = analyze([{"rows": rows}], samples=500)
        by = {(c["candidate"], c["baseline"], c["metric"]): c for c in result["comparisons"]}
        fixed = by[("fixed", "ordinary", "energy_j")]
        self.assertEqual(fixed["clusters"], 8)
        self.assertAlmostEqual(fixed["mean_diff_baseline_minus_candidate"], 10.0)
        self.assertIn("significant", fixed["verdict"])
        self.assertEqual(result["realism_and_thermal"]["lengths"]["gsm8k"]["finish_reasons"],
                         {"stop_string": 8})


if __name__ == "__main__":
    unittest.main()
