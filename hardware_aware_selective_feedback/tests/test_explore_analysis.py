import unittest

from hardware_aware_selective_feedback import explore_analysis


def _report():
    records = []
    for (d, k), scale in (((0, 0), 1.0), ((4, 3), 0.8)):
        reqs = []
        for i in range(6):
            capped = i < 2
            reqs.append({"prompt_id": f"p{i}", "dataset": "gsm8k" if i % 2 else "humaneval",
                         "repeat": 0, "generated_tokens": 100, "energy_j": 100.0 * scale,
                         "dynamic_energy_j": 60.0 * (scale if capped else 1.0),
                         "hit_token_limit": capped, "greedy_match": True})
        records.append({"depth": d, "draft_length": k, "requests": reqs})
    return {"arguments": {"tokens": 512}, "sweep_records": records}


class ExploreAnalysisTest(unittest.TestCase):
    def test_ratio_and_cap_view(self):
        result = explore_analysis.analyse(_report())
        self.assertEqual(result["energy_key"], "dynamic_energy_j")
        by = {(c["candidate"], c["dataset"], c["view"]): c for c in result["comparisons"]}
        overall = by[("d4_k3", "all", "all_runs")]
        # Two of six prompts save 20 %: (2*48 + 4*60) / (6*60) = 0.9333...
        self.assertAlmostEqual(overall["ratio"], (2 * 48 + 4 * 60) / 360)
        self.assertAlmostEqual(by[("d4_k3", "all", "no_cap")]["ratio"], 1.0)
        self.assertEqual(result["by_policy"]["d0_k0"]["capped"], 2)
        self.assertIn("|", explore_analysis.markdown(result, "t"))


if __name__ == "__main__":
    unittest.main()
