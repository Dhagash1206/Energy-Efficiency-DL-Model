import unittest

from hardware_aware_selective_feedback import phase0


def sweep(spec):
    """spec: {(depth, length): (j_per_token, {prompt_id: mismatched})}."""
    records = []
    for (d, k), (jpt, bad) in spec.items():
        requests = []
        for repeat in range(2):
            for p in range(10):
                pid = f"p{p}"
                requests.append({
                    "prompt_id": pid, "repeat": repeat, "energy_j": jpt * 100,
                    "generated_tokens": 100, "latency_s": 1.0,
                    "greedy_match": not (bad.get(pid) and repeat == 0),
                })
        records.append({"depth": d, "draft_length": k, "energy_j_per_token": jpt, "requests": requests})
    return {"sweep_records": records}


class Phase0Tests(unittest.TestCase):
    def setUp(self):
        self.report = sweep({
            (0, 0): (1.00, {}),
            (4, 2): (0.80, {"p3": True}),   # cheapest, but one mismatch
            (8, 2): (0.90, {}),
        })

    def test_rules_select_differently(self):
        r = phase0.analyse(self.report, bootstraps=200)
        self.assertEqual(r["selection"]["strict"], "d8_k2")
        self.assertEqual(r["selection"]["unfiltered"], "d4_k2")
        self.assertEqual(r["selection"]["margin"], "d8_k2")
        self.assertEqual(len(r["mismatch_table"]), 1)
        self.assertAlmostEqual(r["ratio_to_ordinary"]["d4_k2"]["ratio"], 0.8)

    def test_margin_rule_admits_explained_mismatch(self):
        r = phase0.analyse(self.report, explained={("d4_k2", "p3")}, bootstraps=200)
        self.assertEqual(r["selection"]["margin"], "d4_k2")

    def test_bootstrap_counts_resamples_without_the_bad_prompt(self):
        r = phase0.analyse(self.report, bootstraps=500)
        shares = r["selection_stability"]["strict"]["win_share"]
        # P(p3 not drawn in 10 draws) = 0.9**10 ~ 0.35, so d4_k2 wins about a third.
        self.assertGreater(shares.get("d4_k2", 0), 0.2)
        self.assertLess(shares.get("d4_k2", 0), 0.5)
        self.assertTrue(r["selection_stability"]["unfiltered"]["freeze"])

    def test_write_frozen_matches_runner_format(self):
        import json, tempfile
        from pathlib import Path
        r = phase0.analyse(self.report, bootstraps=200)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "frozen.json"
            phase0.write_frozen(r, "strict", path)
            action = json.loads(path.read_text())["chosen_fixed_action"]
        self.assertEqual((action["depth"], action["draft_length"]), (8, 2))
        self.assertEqual(action["name"], "fixed_d8_k2")

    def test_markdown_renders(self):
        text = phase0.markdown(phase0.analyse(self.report, bootstraps=50), "T")
        self.assertIn("| d4_k2 |", text)


if __name__ == "__main__":
    unittest.main()
