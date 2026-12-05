import json
import random
import tempfile
import unittest
from pathlib import Path

from hardware_aware_selective_feedback import breakeven, clock_log, payback


class BreakEvenLawTest(unittest.TestCase):
    def test_law_is_the_cost_model_rearranged(self):
        # ratio = (k c + 1) / (1 + alpha k) < 1  exactly when  c < alpha
        rng = random.Random(0)
        for _ in range(2000):
            k, c, alpha = rng.randint(1, 6), rng.uniform(0.01, 0.9), rng.uniform(0.0, 1.0)
            if abs(c - alpha) < 1e-9:
                continue
            self.assertEqual((k * c + 1) / (1 + alpha * k) < 1, c < alpha)

    def test_t4_sweep_signs_all_agree(self):
        r = breakeven.config_level(breakeven.SWEEPS[0][1], "llama3.2-1b", None)
        self.assertEqual((r["agree"], r["n"]), (12, 12))
        self.assertLess(r["max_identity_gap"], 0.1)   # tokens per cycle = 1 + alpha k_eff

    def test_head_ablation_reported_honestly(self):
        h = breakeven.head_ablation(breakeven.DIAG_DV)
        self.assertGreater(h["mae"], 0.05)            # misses the pre-set 0.05 criterion
        self.assertGreater(h["spearman"], 0.8)        # but ranks the heads


class PaybackTest(unittest.TestCase):
    def test_t4_committed_decision_pays_back(self):
        a = payback.assess("T4", payback.ROOT / "t4")
        v = a["variants"]["committed (strict rule)"]
        self.assertEqual(v["decision"], "d4_k2")
        expected = a["calibration_energy_j"] / (v["saving_lcb"] * a["ordinary_j_per_request"])
        self.assertAlmostEqual(v["payback_requests"], expected)
        net = v["net_saving_share_at"]
        self.assertLess(net["10"], 0)                 # too few requests to repay the search
        self.assertGreater(net["10000"], 0)
        self.assertLess(net["10000"], v["saving_lcb"])  # tends to the bound from below


class ClockLogTest(unittest.TestCase):
    def test_window_join_and_gap_flag(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rows = ["t_unix,iso,perf_pct,nominal_mhz,effective_mhz,utility_pct"]
            for t in range(1, 21):                    # 2000 MHz for t <= 10, then 1500 MHz
                mhz = 2000 if t <= 10 else 1500
                rows.append(f"{1000 + t}.000,x,0,1000,{mhz},90")
            (d / "cpu_clock_base.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
            recs = [{"impl": "spec", "config": "d4_k2", "prompt_id": "a", "t_start_unix": 1001.0, "t_end_unix": 1005.0},
                    {"impl": "hf_loop", "config": "d0_k0", "prompt_id": "a", "t_start_unix": 1012.0, "t_end_unix": 1018.0},
                    {"impl": "spec", "config": "d4_k3", "prompt_id": "a", "t_start_unix": 1008.0, "t_end_unix": 1012.0}]
            (d / "diag_x.json").write_text(json.dumps({"rows": recs}), encoding="utf-8")
            r = clock_log.analyse(d)
            cfg = r["files"]["diag_x.json"]["configs"]
            self.assertAlmostEqual(cfg["spec:d4_k2"]["mean_mhz"], 2000)
            self.assertAlmostEqual(cfg["hf_loop:d0_k0"]["mean_mhz"], 1500)
            self.assertAlmostEqual(cfg["spec:d4_k3"]["mean_mhz"], 1750)   # half in each regime
            self.assertTrue(r["files"]["diag_x.json"]["flag"])
            self.assertIn("could bias", clock_log.to_markdown(r))

    def test_no_log(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(clock_log.analyse(Path(d))["samples"], 0)


if __name__ == "__main__":
    unittest.main()
