import random
import unittest

from hardware_aware_selective_feedback import energy_model, headroom

TRUE = {"draft": 0.9, "verify": 1.5, "pos": 0.02, "prefill": 0.003, "c0": 2.0}
ALPHA = {4: 0.55, 8: 0.7, 12: 0.85}
L = 16


def simulate(seed=0, prompts=12, repeats=2, noise=0.01):
    rng = random.Random(seed)
    records = []
    configs = [(0, 0)] + [(d, k) for d in (4, 8, 12) for k in (1, 2, 3, 4)]
    for d, k in configs:
        reqs = []
        for p in range(prompts):
            prompt_tokens = 50 + 10 * p
            tokens = 100
            for r in range(repeats):
                if d == 0:
                    cycles, drafted, accepted = tokens, 0, 0
                else:
                    committed, cycles, accepted = 0, 0, 0
                    while committed < tokens:
                        a = 0
                        while a < k and rng.random() < ALPHA[d]:
                            a += 1
                        committed += a + 1
                        accepted += a
                        cycles += 1
                    drafted = cycles * k
                energy = (TRUE["draft"] * drafted * d / L + TRUE["verify"] * cycles
                          + TRUE["pos"] * drafted + TRUE["prefill"] * prompt_tokens + TRUE["c0"])
                energy *= 1 + rng.gauss(0, noise)
                reqs.append({"prompt_id": f"p{p}", "dataset": "gsm8k" if p % 2 else "humaneval",
                             "repeat": r, "energy_j": energy, "latency_s": 1.0,
                             "generated_tokens": tokens, "prompt_tokens": prompt_tokens,
                             "cycles": cycles, "drafted_tokens": drafted, "accepted_drafts": accepted,
                             "greedy_match": True})
        records.append({"depth": d, "draft_length": k, "requests": reqs})
    return {"sweep_records": records}


class EnergyModelTests(unittest.TestCase):
    def test_recovers_coefficients_and_ranking(self):
        report = simulate()
        rows = energy_model.load_requests(report)
        result = energy_model.analyze(rows, layers=L)
        coef = result["coefficients"]
        self.assertAlmostEqual(coef["verify_passes"], TRUE["verify"], delta=0.1)
        self.assertAlmostEqual(coef["draft_layer_passes"], TRUE["draft"], delta=0.2)
        self.assertGreater(result["r2_leave_one_prompt_out"], 0.95)
        self.assertGreater(result["spearman_rank"], 0.9)
        for d, a in ALPHA.items():
            self.assertAlmostEqual(result["alpha_by_depth"][d], a, delta=0.05)
        self.assertEqual(result["best_measured"], result["best_predicted"])

    def test_break_even_alpha_ordering(self):
        coef = [TRUE["draft"], TRUE["verify"], TRUE["pos"], 0, 0]
        shallow = energy_model.break_even_alpha(coef, 4, 1, L)
        deep = energy_model.break_even_alpha(coef, 12, 1, L)
        self.assertLess(shallow, deep)


class HeadroomTests(unittest.TestCase):
    def test_oracle_bounds(self):
        report = simulate(noise=0.03)
        result = headroom.analyze(headroom.records_from_report(report), frozen=(4, 1), samples=300)
        s = result["strategies"]
        self.assertLessEqual(s["per_prompt"]["j_per_token"], s["global_fixed"]["j_per_token"] + 1e-9)
        self.assertLessEqual(s["global_fixed"]["j_per_token"], s["ordinary"]["j_per_token"])
        # the cross-fitted oracle cannot beat the naive in-sample oracle
        self.assertGreaterEqual(s["per_prompt_crossfit"]["j_per_token"], s["per_prompt"]["j_per_token"] - 1e-9)
        self.assertIn("frozen_fixed", s)


if __name__ == "__main__":
    unittest.main()


class HeadroomTheoryTests(unittest.TestCase):
    def test_zero_spread_means_zero_headroom_and_curve_is_monotone(self):
        from hardware_aware_selective_feedback import headroom_theory

        result = headroom_theory.analyze(energy_model.load_requests(simulate()), samples=50)
        curve = {c["scale"]: c["headroom"] for c in result["variance_curve"]}
        self.assertAlmostEqual(curve[0.0], 0.0, places=9)
        self.assertLess(result["predicted"]["headroom"], 0.05)  # identical alpha: only noise
        self.assertLessEqual(curve[0.5], curve[2.0] + 1e-9)
