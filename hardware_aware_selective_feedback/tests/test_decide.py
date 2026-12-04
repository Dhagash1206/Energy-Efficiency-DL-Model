import random
import unittest

from hardware_aware_selective_feedback import decide, energy_model, micro_calibrate


def micro_report(c_verify, alpha, mismatch=None, seed=1):
    """Synthetic micro calibration following the five-parameter cost model."""
    rng = random.Random(seed)
    c_draft, c_pos, c_prefill, c0 = 0.6, 0.05, 0.001, 2.0
    records = []
    for d, k in micro_calibrate.DESIGN:
        requests = []
        for p in range(6):
            tokens, prompt_tokens = 120 + 10 * p, 80 + 20 * p
            if d:
                cycles = tokens / energy_model.tau(alpha[d], k)
                drafted = cycles * k
                accepted = cycles * sum(alpha[d] ** i for i in range(1, k + 1))
                energy = c_draft * drafted * d / 16 + c_verify * cycles + c_pos * drafted
            else:
                cycles, drafted, accepted = tokens, 0, 0
                energy = c_verify * tokens
            energy = (energy + c_prefill * prompt_tokens + c0) * (1 + rng.gauss(0, 0.01))
            requests.append({
                "prompt_id": f"p{p}", "energy_j": energy, "latency_s": 1.0,
                "generated_tokens": tokens, "prompt_tokens": prompt_tokens, "cycles": cycles,
                "drafted_tokens": drafted, "accepted_drafts": accepted,
                "greedy_match": not (mismatch == (d, k) and p == 2),
            })
        records.append({"depth": d, "draft_length": k, "requests": requests})
    return {"sweep_records": records}


ALPHA = {4: 0.75, 8: 0.85, 12: 0.92}


class DecideTests(unittest.TestCase):
    def test_speculates_when_verify_is_expensive(self):
        r = decide.decide(micro_report(c_verify=1.0, alpha=ALPHA), bootstraps=100)
        self.assertNotEqual(r["decision"], "d0_k0")
        self.assertGreater(r["saving_ci95"][0], 0)

    def test_abstains_when_drafting_does_not_pay(self):
        r = decide.decide(micro_report(c_verify=0.05, alpha={4: 0.1, 8: 0.15, 12: 0.2}), bootstraps=100)
        self.assertEqual(r["decision"], "d0_k0")

    def test_mismatching_design_config_is_not_chosen(self):
        clean = decide.decide(micro_report(c_verify=1.0, alpha=ALPHA), bootstraps=50)
        depth = clean["decision"].split("_k")[0]
        bad = next((d, k) for d, k in micro_calibrate.DESIGN if f"d{d}" == depth)
        r = decide.decide(micro_report(c_verify=1.0, alpha=ALPHA, mismatch=bad), bootstraps=50)
        bad_name = f"d{bad[0]}_k{bad[1]}"
        measured = {f"d{d}_k{k}" for d, k in micro_calibrate.DESIGN}
        self.assertNotEqual(r["decision"], bad_name)
        self.assertIn(bad_name, r["excluded_inadmissible"])
        # Unmeasured grid configs at the same depth inherit the exclusion.
        unmeasured = [f"{depth}_k{k}" for k in (1, 2, 3, 4) if f"{depth}_k{k}" not in measured]
        self.assertTrue(unmeasured)
        self.assertTrue(all(c in r["excluded_inadmissible"] for c in unmeasured))


if __name__ == "__main__":
    unittest.main()
