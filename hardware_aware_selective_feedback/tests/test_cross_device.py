import json
import random
import tempfile
import unittest
from pathlib import Path

from hardware_aware_selective_feedback import cross_device, energy_model, micro_calibrate

ALPHA = {4: 0.6, 8: 0.8, 12: 0.92}


def sweep(c_verify, c_draft, seed=0):
    rng = random.Random(seed)
    records = []
    for d, k in [(0, 0)] + list(micro_calibrate.GRID):
        requests = []
        for p in range(8):
            tokens, prompt_tokens = 120 + 10 * p, 80 + 20 * p
            if d:
                cycles = tokens / energy_model.tau(ALPHA[d], k)
                drafted = cycles * k
                accepted = cycles * sum(ALPHA[d] ** i for i in range(1, k + 1))
                energy = c_draft * drafted * d / 16 + c_verify * cycles + 0.02 * drafted
            else:
                cycles, drafted, accepted, energy = tokens, 0, 0, c_verify * tokens
            energy = (energy + 0.001 * prompt_tokens + 1.0) * (1 + rng.gauss(0, 0.01))
            requests.append({"prompt_id": f"p{p}", "energy_j": energy, "latency_s": energy / 30,
                             "generated_tokens": tokens, "prompt_tokens": prompt_tokens,
                             "cycles": cycles, "drafted_tokens": drafted, "accepted_drafts": accepted,
                             "greedy_match": True})
        records.append({"depth": d, "draft_length": k, "requests": requests,
                        "latency_s_per_token": sum(r["latency_s"] for r in requests)
                        / sum(r["generated_tokens"] for r in requests)})
    return {"sweep_records": records}


class CrossDeviceTests(unittest.TestCase):
    def test_two_devices_end_to_end(self):
        with tempfile.TemporaryDirectory() as root:
            specs = {"memory-bound": sweep(1.0, 0.8), "compute-bound": sweep(0.2, 1.6, seed=1)}
            devices = []
            for label, report in specs.items():
                folder = Path(root) / label
                folder.mkdir()
                (folder / "p4_sweep.json").write_text(json.dumps(report))
                devices.append(cross_device.device_summary(label, folder, "strict", 100))
            opt = {d["device"]: d["optimum"] for d in devices}
            self.assertNotEqual(opt["memory-bound"], "d0_k0")
            self.assertEqual(opt["compute-bound"], "d0_k0")
            regret = cross_device.cross_regret(devices)
            self.assertGreater(regret["memory-bound"]["compute-bound"], 0)
            self.assertAlmostEqual(regret["memory-bound"]["memory-bound"], 0)
            result = {"rule": "strict", "devices": devices, "cross_regret": regret,
                      "transfer": cross_device.transfer(devices), "carbon": cross_device.carbon(devices),
                      "hypotheses": cross_device.hypotheses(devices, {})}
            self.assertTrue(result["hypotheses"]["H1_optimum_differs"]["confirmed"])
            self.assertIn("Cross-regret", cross_device.markdown(result))


if __name__ == "__main__":
    unittest.main()
