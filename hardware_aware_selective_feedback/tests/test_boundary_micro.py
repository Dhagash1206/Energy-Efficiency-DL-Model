import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from hardware_aware_selective_feedback import boundary_study, micro_calibrate, run
from hardware_aware_selective_feedback.tests.test_run import FakeTokenizer


class FakeBattery:
    capacity = 40000

    def status(self):
        FakeBattery.capacity -= 1
        return {"capacity_mwh": FakeBattery.capacity, "rate_mw": -20000, "voltage_mv": 16000,
                "power_online": False, "discharging": True}

    def close(self):
        pass


def tiny_model():
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=13,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
        attn_implementation="eager")).eval()


def prompts():
    return [{"id": f"t{i}", "dataset": "gsm8k" if i % 2 else "humaneval", "text": f"question {i}",
             "answer": "#### 1"} for i in range(4)]


class BoundaryStudyTests(unittest.TestCase):
    def test_runs_all_policies_and_boundaries(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "b.json"
            cfg = Path(d) / "cfg.json"
            cfg.write_text(json.dumps({"seed": 1}))
            argv = ["b", "--split-config", str(cfg), "--block-prompts", "2", "--rounds", "1",
                    "--device", "cpu", "--precision", "fp32", "--tokens", "5",
                    "--cpu-energy-source", "none", "--idle-seconds", "0", "--settle-seconds", "0",
                    "--output", str(out)]
            with patch.object(sys, "argv", argv), \
                 patch.object(boundary_study, "Battery", FakeBattery), \
                 patch("hardware_aware_selective_feedback.battery_meter.Battery", FakeBattery), \
                 patch.object(boundary_study.protocol, "load_dataset_splits",
                              return_value={"test_prompts": prompts()}), \
                 patch.object(run, "load_model", return_value=(tiny_model(), FakeTokenizer(), "rev")), \
                 patch("builtins.print"):
                boundary_study.main()
            report = json.loads(out.read_text())
        policies = {b["policy"] for b in report["blocks"]}
        self.assertEqual(policies, set(boundary_study.POLICIES) | {"idle"})
        tokens = {b["policy"]: b["tokens"] for b in report["blocks"] if b["policy"] != "idle"}
        # identical greedy work for every policy
        self.assertEqual(len(set(tokens.values())), 1)
        self.assertIn("laptop_j_per_token", report["summary"]["policies"]["fixed"])


class MicroCalibrateGpuPathTests(unittest.TestCase):
    def test_run_gpu_produces_design_records(self):
        args = type("A", (), dict(split_config=None, prompts=2, device="cpu", precision="fp32",
                                  quantize=None, tokens=5, task_stops=True, min_measure_seconds=0.0,
                                  energy_source="none", cpu_energy_source="none"))()
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "cfg.json"
            cfg.write_text(json.dumps({"seed": 1}))
            args.split_config = cfg
            with patch("hardware_aware_selective_feedback.protocol.load_dataset_splits",
                       return_value={"calibration_prompts": prompts()}), \
                 patch.object(run, "load_model", return_value=(tiny_model(), FakeTokenizer(), "rev")):
                report = micro_calibrate.run_gpu(args)
        configs = {(r["depth"], r["draft_length"]) for r in report["sweep_records"]}
        self.assertEqual(configs, set(micro_calibrate.DESIGN))
        self.assertTrue(all(len(r["requests"]) == 2 for r in report["sweep_records"]))
        self.assertEqual({p[:1] for p in report["prompts"]}, {"t"})


if __name__ == "__main__":
    unittest.main()
