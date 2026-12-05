import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from hardware_aware_selective_feedback import exactness_margins, protocol, run
from hardware_aware_selective_feedback.engine import generate as real_generate


class FakeTokenizer:
    eos_token_id = None

    def encode(self, text, add_special_tokens=True):
        return [ord(c) % 32 for c in text]


def corrupt_d4_k2(model, prompt, limit, depth, drafts, *args, **kwargs):
    out = real_generate(model, prompt, limit, depth, drafts, *args, **kwargs)
    if (depth, drafts) == (4, 2):
        out["tokens"][3] = (out["tokens"][3] + 1) % 32
    return out


class ExactnessMarginsTests(unittest.TestCase):
    def test_replays_mismatch_and_reports_margins(self):
        torch.manual_seed(0)
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=13,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
            attn_implementation="eager")).eval()
        sweep = {
            "arguments": {"precision": "fp32", "tokens": 8, "task_stops": False, "split_config": "x.json"},
            "sweep_records": [{"depth": 4, "draft_length": 2, "requests": [
                {"prompt_id": "p0", "energy_j": 1.0, "generated_tokens": 8, "greedy_match": False},
                {"prompt_id": "p1", "energy_j": 1.0, "generated_tokens": 8, "greedy_match": True}]}],
        }
        tasks = {"calibration_prompts": [{"id": "p0", "dataset": "gsm8k", "text": "hello world"}]}
        with tempfile.TemporaryDirectory() as d:
            sweep_path, out = Path(d) / "s.json", Path(d) / "m.json"
            split = Path(d) / "x.json"
            split.write_text(json.dumps({"seed": 1}))
            sweep_path.write_text(json.dumps(sweep))
            argv = ["x", "--sweep", str(sweep_path), "--device", "cpu", "--split-config", str(split),
                    "--output", str(out)]
            with patch.object(sys, "argv", argv), \
                 patch.object(run, "load_model", return_value=(model, FakeTokenizer(), "rev")), \
                 patch.object(protocol, "load_dataset_splits", return_value=tasks), \
                 patch("hardware_aware_selective_feedback.engine.generate", side_effect=corrupt_d4_k2), \
                 patch("builtins.print"):
                exactness_margins.main()
            result = json.loads(out.read_text())
        pair = result["pairs"][0]
        self.assertEqual((pair["config"], pair["prompt_id"]), ("d4_k2", "p0"))
        self.assertTrue(pair["reproduced"])
        self.assertEqual(pair["divergence_index"], 3)
        self.assertGreaterEqual(pair["fp32_top2_margin"], 0)
        self.assertEqual(pair["fp32_agrees_with"], "reference")
        self.assertFalse(pair["exact_in_fp32"])  # the corruption is applied in FP32 too
        self.assertEqual(result["summary"]["pairs"], 1)




class MismatchPairsTest(unittest.TestCase):
    def test_cost_model_config_is_parsed(self):
        report = {"sweep_records": [
            {"depth": 4, "draft_length": "m6", "requests": [{"prompt_id": "a", "greedy_match": False}]},
            {"depth": 4, "draft_length": 2, "requests": [{"prompt_id": "b", "greedy_match": True}]}]}
        pairs = exactness_margins.mismatch_pairs(report)
        self.assertEqual(len(pairs), 1)
        self.assertEqual((pairs[0]["config"], pairs[0]["draft_length"], pairs[0]["model_k"]), ("d4_km6", 6, True))


if __name__ == "__main__":
    unittest.main()
