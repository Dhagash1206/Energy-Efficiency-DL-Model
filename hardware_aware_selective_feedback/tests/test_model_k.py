import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from hardware_aware_selective_feedback.engine import (
    PROBE_EVERY, _model_k, draft_cost_from_parameters, generate, native_greedy)


class ModelKTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(8)
        cls.model = LlamaForCausalLM(LlamaConfig(
            vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
            attn_implementation="eager")).eval()

    def test_choice_follows_acceptance_and_cost(self):
        high = _model_k(6, 100, 0.2, [50] * 6, [50] * 6, 0)       # always accepted
        low = _model_k(6, 100, 0.2, [0] * 6, [50] * 6, 0)         # never accepted
        self.assertEqual(high, 6)
        self.assertEqual(low, 0)
        self.assertEqual(_model_k(6, 100, 0.2, [0] * 6, [50] * 6, PROBE_EVERY), 1)  # re-probe
        self.assertEqual(_model_k(6, 2, 0.2, [50] * 6, [50] * 6, 0), 2)              # budget
        # Expensive drafts need higher acceptance to be worth it.
        mid = [35] * 6, [50] * 6
        self.assertGreaterEqual(_model_k(6, 100, 0.1, *mid, 0), _model_k(6, 100, 0.6, *mid, 0))

    def test_draft_cost_from_parameters(self):
        c = [draft_cost_from_parameters(self.model, d) for d in (1, 2, 3)]
        self.assertTrue(0 < c[0] < c[1] < c[2] < 1)

    def test_outputs_are_exact(self):
        for depth, max_k in ((1, 4), (2, 6), (3, 3)):
            out = generate(self.model, [1, 3, 5], 24, depth, max_k, adaptive_drafts="model")
            self.assertEqual(out["tokens"], native_greedy(self.model, [1, 3, 5], 24))
            self.assertTrue(all(len(c["draft"]) <= max_k for c in out["cycles"]))


if __name__ == "__main__":
    unittest.main()
