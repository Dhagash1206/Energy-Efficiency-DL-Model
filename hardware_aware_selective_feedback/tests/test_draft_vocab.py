import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from hardware_aware_selective_feedback import draft_vocab
from hardware_aware_selective_feedback.engine import generate, native_greedy


class DraftVocabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(8)
        cls.model = LlamaForCausalLM(LlamaConfig(
            vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
            attn_implementation="eager")).eval()

    def test_full_subset_reproduces_full_head_drafts(self):
        head = draft_vocab.build(self.model, range(32), 32)
        for depth, k in ((1, 1), (2, 3), (3, 4)):
            plain = generate(self.model, [1, 3, 5], 20, depth, k)
            reduced = generate(self.model, [1, 3, 5], 20, depth, k, draft_vocab=head)
            self.assertEqual(reduced["tokens"], plain["tokens"])
            self.assertEqual([c["accepted"] for c in reduced["cycles"]],
                             [c["accepted"] for c in plain["cycles"]])

    def test_small_subset_is_lossless(self):
        for size in (1, 4, 9):
            head = draft_vocab.build(self.model, [], size)
            self.assertEqual(head.size, size)
            for depth, k in ((1, 2), (2, 3), (3, 3)):
                with self.subTest(size=size, depth=depth):
                    out = generate(self.model, [1, 3, 5], 20, depth, k, draft_vocab=head)
                    self.assertEqual(out["tokens"], native_greedy(self.model, [1, 3, 5], 20))
                    allowed = set(head.ids.tolist())
                    for cycle in out["cycles"]:
                        self.assertTrue(set(cycle["draft"]) <= allowed)

    def test_select_ids_keeps_seen_and_fills_low_ids(self):
        ids = draft_vocab.select_ids([30, 7, 7, 99], 5, 32, always=[31])
        self.assertEqual(ids, [0, 1, 7, 30, 31])


if __name__ == "__main__":
    unittest.main()
