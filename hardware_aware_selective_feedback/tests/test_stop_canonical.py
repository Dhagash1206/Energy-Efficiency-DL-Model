"""Per-token and block decoders must end at the same stop boundary.

Regression for the T4 sweep: greedy committed "\nQuest" before "ion:" arrived and
kept it, while block decoders cropped the whole stop string, so exact speculative
outputs were counted as mismatches.
"""

import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from hardware_aware_selective_feedback.del_policy import DELConfig, generate_del
from hardware_aware_selective_feedback.engine import generate, native_greedy
from hardware_aware_selective_feedback.stopping import (
    StopCriteria,
    apply_stop_decision_to_block,
    final_tokens,
)


class PieceTokenizer:
    """Each id decodes to a fixed multi-character piece."""

    pieces = {i: chr(ord("a") + i % 26) * (1 + i % 3) for i in range(64)}

    def decode(self, tokens, skip_special_tokens=False):
        return "".join(self.pieces[t] for t in tokens)


class CanonicalStopTests(unittest.TestCase):
    def test_stop_string_spanning_steps(self):
        tok = PieceTokenizer()
        criteria = StopCriteria(eos_token_ids=(), stop_strings=("cc" + "d",), max_tokens=50)
        stream = [0, 2, 3, 0]  # "a" + "cc" + "ddd"... -> stop "ccd" starts at char 1
        per_token, decision = [], None
        for t in stream:
            step, decision = apply_stop_decision_to_block(per_token, [t], criteria, tok)
            per_token.extend(step)
            if decision.stopped:
                break
        block, block_decision = apply_stop_decision_to_block([], stream, criteria, tok)
        self.assertEqual(per_token, [0, 2])  # the old behaviour kept the partial "cc"
        # Token 2 ("ccc") starts before the stop string and is kept (deviation D3).
        self.assertEqual(final_tokens(per_token, decision), [0, 2])
        self.assertEqual(final_tokens(block, block_decision), [0, 2])

    def test_straddling_token_is_kept_and_text_cut(self):
        # Token 2 decodes to "ccc"; the stop string "cd" starts inside it. The token's
        # first characters belong to the answer (as "]" + "\n" does in HumanEval), so it
        # must be kept, and the visible text cut at the stop string.
        from hardware_aware_selective_feedback.stopping import visible_text

        tok = PieceTokenizer()
        criteria = StopCriteria(eos_token_ids=(), stop_strings=("cd",), max_tokens=50)
        block, decision = apply_stop_decision_to_block([], [0, 2, 3], criteria, tok)
        self.assertEqual(final_tokens(block, decision), [0, 2])
        self.assertEqual(visible_text(final_tokens(block, decision), tok, ("cd",)), "acc")

    def test_visible_text_restores_sentencepiece_space(self):
        from hardware_aware_selective_feedback.explore_analysis import restore_sp_space
        from hardware_aware_selective_feedback.stopping import visible_text

        class SentencePieceLike:
            # Like Llama 2: decoding on its own drops the space of a leading "▁" piece.
            pieces = {0: "▁▁▁▁return", 1: "▁x", 2: "<0x0A>"}

            def convert_ids_to_tokens(self, i):
                return self.pieces[i]

            def decode(self, tokens, skip_special_tokens=False):
                text = "".join(self.pieces[t] for t in tokens).replace("<0x0A>", "\n")
                text = text.replace("▁", " ")
                return text[1:] if text.startswith(" ") else text

        sp = SentencePieceLike()
        self.assertEqual(visible_text([0, 1, 2], sp, ()), "    return x\n")
        self.assertEqual(visible_text([2, 0, 1], sp, ()), "\n    return x")
        self.assertEqual(visible_text([0, 1], PieceTokenizer(), ()), "abb")  # no ▁ pieces: unchanged
        self.assertEqual(restore_sp_space("   return x"), "    return x")
        self.assertEqual(restore_sp_space("\n    return x"), "\n    return x")

    def test_decoders_agree_with_stop_strings(self):
        torch.manual_seed(5)
        model = LlamaForCausalLM(
            LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                        attn_implementation="eager")
        ).eval()
        tok = PieceTokenizer()
        checked = 0
        for prompt in ([1, 5, 9], [7, 7, 2, 30], [3]):
            free = native_greedy(model, prompt, 40)
            text = tok.decode(free)
            # Stop strings that straddle token boundaries at several places.
            for start in range(1, len(text) - 3, 5):
                stops = (text[start:start + 3],)
                criteria = StopCriteria(eos_token_ids=(), stop_strings=stops, max_tokens=40)
                ref = native_greedy(model, prompt, 40, stop_criteria=criteria, tokenizer=tok)
                self.assertNotIn(stops[0], tok.decode(ref))
                for depth in (1, 2, 3):
                    for k in (1, 2, 4):
                        out = generate(model, prompt, 40, depth, k, stop_criteria=criteria,
                                       tokenizer=tok)["tokens"]
                        self.assertEqual(out, ref, (prompt, stops, depth, k))
                        checked += 1
                out = generate_del(model, prompt, 40, config=DELConfig(max_drafts=3),
                                   stop_criteria=criteria, tokenizer=tok)["tokens"]
                self.assertEqual(out, ref, (prompt, stops, "del"))
        self.assertGreater(checked, 20)


if __name__ == "__main__":
    unittest.main()
