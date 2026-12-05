"""Reduced-vocabulary draft head (FR-Spec-style) for early-exit self-speculation.

Why: on Llama-3.2-1B the LM head (128,256 x 2,048) is about 21% of a full
forward pass, so a depth-4 draft step costs about 0.41 of a pass of which half
is the head. Drafting over a frequent subset of the vocabulary cuts that part;
verification still uses the full head, so greedy output is unchanged (the
draft can only propose tokens from the subset, which at worst lowers
acceptance).

Subset: every token id seen in the calibration prompts and in their ordinary
greedy outputs, plus the lowest-id tokens up to `size`. Byte-level BPE ids are
assigned in merge order, so low ids are roughly the most frequent pieces; the
choice uses calibration data only, never held-out prompts.
"""

from typing import Iterable, Sequence

import torch


class DraftVocab(torch.nn.Module):
    """Callable draft head: normalized hidden -> logits over `ids` only."""

    def __init__(self, lm_head: torch.nn.Linear, ids: Sequence[int]):
        super().__init__()
        ids_t = torch.tensor(sorted(set(int(i) for i in ids)), dtype=torch.long,
                             device=lm_head.weight.device)
        if ids_t.numel() == 0 or int(ids_t[-1]) >= lm_head.weight.shape[0]:
            raise ValueError("draft vocabulary ids must be nonempty and inside the model vocabulary")
        self.ids = ids_t
        # A contiguous copy, so the draft matmul reads only these rows.
        self.weight = lm_head.weight.detach().index_select(0, ids_t).contiguous()
        self.bias = None if lm_head.bias is None else lm_head.bias.detach().index_select(0, ids_t)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(hidden.to(self.weight.dtype), self.weight, self.bias)

    def to_token(self, index: torch.Tensor) -> torch.Tensor:
        """Map argmax positions in the subset back to vocabulary ids."""
        return self.ids[index]

    @property
    def size(self) -> int:
        return int(self.ids.numel())


def select_ids(seen: Iterable[int], size: int, vocab_size: int,
               always: Iterable[int] = ()) -> list:
    """Seen calibration tokens and `always` ids, filled up to `size` with the lowest ids."""
    chosen = {int(t) for t in seen if 0 <= int(t) < vocab_size} | {int(t) for t in always}
    next_id = 0
    while len(chosen) < min(size, vocab_size):
        chosen.add(next_id)
        next_id += 1
    return sorted(chosen)


def build(model, seen: Iterable[int], size: int, always: Iterable[int] = ()) -> DraftVocab:
    vocab = model.lm_head.weight.shape[0]
    return DraftVocab(model.lm_head, select_ids(seen, size, vocab, always))
