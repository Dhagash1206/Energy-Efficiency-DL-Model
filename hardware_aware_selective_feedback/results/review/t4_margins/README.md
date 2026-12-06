# Run C (Kaggle V11, commit 8fb729c): FP32 margin replay of the 1B held-out mismatches

Source: `margins_log.txt` of Kaggle notebook version 11 ("Run C FP32 margin replay retry"), read on
the Kaggle output page 6 Dec 2026 ~01:15 IST. The full JSON files (`margins_heldout_large.json`,
`margins_heldout_large_dv.json`), `margins_log.txt`, `margins_status.txt` and `nvidia_smi_q.txt` are
from that version's `results_margins.zip` (copied 6 Dec; the table below was checked against the JSONs). Every stage OK (pip, hf_login, datasets, m1_full_head, m2_8k_head).

Method: `exactness_margins.py` replays every (configuration, prompt) pair that differed from
ordinary decoding in `t4_improve/heldout_large*.json` (200 held-out prompts x 2 repeats, FP16,
T4), finds the first diverging token, and takes the top-2 logit margin there under an FP32 copy;
near-tie = FP32 margin < 0.5 logits (pre-registered). Both decoders are then rerun in FP32.

| Run | Pairs (requests) | Reproduced | Near-tie (FP32 margin < 0.5) | Exact in FP32 | FP32 argmax = ordinary / = speculative |
|---|---:|---:|---:|---:|---|
| Full head (d4_k2 11, d4_k3 3, d4_km6 8) | 22 (44) | 22 | 22 | 22 | 13 / 9 |
| 8k draft head (d4_k2 11, d4_k3 3) | 14 (28) | 14 | 14 | 14 | 9 / 5 |

FP32 top-2 margins at the divergence: 0.0002 to 0.0163 logits (FP16 margins 0 to 0.0156, i.e.
at or below one FP16 step), 30 times or more below the 0.5 threshold. The 8k head's pairs are the
same prompts and positions as the full head's: the reduced head adds no difference of its own.
In 9 of 22 pairs the FP32 model picks the speculative token, so neither decoder is the "correct"
one at these positions.
