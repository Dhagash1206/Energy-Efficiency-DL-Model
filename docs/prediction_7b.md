# Pre-registered 7B prediction (H9)

**Written and committed on Thursday 4 Dec 2026, before any 7B measurement.** `analysis_plan.md` §5.6 requires the 7B decision to be predicted from the 1B T4 results and committed before the 7B sweep. The commit that adds this file is that record; the Kaggle run (`scripts/kaggle_explore.sh`) starts after it.

**Model:** `facebook/layerskip-llama2-7B`, revision `7e0b20094ef76fb18fd8a9bdf7ee019c3d7b8880` (32 layers), Tesla T4, FP16, NVML GPU energy, same prompts, stop strings and 256-token cap as the 1B T4 runs.

## Inputs from the 1B T4 run (Kaggle V4)

- The energy-optimal exits were at layer 4 of 16 (a quarter of the depth): d4_k3 under the margin rule, d4_k2 under the strict rule and from calibrate-then-decide. Deeper exits saved less (depth 8: 14–17 %, depth 12: 7–10 % on the development sweep).
- The energy model (`energy_model.py`) puts the draft cost at roughly d / L of a full pass, so the optimum depends on the exit *fraction* and the acceptance rate, not on the absolute layer index.
- On the T4 a 7B FP16 model is more memory-bound per token than the 1B model, which favours verifying several tokens per full pass.

## Prediction

1. **Decision:** speculate with **d8_k3** (exit at layer 8 of 32, the same quarter-depth fraction, 3 draft tokens).
2. **Direction:** on the development sweep, d8_k3 uses less energy per token than ordinary decoding (ratio < 1), and the best configuration is at depth 8 (not 16 or 24).
3. **Held-out:** d8_k3 is cheaper than ordinary decoding on the held-out prompts (ratio < 1).

The prediction is judged correct if (1) d8_k3 is within 2 % of the cheapest configuration in the 7B development sweep (the H3 regret bound), and (3) holds. Exactness: the FP32 margin replay does not fit in T4 memory for 7B, so admission uses the strict rule, and any mismatch is reported.

**Status:** exploratory extension (one model size, one device); reported as H9 with this file's commit hash.
