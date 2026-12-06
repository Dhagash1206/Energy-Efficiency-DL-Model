# H4a: the most an online controller can gain, and what learning it costs

Headroom run `rtx4060`: 13 configurations; best fixed in hindsight `d4_k2`, frozen `d4_k2`.

| Ceiling | vs frozen | vs best fixed |
|---|---:|---:|
| global_fixed | 0.0% | 0.0% |
| per_dataset | 1.9% | 1.9% |
| per_prompt_crossfit | 4.3% | 4.3% |

Noise an online learner sees: J/token varies by 24% between requests of the same configuration (different prompts); repeats of the same prompt differ by 4.5%.

| Difference to detect | Requests per arm | Exploration requests | Exploration cost (requests at best cost) | Best gain per request | Break-even requests |
|---:|---:|---:|---:|---:|---:|
| 2% | 2183 | 28379 | 4183 | 1.9% | 218570 |
| 5% | 350 | 4550 | 671 | 1.9% | 35044 |
