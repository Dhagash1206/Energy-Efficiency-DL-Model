# H4a: the most an online controller can gain, and what learning it costs

T4 1B headroom run: 13 configurations; best fixed in hindsight `d4_k2`, frozen `d4_k3`.

| Ceiling | vs frozen | vs best fixed |
|---|---:|---:|
| global_fixed | 4.9% | 0.0% |
| per_dataset | 7.4% | 2.6% |
| per_prompt_crossfit | 11.0% | 6.4% |

Noise an online learner sees: J/token varies by 27% between requests of the same configuration (different prompts); repeats of the same prompt differ by 0.8%.

| Difference to detect | Requests per arm | Exploration requests | Exploration cost (requests at best cost) | Best gain per request | Break-even requests |
|---:|---:|---:|---:|---:|---:|
| 2% | 2777 | 36101 | 4310 | 2.6% | 167463 |
| 5% | 445 | 5785 | 691 | 2.6% | 26835 |
