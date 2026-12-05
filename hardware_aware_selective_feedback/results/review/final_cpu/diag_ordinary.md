# Ordinary-decoding baseline check (81deb0f88734409cca506bcefcfb5c6bd2667565, 16 layers)

| Implementation | Requests | ms/token | J/token | ms per layer pass | vs engine ordinary | Acceptance | Exact |
|---|---:|---:|---:|---:|---:|---:|---|
| engine:d0_k0 | 6 | 149.9 | 2.487 | 9.45 | 1.000 | n/a | True |
| hf_generate:d0_k0 | 6 | 148.4 | 2.459 | 9.35 | 0.990 | n/a | False |
| hf_loop:d0_k0 | 6 | 148.1 | 2.436 | 9.33 | 0.988 | n/a | True |
| spec:d4_k3 | 6 | 145.5 | 2.402 | 14.13 | 0.971 | 0.568 | True |
