# Ordinary-decoding baseline check (81deb0f88734409cca506bcefcfb5c6bd2667565, 16 layers)

| Implementation | Requests | ms/token | J/token | ms per layer pass | vs engine ordinary | Acceptance | Exact |
|---|---:|---:|---:|---:|---:|---:|---|
| engine:d0_k0 | 6 | 20.8 | 1.170 | 1.31 | 1.000 | n/a | False |
| hf_generate:d0_k0 | 6 | 20.9 | 1.171 | 1.32 | 1.002 | n/a | False |
| hf_loop:d0_k0 | 6 | 19.5 | 1.100 | 1.23 | 0.934 | n/a | True |
| spec:d4_k2 | 6 | 15.2 | 0.881 | 1.47 | 0.731 | 0.648 | False |
