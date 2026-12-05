# Ordinary-decoding baseline check (81deb0f88734409cca506bcefcfb5c6bd2667565, 16 layers)

| Implementation | Requests | ms/token | J/token | ms per layer pass | vs engine ordinary | Acceptance | Exact |
|---|---:|---:|---:|---:|---:|---:|---|
| engine:d0_k0 | 6 | 182.1 | 3.005 | 11.47 | 1.000 | n/a | True |
| hf_generate:d0_k0 | 6 | 200.6 | 3.316 | 12.64 | 1.102 | n/a | False |
| hf_loop:d0_k0 | 6 | 171.7 | 2.829 | 10.81 | 0.943 | n/a | True |
| spec:d4_k2 | 6 | 140.4 | 2.319 | 13.97 | 0.771 | 0.689 | False |
