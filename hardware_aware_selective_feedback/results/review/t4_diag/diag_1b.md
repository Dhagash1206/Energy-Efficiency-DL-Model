# Ordinary-decoding baseline check (81deb0f88734409cca506bcefcfb5c6bd2667565, 16 layers)

| Implementation | Requests | ms/token | J/token | ms per layer pass | vs engine ordinary | Exact |
|---|---:|---:|---:|---:|---:|---|
| engine:d0_k0 | 6 | 19.7 | 1.341 | 1.24 | 1.000 | True |
| hf_generate:d0_k0 | 6 | 19.8 | 1.360 | 1.25 | 1.007 | False |
| hf_loop:d0_k0 | 6 | 17.4 | 1.166 | 1.10 | 0.884 | True |
| spec:d4_k2 | 6 | 15.3 | 1.033 | 1.47 | 0.775 | True |
| spec:d4_k3 | 6 | 15.5 | 1.053 | 1.51 | 0.788 | False |
