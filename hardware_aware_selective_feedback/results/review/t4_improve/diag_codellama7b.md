# Ordinary-decoding baseline check (56198818dd8c3a2eb494abff7626365838ca31f0, 32 layers)

| Implementation | Requests | ms/token | J/token | ms per layer pass | vs engine ordinary | Acceptance | Exact |
|---|---:|---:|---:|---:|---:|---:|---|
| engine:d0_k0 | 6 | 61.9 | 4.163 | 1.95 | 1.000 | n/a | True |
| hf_generate:d0_k0 | 6 | 62.9 | 4.242 | 1.98 | 1.016 | n/a | True |
| hf_loop:d0_k0 | 6 | 62.1 | 4.211 | 1.96 | 1.004 | n/a | True |
| spec:d4_k3 | 6 | 45.7 | 3.072 | 2.17 | 0.738 | 0.362 | True |
| spec:d8_k3 | 6 | 44.7 | 3.005 | 2.10 | 0.723 | 0.541 | True |
