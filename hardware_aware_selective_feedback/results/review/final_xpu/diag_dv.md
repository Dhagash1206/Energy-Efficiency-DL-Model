# Ordinary-decoding baseline check (81deb0f88734409cca506bcefcfb5c6bd2667565, 16 layers)

| Implementation | Requests | ms/token | J/token | ms per layer pass | vs engine ordinary | Acceptance | Exact |
|---|---:|---:|---:|---:|---:|---:|---|
| engine:d0_k0 | 12 | 167.8 | 3.005 | 10.57 | 1.000 | n/a | True |
| hf_generate:d0_k0 | 12 | 179.5 | 3.177 | 11.30 | 1.070 | n/a | False |
| hf_loop:d0_k0 | 12 | 166.4 | 2.951 | 10.48 | 0.992 | n/a | True |
| spec:d4_k2 | 12 | 124.6 | 2.196 | 12.64 | 0.743 | 0.712 | False |
| spec_dv16384:d4_k2 | 12 | 109.6 | 1.939 | 11.12 | 0.653 | 0.712 | False |
| spec_dv32768:d4_k2 | 12 | 114.1 | 2.009 | 11.59 | 0.680 | 0.713 | False |
| spec_dv8192:d4_k2 | 12 | 108.2 | 1.903 | 10.94 | 0.645 | 0.708 | False |
