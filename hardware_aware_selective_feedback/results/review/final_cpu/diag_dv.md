# Ordinary-decoding baseline check (81deb0f88734409cca506bcefcfb5c6bd2667565, 16 layers)

| Implementation | Requests | ms/token | J/token | ms per layer pass | vs engine ordinary | Acceptance | Exact |
|---|---:|---:|---:|---:|---:|---:|---|
| engine:d0_k0 | 6 | 150.8 | 2.498 | 9.57 | 1.000 | n/a | True |
| hf_generate:d0_k0 | 6 | 146.6 | 2.420 | 9.31 | 0.972 | n/a | True |
| hf_loop:d0_k0 | 6 | 143.9 | 2.392 | 9.14 | 0.954 | n/a | True |
| spec:d4_k3 | 6 | 153.4 | 2.543 | 13.53 | 1.017 | 0.480 | True |
| spec_dv16384:d4_k3 | 6 | 130.9 | 2.159 | 11.55 | 0.868 | 0.480 | True |
| spec_dv32768:d4_k3 | 6 | 135.4 | 2.233 | 11.95 | 0.898 | 0.480 | True |
| spec_dv8192:d4_k3 | 6 | 139.3 | 2.291 | 12.29 | 0.924 | 0.480 | True |
