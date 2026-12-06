# Ordinary-decoding baseline check (81deb0f88734409cca506bcefcfb5c6bd2667565, 16 layers)

| Implementation | Requests | ms/token | J/token | ms per layer pass | vs engine ordinary | Acceptance | Exact |
|---|---:|---:|---:|---:|---:|---:|---|
| engine:d0_k0 | 12 | 21.0 | 1.123 | 1.33 | 1.000 | n/a | False |
| hf_generate:d0_k0 | 12 | 20.9 | 1.122 | 1.32 | 0.993 | n/a | False |
| hf_loop:d0_k0 | 12 | 19.8 | 1.074 | 1.25 | 0.940 | n/a | True |
| spec:d4_k2 | 12 | 14.8 | 0.829 | 1.47 | 0.706 | 0.685 | False |
| spec_dv16384:d4_k2 | 12 | 13.3 | 0.735 | 1.32 | 0.631 | 0.686 | False |
| spec_dv32768:d4_k2 | 12 | 13.6 | 0.743 | 1.35 | 0.646 | 0.686 | False |
| spec_dv8192:d4_k2 | 12 | 13.2 | 0.722 | 1.31 | 0.626 | 0.686 | False |
