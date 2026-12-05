# Ordinary-decoding baseline check (81deb0f88734409cca506bcefcfb5c6bd2667565, 16 layers)

| Implementation | Requests | ms/token | J/token | ms per layer pass | vs engine ordinary | Acceptance | Exact |
|---|---:|---:|---:|---:|---:|---:|---|
| engine:d0_k0 | 12 | 19.8 | 1.319 | 1.25 | 1.000 | n/a | True |
| hf_generate:d0_k0 | 12 | 20.1 | 1.321 | 1.26 | 1.013 | n/a | False |
| hf_loop:d0_k0 | 12 | 17.5 | 1.162 | 1.11 | 0.885 | n/a | True |
| spec:d4_k2 | 12 | 17.1 | 1.081 | 1.70 | 0.866 | 0.685 | True |
| spec:d4_k3 | 12 | 15.0 | 1.000 | 1.53 | 0.760 | 0.609 | False |
| spec:d8_k3 | 12 | 17.2 | 1.149 | 1.37 | 0.869 | 0.718 | False |
| spec_dv16384:d4_k2 | 12 | 13.5 | 0.905 | 1.34 | 0.679 | 0.686 | True |
| spec_dv16384:d4_k3 | 12 | 13.2 | 0.886 | 1.34 | 0.664 | 0.610 | False |
| spec_dv16384:d8_k3 | 12 | 15.6 | 1.034 | 1.24 | 0.785 | 0.718 | False |
| spec_dv32768:d4_k2 | 12 | 13.7 | 0.916 | 1.36 | 0.690 | 0.686 | True |
| spec_dv32768:d4_k3 | 12 | 13.4 | 0.905 | 1.36 | 0.676 | 0.610 | False |
| spec_dv32768:d8_k3 | 12 | 15.8 | 1.037 | 1.25 | 0.797 | 0.718 | False |
| spec_dv8192:d4_k2 | 12 | 13.3 | 0.882 | 1.32 | 0.670 | 0.686 | True |
| spec_dv8192:d4_k3 | 12 | 13.0 | 0.873 | 1.32 | 0.654 | 0.610 | False |
| spec_dv8192:d8_k3 | 12 | 15.7 | 1.057 | 1.25 | 0.793 | 0.718 | False |
