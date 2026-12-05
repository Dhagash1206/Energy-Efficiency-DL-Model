# Ordinary-decoding baseline check (3b9e03eaf3cc90812a7bd2b69106b626d63bac1f, 32 layers)

| Implementation | Requests | ms/token | J/token | ms per layer pass | vs engine ordinary | Acceptance | Exact |
|---|---:|---:|---:|---:|---:|---:|---|
| engine:d0_k0 | 6 | 136.5 | 8.399 | 4.30 | 1.000 | n/a | True |
| hf_generate:d0_k0 | 6 | 139.1 | 8.229 | 4.39 | 1.019 | n/a | False |
| hf_loop:d0_k0 | 6 | 131.6 | 8.336 | 4.15 | 0.964 | n/a | True |
| spec:d16_k3 | 6 | 120.0 | 7.708 | 4.42 | 0.879 | 0.640 | False |
| spec:d4_k3 | 6 | 96.1 | 6.144 | 4.97 | 0.704 | 0.422 | False |
| spec:d8_k3 | 6 | 104.0 | 6.742 | 4.63 | 0.762 | 0.493 | False |
| spec_dv16384:d16_k3 | 6 | 124.0 | 6.916 | 4.33 | 0.908 | 0.589 | False |
| spec_dv16384:d4_k3 | 6 | 88.1 | 5.168 | 4.66 | 0.645 | 0.439 | False |
| spec_dv16384:d8_k3 | 6 | 102.8 | 5.705 | 4.48 | 0.753 | 0.475 | False |
| spec_dv32768:d16_k3 | 6 | 120.9 | 7.080 | 4.33 | 0.885 | 0.615 | False |
| spec_dv32768:d4_k3 | 6 | 92.0 | 5.182 | 4.76 | 0.674 | 0.422 | False |
| spec_dv32768:d8_k3 | 6 | 101.9 | 6.009 | 4.49 | 0.746 | 0.483 | False |
