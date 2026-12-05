# Ordinary-decoding baseline check (7e0b20094ef76fb18fd8a9bdf7ee019c3d7b8880, 32 layers)

| Implementation | Requests | ms/token | J/token | ms per layer pass | vs engine ordinary | Exact |
|---|---:|---:|---:|---:|---:|---|
| engine:d0_k0 | 6 | 65.7 | 4.454 | 2.07 | 1.000 | True |
| hf_generate:d0_k0 | 6 | 71.1 | 4.803 | 2.24 | 1.082 | False |
| hf_loop:d0_k0 | 6 | 70.3 | 4.744 | 2.22 | 1.070 | True |
| spec:d4_k3 | 6 | 40.3 | 2.684 | 2.21 | 0.613 | False |
| spec:d8_k3 | 6 | 42.6 | 2.857 | 2.14 | 0.648 | True |
