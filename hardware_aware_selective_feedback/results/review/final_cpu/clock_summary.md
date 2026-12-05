# CPU clock during the measurements: hardware_aware_selective_feedback\results\review\final_cpu

2492 one-second samples. Effective clock median 938 MHz (5th-95th percentile 741-1074); while busy, 15.4% of samples below 90 % of the median.

## diag_dv.json: largest gap between configurations 9.9% (above 5 %: the clock could bias this comparison)

| Configuration | Records | Mean effective MHz | CV across records |
|---|---:|---:|---:|
| engine:d0_k0 | 6 | 914 | 6.5% |
| hf_generate:d0_k0 | 6 | 954 | 1.4% |
| hf_loop:d0_k0 | 6 | 919 | 6.4% |
| spec:d4_k3 | 6 | 940 | 4.4% |
| spec_dv16384:d4_k3 | 6 | 980 | 3.4% |
| spec_dv32768:d4_k3 | 6 | 951 | 6.7% |
| spec_dv8192:d4_k3 | 6 | 892 | 8.9% |

## diag_ordinary.json: largest gap between configurations 4.2%

| Configuration | Records | Mean effective MHz | CV across records |
|---|---:|---:|---:|
| engine:d0_k0 | 6 | 920 | 6.4% |
| hf_generate:d0_k0 | 6 | 958 | 3.0% |
| hf_loop:d0_k0 | 6 | 945 | 3.2% |
| spec:d4_k3 | 6 | 939 | 11.9% |
