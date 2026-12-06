# CPU clock during the measurements: hardware_aware_selective_feedback\results\review\final_xpu

14302 one-second samples. Effective clock median 416 MHz (5th-95th percentile 311-849); while busy, 0.0% of samples below 90 % of the median.

## diag_dv.json: largest gap between configurations 7.2% (above 5 %: the clock could bias this comparison)

| Configuration | Records | Mean effective MHz | CV across records |
|---|---:|---:|---:|
| engine:d0_k0 | 12 | 494 | 33.4% |
| hf_generate:d0_k0 | 12 | 475 | 31.3% |
| hf_loop:d0_k0 | 12 | 479 | 31.6% |
| spec:d4_k2 | 12 | 484 | 25.4% |
| spec_dv16384:d4_k2 | 12 | 498 | 40.1% |
| spec_dv32768:d4_k2 | 12 | 509 | 37.2% |
| spec_dv8192:d4_k2 | 12 | 493 | 38.1% |

## diag_ordinary.json: largest gap between configurations 25.3% (above 5 %: the clock could bias this comparison)

| Configuration | Records | Mean effective MHz | CV across records |
|---|---:|---:|---:|
| engine:d0_k0 | 6 | 467 | 23.2% |
| hf_generate:d0_k0 | 6 | 398 | 14.1% |
| hf_loop:d0_k0 | 6 | 442 | 20.3% |
| spec:d4_k2 | 6 | 373 | 14.7% |

## p5_fair.json: largest gap between configurations 22.1% (above 5 %: the clock could bias this comparison)

| Configuration | Records | Mean effective MHz | CV across records |
|---|---:|---:|---:|
| adaptive | 30 | 443 | 27.0% |
| adaptive_calibration | 11 | 753 | 3.9% |
| always_observe | 30 | 508 | 26.1% |
| bandit | 30 | 442 | 30.8% |
| bandit_calibration | 11 | 744 | 4.6% |
| calibration | 7 | 902 | 22.7% |
| calibration_pair_all_base | 8 | 741 | 6.5% |
| calibration_pair_all_observed | 8 | 714 | 16.2% |
| calibration_pair_selected_base | 8 | 744 | 6.2% |
| calibration_pair_selected_observed | 8 | 757 | 2.4% |
| del | 30 | 514 | 32.0% |
| dynamic_k | 30 | 453 | 24.1% |
| exp3 | 30 | 460 | 32.1% |
| exp3_calibration | 11 | 747 | 6.3% |
| fixed | 30 | 453 | 34.6% |
| fixed_d12_k3 | 30 | 451 | 23.6% |
| frozen_context | 30 | 426 | 21.9% |
| never_observe | 30 | 421 | 26.0% |
| ordinary | 30 | 435 | 24.7% |
| selected_observe | 30 | 482 | 27.3% |
| thompson | 30 | 454 | 23.9% |
| thompson_calibration | 11 | 742 | 2.9% |
