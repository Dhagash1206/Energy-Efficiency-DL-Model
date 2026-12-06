# Cross-device comparison

Admission rule: **margin**.

| Device | Optimum (bootstrap share) | Ratio to ordinary (95% CI) | Draft/verify cost | Fastest | Energy penalty of fastest |
|---|---|---|---|---|---|
| Tesla T4 | d4_k3 (0.55) | 0.724 (0.657-0.838) | 0.778 | d4_k3 | 0.0 % |
| RTX 4060 Laptop | d4_k2 (0.88) | 0.721 (0.665-0.803) | 0.862 | d4_k3 | 2.6 % |
| Intel Arc iGPU | d4_k2 (0.61) | 0.748 (0.715-0.815) | 0.905 | d4_k2 | 0.0 % |
| Intel Core Ultra CPU | d4_k3 (0.41) | 0.996 (0.908-1.096) | 0.620 | d4_k3 | 0.0 % |

## Cross-regret (row = whose optimum, column = where it runs)

| Optimum of \ on | Tesla T4 | RTX 4060 Laptop | Intel Arc iGPU | Intel Core Ultra CPU |
|---|---|---|---|---|
| Tesla T4 | 0.0 % | 2.6 % | 0.5 % | 0.0 % |
| RTX 4060 Laptop | 0.4 % | 0.0 % | 0.0 % | 0.8 % |
| Intel Arc iGPU | 0.4 % | 0.0 % | 0.0 % | 0.8 % |
| Intel Core Ultra CPU | 0.0 % | 2.6 % | 0.5 % | 0.0 % |

## Calibrate-then-decide

| Device | Decision | Regret | Calibration / sweep energy | Reason |
|---|---|---|---|---|
| Tesla T4 | d4_k2 | 0.4 % | 7.6 % | predicted saving 0.257, 95% CI [np.float64(0.17231964395967347), np.float64(0.30646890099932167)] |
| RTX 4060 Laptop | d0_k0 | 38.8 % | 5.0 % | abstain: 95% CI of the saving [np.float64(-0.0272965674925032), np.float64(0.2975499923127938)] includes 0 |
| Intel Arc iGPU | d0_k0 | 33.7 % | 5.8 % | ordinary decoding is predicted cheapest among admissible configs |
| Intel Core Ultra CPU | d0_k0 | 0.4 % | 41.6 % | abstain: 95% CI of the saving [np.float64(-0.020015279782804374), np.float64(0.08814676869170757)] includes 0 |

## Leave-one-device-out transfer

| Device | Predicted | Measured | Regret |
|---|---|---|---|
| Tesla T4 | d4_k2 | d4_k3 | 0.4 % |
| RTX 4060 Laptop | d4_k2 | d4_k2 | 0.0 % |
| Intel Arc iGPU | d4_k2 | d4_k2 | 0.0 % |
| Intel Core Ultra CPU | d4_k2 | d4_k3 | 0.8 % |

## Energy and CO2 saved per million tokens (optimum vs ordinary)

| Device | Wh | g CO2, low-carbon grid (100) | g CO2, EU average (250) | g CO2, world average (480) | g CO2, coal-heavy grid (700) |
|---|---|---|---|---|---|
| Tesla T4 | 111.5 | 11.1 | 27.9 | 53.5 | 78.0 |
| RTX 4060 Laptop | 90.6 | 9.1 | 22.6 | 43.5 | 63.4 |
| Intel Arc iGPU | 210.2 | 21.0 | 52.6 | 100.9 | 147.2 |
| Intel Core Ultra CPU | 4.8 | 0.5 | 1.2 | 2.3 | 3.3 |

## Hypotheses

- **H1_optimum_differs**: not confirmed
- **H2_saves_somewhere**: confirmed
- **H3_calibrate_then_decide**: not confirmed
- **H7_transfer**: confirmed
