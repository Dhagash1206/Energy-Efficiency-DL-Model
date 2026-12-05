# Calibration payback: deploy only if the saving repays the search

Deploy iff H x s_LCB x E_req > E_cal. E_cal = micro-calibration energy (all of it counted as overhead); s_LCB = lower 95 % bound of the predicted saving; E_req = ordinary energy per request. Payback horizon H* = E_cal / (s_LCB x E_req).

| Device | Rule | Decision | Predicted saving | Lower bound | Calibration cost (ordinary requests) | Payback H* (requests) | Net saving at 100 / 1,000 / 10,000 requests |
|---|---|---|---:|---:|---:|---:|---|
| Tesla T4 | committed (strict rule) | d4_k2 | 25.7% | 17.2% | 26.4 | 153 | -9.1% / +14.6% / +17.0% |
| Tesla T4 | margin rule (post hoc) | d4_k2 | 25.7% | 17.2% | 26.4 | 153 | -9.1% / +14.6% / +17.0% |
| Intel Arc iGPU | committed (strict rule) | d0_k0 | 0.0% | n/a | 21.1 | never (abstain) | 0 (ordinary decoding) |
| Intel Arc iGPU | margin rule (post hoc) | d4_k2 | 19.6% | 10.3% | 21.1 | 205 | -10.8% / +8.2% / +10.1% |
| Intel Core Ultra CPU | committed (strict rule) | d0_k0 | 5.6% | -2.0% | 36.5 | never (abstain) | 0 (ordinary decoding) |
| Intel Core Ultra CPU | margin rule (post hoc) | d0_k0 | 5.6% | -2.0% | 36.5 | never (abstain) | 0 (ordinary decoding) |

Online learner on the T4 (controller_bound.py, same accounting): break-even after 167,463 requests to resolve a 2% difference, 26,835 requests to resolve a 5% difference. The held-out runs had 60 requests per policy.

Assumptions: calibration prompts exchangeable with deployment requests; the bound is a prompt bootstrap over 6 prompts taken after choosing the best configuration (optimistic); stationary energy per request. Calibration on live traffic would cost less than shown (its requests are served).
