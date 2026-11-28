| condition | name | n_seeds | clean_return | gaussian_return_change | dropout_return_change | uniform_return_change | clean_success_rate_5cm | clean_success_rate_8cm | clean_success_rate_10cm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C0 | clean | 5 | -4.22 ± 0.39 | -9.09 ± 0.59 | -4.95 ± 0.63 | -9.48 ± 0.51 | 92% ± 7% | 96% ± 5% | 97% ± 4% |
| C1 | gaussian_aug | 5 | -7.82 ± 0.84 | -3.68 ± 0.86 | -2.88 ± 1.03 | -3.90 ± 0.83 | 15% ± 10% | 32% ± 11% | 46% ± 9% |
| C2 | obs_dropout_aug | 5 | -6.06 ± 0.39 | -5.83 ± 0.31 | -3.34 ± 0.57 | -6.08 ± 0.55 | 36% ± 5% | 65% ± 10% | 77% ± 9% |
| C3 | rolldrop | 5 | -5.93 ± 0.68 | -18.16 ± 3.39 | -10.20 ± 2.81 | -18.69 ± 3.48 | 55% ± 17% | 82% ± 9% | 89% ± 6% |

Return change at the highest level: gaussian at intensity 0.4, noise std 0.4; dropout at p = 0.6; uniform at intensity 0.693, noise std 0.4.
