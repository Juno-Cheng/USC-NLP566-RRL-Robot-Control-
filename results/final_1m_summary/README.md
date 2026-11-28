# Final multi-seed results

Final experiment for the poster and the final report. Run by Yuzhou (Alex) Liu on Nov 27-28, 2026.
Design and rules are in `docs/SPEC.md` ("Final multi-seed experiment").

## Setup

- Conditions C0-C3 from `configs/`, trained with the PPO settings frozen on Nov 23 (`tuning/summary.json`).
- 1M steps per run, training seeds 0-4 for every condition: 20 runs, all finished.
- Evaluation: `configs/eval_final.yaml`. Test seeds 2000-2009 with 20 episodes each (200 episodes per setting per run), never used before. Gaussian and uniform noise are matched by standard deviation: uniform half-width `a = sqrt(3) * sigma`, so both curves share a noise-std axis.
- Every run sees the same test episodes and the same noise sequence.
- Numbers are mean ± sample std (ddof=1) over the 5 training seeds. Each seed's value is its mean over the 10 test seeds.

## Results

Clean observations:

| Condition | Return | Final distance (m) | Success 5 cm | Success 8 cm | Success 10 cm |
| --- | --- | --- | --- | --- | --- |
| C0 clean | -4.22 ± 0.39 | 0.02 ± 0.01 | 92% ± 7% | 96% ± 5% | 97% ± 4% |
| C1 Gaussian aug | -7.82 ± 0.84 | 0.12 ± 0.02 | 15% ± 10% | 32% ± 11% | 46% ± 9% |
| C2 dropout aug | -6.06 ± 0.39 | 0.08 ± 0.01 | 36% ± 5% | 65% ± 10% | 77% ± 9% |
| C3 Roll-Drop | -5.93 ± 0.68 | 0.06 ± 0.01 | 55% ± 17% | 82% ± 9% | 89% ± 6% |

Mean return at the strongest level of each corruption:

| Condition | Gaussian, std 0.4 | Dropout, p 0.6 | Uniform, std 0.4 (unseen) |
| --- | --- | --- | --- |
| C0 clean | -13.31 ± 0.74 | -9.17 ± 0.40 | -13.70 ± 0.72 |
| C1 Gaussian aug | -11.49 ± 0.84 | -10.69 ± 0.91 | -11.72 ± 0.85 |
| C2 dropout aug | -11.89 ± 0.28 | -9.40 ± 0.73 | -12.14 ± 0.45 |
| C3 Roll-Drop | -24.09 ± 3.49 | -16.13 ± 3.02 | -24.62 ± 3.55 |

Poster table (return change from clean at the strongest level, and clean success):

| condition | name | n_seeds | clean_return | gaussian_return_change | dropout_return_change | uniform_return_change | clean_success_rate_5cm | clean_success_rate_8cm | clean_success_rate_10cm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C0 | clean | 5 | -4.22 ± 0.39 | -9.09 ± 0.59 | -4.95 ± 0.63 | -9.48 ± 0.51 | 92% ± 7% | 96% ± 5% | 97% ± 4% |
| C1 | gaussian_aug | 5 | -7.82 ± 0.84 | -3.68 ± 0.86 | -2.88 ± 1.03 | -3.90 ± 0.83 | 15% ± 10% | 32% ± 11% | 46% ± 9% |
| C2 | obs_dropout_aug | 5 | -6.06 ± 0.39 | -5.83 ± 0.31 | -3.34 ± 0.57 | -6.08 ± 0.55 | 36% ± 5% | 65% ± 10% | 77% ± 9% |
| C3 | rolldrop | 5 | -5.93 ± 0.68 | -18.16 ± 3.39 | -10.20 ± 2.81 | -18.69 ± 3.48 | 55% ± 17% | 82% ± 9% | 89% ± 6% |

Return change at the highest level: gaussian at intensity 0.4, noise std 0.4; dropout at p = 0.6; uniform at intensity 0.693, noise std 0.4.

`summary_by_intensity.csv` has every level, including final distance and success at 5, 8 and 10 cm.

## Caveats

- C3 uses `dropout_p = 0.1`. The Roll-Drop sweep that kept this value ran before PPO tuning (old settings, one seed, eval seeds 0-2), so it does not show that 0.1 is best under the tuned settings. The published Roll-Drop value is 0.0001.
- Once matched by std, uniform and Gaussian results nearly coincide for every condition, so in this setup the held-out uniform noise is a weak test of transfer to an unseen corruption.
- At the strongest noise, success rates are compressed (about 16-41% at 10 cm), so return and final distance separate the conditions better there.
- 5 seeds and no formal significance test: treat gaps of about one std as unresolved.

## Files

| File | Contents |
| --- | --- |
| `robustness_curves.png` | Mean return vs noise level with a ±1 std band over seeds |
| `poster_table.md`, `poster_table.csv` | Poster table above |
| `summary_by_intensity.csv` | Mean and std over seeds for every condition, corruption and level: return, final distance, success at 5/8/10 cm |
| `seen_vs_unseen.csv` | Clean, seen and unseen mean return per condition, with std over seeds |
| `per_run_eval/<run_id>.csv` | Per-run evaluation output (16 settings each), the input to every table here |
| `runs.csv` | Training status, wall time and peak memory per run |
| `experiment.json` | Launch records: git commit, package versions, seeds, configs |
| `eval_config_used.yaml`, `eval_git_commit.txt` | Exact evaluation protocol and code commit |
| `eval_resume.txt` | Note on the evaluation restart (see Provenance) |

## Provenance

- Code: commit `6ec118b` on branch `feat/final-multiseed`. Packages: torch 2.5.1+cpu, stable-baselines3 2.8.0, gymnasium 1.2.3, mujoco 3.17.0, numpy 2.2.6.
- Checkpoints, training curves and monitoring logs (6 MB) are not in git. They are kept locally in `results/final_1m/` and are available on request.
- The first evaluation of all 20 runs was stopped by the host running low on memory after 9 runs. The 5 runs without results were then evaluated on their own with the same commit and config. The 6 earlier runs that had been evaluated twice gave byte-identical files, so evaluation is deterministic.
- Every table was recomputed independently from `per_run_eval/` before delivery and matched.

To rerun everything: `sh scripts/run_all.sh final` (about 1 hour of training on 8-12 cores, plus about 20 minutes of evaluation).
