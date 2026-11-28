# Spec

Decisions below are the working defaults. Config YAML is frozen on **Nov 1, 2026**. After that date, change only seeds, smoke overrides (`--timesteps`, `--n-steps`), and files under `results/`.

Exception: the shared PPO settings were re-frozen on **Nov 23, 2026** after tuning on the clean baseline (see PPO tuning below). The team agreed to this on Nov 20.

## A1. Environment

Gymnasium MuJoCo `Reacher-v5`. One environment for the main study. Observations are corrupted; actions and dynamics stay clean.

## A2. Algorithm

PPO from Stable-Baselines3. C0-C3 share the same optimizer and network size. The only intended differences are the robustness mechanism in each YAML file.

## A3. Conditions and transfer

| ID | Config | Train observations | Extra mechanism |
| --- | --- | --- | --- |
| C0 | `configs/clean.yaml` | clean | none |
| C1 | `configs/gaussian_aug.yaml` | Gaussian noise | none |
| C2 | `configs/obs_dropout_aug.yaml` | observation dropout | none |
| C3 | `configs/rolldrop.yaml` | clean | dropout on during rollouts, off during updates |

Evaluation (`configs/eval.yaml`) runs clean, Gaussian, dropout, and uniform noise at several intensities. Uniform is held out: no training condition uses it.

- C1 seen: clean and Gaussian
- C2 seen: clean and dropout
- C0 and C3 seen: clean only
- Unseen: every other eval corruption with intensity `> 0`

`scripts/sweep_rolldrop.py` sweeps `rolldrop.sweep_p` for C3.

## PPO tuning

`scripts/tune_ppo.py` chose the shared PPO settings once, and all four conditions use them.

- Tuned on C0 only, scored on clean observations only. No corruption, uniform included, informed the choice.
- Training seeds 100-104 and validation seeds 1000-1002, disjoint from the final training seed (0) and the `eval.yaml` seeds (0-2).
- Searched `learning_rate`, `n_steps`, `ent_coef`, `n_envs`, `normalize_obs`. Fixed: `batch_size`, `n_epochs`, `gamma`, `net_arch`, `total_timesteps`.
- Round 1: current settings plus 24 random combinations, 2 seeds each. Round 2: top 3 on 3 more seeds. The winner has the best mean clean return over 5 seeds.
- Result (`tuning/summary.json`): `learning_rate 3e-4`, `n_steps 1024`, `ent_coef 0.001`, `n_envs 1`, `normalize_obs true`. Clean validation return -4.64 and success 0.66, against -6.53 and 0.22 for the old settings.
- Flag: training return was still rising over the last quarter of training (`still_improving: true`). `total_timesteps` was left at 200000.

## Final multi-seed experiment

Owner: Yuzhou (Alex). Run with `sh scripts/run_all.sh final`; outputs go to `results/final_1m/`, so the midterm results in `results/` stay untouched.

- Budget: 1M steps for every condition, passed as `--timesteps 1000000`. The YAML files keep 200000. Reason: the 1M clean baseline (`results/C0_1m/`) went from 0.67 clean success at 200k to about 0.94 at 1M in the same run.
- PPO settings: the Nov 23 frozen settings, unchanged. `scripts/train_seeds.py` refuses to run if the four configs differ in any shared PPO setting or budget.
- Training seeds: 0, 1, 2 first, then 3 and 4, for every condition. Tuning seeds 100-104 and 1000-1002 are refused.
- Test seeds: 2000-2009 in `configs/eval_final.yaml`, 20 episodes each (200 test episodes per setting and training run). Seeds 0-2 are not reused because the midterm results and the Roll-Drop sweep were scored on them.
- Gaussian vs uniform: matched by standard deviation. `eval_final.yaml` lists uniform half-widths `a = sqrt(3) * sigma` for the Gaussian sigmas, so both have std sigma at each level. `src/corruptions.py` is unchanged (uniform intensity is still the half-width); `noise_std()` converts, and plots put both on a noise-std axis.
- C3 dropout: `dropout_p` stays 0.1. The sweep (0.0001-0.3) showed no clear winner on clean return, which matches the midterm conclusion. Limitation: the sweep ran before tuning (old PPO settings, one seed, eval seeds 0-2), so it does not show that 0.1 is best under the tuned settings.
- Reporting: mean and sample std (ddof=1) across training seeds for return, final distance, and success at 5, 8 and 10 cm. Every model sees the same test episodes and the same noise sequence.

## Success definition

Robustness is mean episodic return vs corruption intensity (robustness curve), plus success rate.

For Reacher, an episode succeeds if the final fingertip-to-target distance is `< 0.05` (last three observation dims).

The study succeeds if a robustness method beats C0 on unseen corruptions without a large drop on clean eval.

## Config schema

Train YAML (`clean.yaml`, `gaussian_aug.yaml`, `obs_dropout_aug.yaml`, `rolldrop.yaml`):

- `condition`, `name`, `env_id`, `algo`, `seed`
- `total_timesteps`, `n_steps`, `batch_size`, `n_epochs`, `learning_rate`, `gamma`, `net_arch`
- `ent_coef`: PPO entropy bonus (default `0.0` when absent)
- `n_envs`: parallel env copies; copy `i` gets corruption seed `seed + i` (default `1`). `n_steps` is per copy.
- `normalize_obs`: running observation normalization after corruption, saved as `vecnormalize.pkl` and applied frozen by `evaluate.py` (default `false`)
- `train_corruption.type`: `none` | `gaussian` | `dropout` | `uniform`
- `train_corruption.intensity`: `0` is identity for every type
- `rolldrop.dropout_p`: used by C3; `0` elsewhere
- `rolldrop.sweep_p`: C3 only

Eval YAML (`eval.yaml`):

- `env_id`, `episodes`, `seeds`, `deterministic`, `success_distance`
- `success_distances`: optional list of extra success cutoffs, each reported as `success_rate_<n>cm` (default: just `success_distance`)
- `corruptions[]`: `id`, `type`, `intensities`

Each run writes `results/<run_id>/` with `model.zip`, `manifest.json`, `config.yaml`, and `eval.csv`.
