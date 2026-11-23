# PPO tuning on the clean baseline: design

Date: 2026-11-23. Owner: Chelroy. Status: approved in chat, not yet implemented.

## Why

The first C0-C3 results come from undertrained policies (clean success 10-30%, return about -7). Weak baselines make robustness comparisons noisy. The team agreed (Yuno, Nov 20) to tune PPO once on the clean baseline, freeze the result, and retrain all four conditions with it.

## Goals

- Five settings become configurable per YAML: `learning_rate`, `n_steps`, `ent_coef`, `n_envs`, `normalize_obs`.
- Tune them on C0 with clean observations only, using seeds the final experiment never uses.
- Freeze the winner into all four configs and record the change in `SPEC.md`.

## Non-goals

- Retraining the final C0-C3 runs (handed back to the team).
- Tuning per condition, or tuning `batch_size`, `n_epochs`, `gamma`, `net_arch`, `total_timesteps`.
- Adding `git_commit` to `manifest.json`.

## Anti-goals (a failure even if the code works)

- Any tuning decision informed by uniform noise, or by any corrupted evaluation.
- Reusing final train seed 0 or `eval.yaml` seeds 0-2 during tuning.
- A normalized model evaluated on raw observations (silently wrong scores).
- Changing current behaviour when the new fields are absent: existing results and tests stay valid.

## Constraints

- Run inside the Docker image, with versions pinned to the ones behind the team's published results: `torch==2.5.1` (CPU wheel), `stable-baselines3==2.8.0`, `gymnasium==1.2.3`.
- Nothing is pushed. Work stays on local branch `feat-ppo-tuning`.

## Approaches considered

1. **Grid search over all 162 combinations.** Exhaustive, but about 324 runs at 2 seeds. Too slow for the remaining time.
2. **Random search plus a confirmation round (picked).** About 24 random configs at 2 seeds, then the top 3 rerun on 3 more seeds. Roughly 60 runs, covers the space well, and the confirmation round guards against a lucky seed.
3. **Optuna or another Bayesian optimizer.** Fewer runs in theory, but it adds a dependency and is hard to parallelise reproducibly on one machine. Not worth it for 5 knobs.

## Design

**Config.** New optional fields: `n_envs` (default 1), `ent_coef` (default 0.0), `normalize_obs` (default false). `learning_rate` and `n_steps` already exist. `n_steps` is per environment, so one rollout holds `n_steps * n_envs` steps.

**train.py**
- Build `n_envs` copies of the env in a `DummyVecEnv`. Copy `i` gets corruption seed `seed + i`, so parallel copies never share a noise stream.
- Order: corruption, then `VecNormalize(norm_obs=True, norm_reward=False)` when `normalize_obs` is true. This matches a noisy sensor feeding a policy that rescales its inputs.
- Pass `ent_coef` to PPO.
- Save the normalization stats as `results/<run_id>/vecnormalize.pkl` when used.

**evaluate.py.** If `vecnormalize.pkl` sits next to `model.zip`, load it frozen (`training=False`) and normalize each observation before `model.predict`. The episode loop and `info["reward_dist"]` success check stay unchanged.

**scripts/tune_ppo.py**
- C0 only. Training seeds 100 and 101; validation evaluation on clean observations only, seeds 1000-1002, 20 episodes each.
- Search space:

  | Setting | Values |
  |---|---|
  | learning_rate | 1e-4, 3e-4, 1e-3 |
  | n_steps | 512, 1024, 2048 |
  | ent_coef | 0, 0.001, 0.01 |
  | n_envs | 1, 4, 8 |
  | normalize_obs | false, true |

- Round 1: 24 configs sampled with a fixed RNG seed, plus the current settings as a reference. Round 2: top 3 by mean clean return, rerun on training seeds 102-104.
- Pick the best mean clean return across all 5 seeds, breaking ties by success rate.
- Runs execute in parallel worker processes. Output goes to `tuning/` (CSV per round plus a summary), outside `results/`, so `evaluate.py` and `plot_curves.py` never see it. Model files from tuning are not kept.

**Freeze.** Write the winner into `clean.yaml`, `gaussian_aug.yaml`, `obs_dropout_aug.yaml` and `rolldrop.yaml`. Update the YAML header comments and `SPEC.md` with the new freeze date and the rule that tuning used C0, clean observations and separate seeds only. Add a row to `CONTRIBUTIONS.md`.

**Tests.** Defaults reproduce current behaviour; per-env corruption seeds differ; `ent_coef` reaches PPO; `vecnormalize.pkl` is written and loaded by `evaluate.py`; tuning seeds never overlap 0-2; the tuning script never requests a corruption other than `none`.

## Left to the builder

- Exact worker count (about 12-14 of the 16 cores).
- The Docker invocation for the tuning script.
- Flagging, without acting on it, if the top configs are still improving at 200k steps.
