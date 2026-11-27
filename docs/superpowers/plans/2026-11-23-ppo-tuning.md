# PPO Tuning on the Clean Baseline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make five PPO settings configurable, tune them on C0 with clean observations and dedicated seeds, and freeze the winner into all four configs.

**Architecture:** `train.py` gains a vectorized env builder (n parallel copies, per-copy corruption seeds, optional `VecNormalize`) and saves normalization stats next to the model. `evaluate.py` applies those stats, frozen, when present. A new `scripts/tune_ppo.py` runs a two-round random search on C0 in parallel worker processes inside the Docker image and writes CSVs to `tuning/`.

**Tech Stack:** Python 3.10 (Docker), stable-baselines3 2.8.0, gymnasium 1.2.3 (MuJoCo `Reacher-v5`), torch 2.5.1 CPU, PyYAML, pytest.

**Spec:** `docs/superpowers/specs/2026-11-23-ppo-tuning-design.md`

## Global Constraints

- All tests and all tuning runs execute inside the `rrl-robot` Docker image, never the local `.venv-1`.
- Pinned versions: `torch==2.5.1` (CPU wheel), `stable-baselines3==2.8.0`, `gymnasium==1.2.3`.
- Tuning uses condition C0 and corruption type `none` only. Uniform (or any) corruption never informs a tuning decision.
- Tuning training seeds: round 1 `100, 101`; round 2 `102, 103, 104`. Validation eval seeds `1000, 1001, 1002`, 20 episodes each, deterministic, success distance 0.05. None of these may be `0, 1, 2`.
- When `n_envs`, `ent_coef`, `normalize_obs` are absent from a config, behaviour equals today's (`1`, `0.0`, `false`).
- Fixed, not tuned: `batch_size 64`, `n_epochs 10`, `gamma 0.99`, `net_arch [64, 64]`, `total_timesteps 200000`.
- Nothing is pushed. Commits are local on branch `feat-ppo-tuning`, and only once the user has OK'd local commits.

Docker command prefix used below (Git Bash; `MSYS_NO_PATHCONV=1` stops path mangling). The repo is bind-mounted, so code edits need no rebuild:

```bash
export MSYS_NO_PATHCONV=1
DRUN='docker run --rm -v "$(pwd -W)":/app -w /app --entrypoint python rrl-robot'
```

## Review Focus

1. **Old runs with no `vecnormalize.pkl`** must evaluate exactly as before. Test: `test_load_obs_normalizer_returns_none_without_stats` (Task 3).
2. **Evaluation must not update normalization stats**, even under heavy noise. Test: `test_obs_normalizer_is_frozen` (Task 3).
3. **C1/C2 with `n_envs > 1`** must not give every copy the same noise stream. Test: `test_make_vec_env_gives_each_copy_its_own_noise_seed` (Task 2).
4. **C3 (`RollDropPolicy`) combined with `normalize_obs` and `n_envs > 1`** must still build and learn. Test: `test_c3_trains_with_vec_env_and_normalization` (Task 2).
5. **A crash midway through a multi-hour round** must not lose finished trials. Test: `test_run_round_skips_trials_already_in_csv` (Task 4).

---

### Task 1: Pinned Docker environment

**Files:**
- Modify: `Docker/requirements.txt`, `requirements.txt` (keep identical)
- Create: `.dockerignore`

**Interfaces:**
- Produces: image tag `rrl-robot`, used by every later task.

- [ ] **Step 1: Pin requirements.** In both files: first line `--extra-index-url https://download.pytorch.org/whl/cpu`, then `torch==2.5.1+cpu`, `stable-baselines3==2.8.0`, `gymnasium[mujoco]==1.2.3`. Leave the other lines as they are, and remove the duplicate `pyyaml` line in `Docker/requirements.txt`.
- [ ] **Step 2: Create `.dockerignore`** excluding `.venv*/`, `.git/`, `.pytest_cache/`, `**/__pycache__/`, `results_local_old/`, `tuning/runs/`.
- [ ] **Step 3: Build.** Run `docker build -f Docker/Dockerfile -t rrl-robot .`. Expected: success, with a build context well under 50 MB.
- [ ] **Step 4: Verify versions.** Run `$DRUN -c "import torch, stable_baselines3, gymnasium; print(torch.__version__, stable_baselines3.__version__, gymnasium.__version__)"`. Expected: `2.5.1+cpu 2.8.0 1.2.3`.
- [ ] **Step 5: Baseline suite.** Run `$DRUN -m pytest -q`. Expected: `65 passed`. If anything fails, stop and report; it is a version problem, not this plan's code.
- [ ] **Step 6: Commit (local)** `chore: pin torch/SB3/gymnasium and add .dockerignore`.

### Task 2: Configurable training (`n_envs`, `ent_coef`, `normalize_obs`)

**Files:**
- Modify: `src/train.py` (`make_env`, new `make_vec_env`, `make_model`, `write_outputs`, `train`, module docstring)
- Test: `tests/test_train.py`

**Interfaces:**
- Consumes: `wrap_env(env, corruption_type, intensity, seed)` from `src/corruptions.py`.
- Produces:
  - `make_env(config, index: int = 0) -> gymnasium.Env`: corruption seed is `config["seed"] + index`.
  - `make_vec_env(config) -> VecEnv`: `DummyVecEnv` of `config.get("n_envs", 1)` copies of `make_env(config, i)`, wrapped in `VecNormalize(norm_obs=True, norm_reward=False)` when `config.get("normalize_obs", False)`.
  - `make_model(env, config)` now passes `ent_coef=config.get("ent_coef", 0.0)`.
  - `write_outputs(run_dir, model, config)` also writes `run_dir / "vecnormalize.pkl"` (via `model.get_vec_normalize_env().save(...)`) when `normalize_obs` is true.
  - `train(config, timesteps=None, n_steps=None, results_root=None, callback=None) -> Path`: `results_root` defaults to `Path.cwd() / "results"`; `callback` goes to `model.learn`; it uses `make_vec_env`.
  - Constant `NORMALIZER_FILE = "vecnormalize.pkl"`.

- [ ] **Step 1: Write failing tests** in `tests/test_train.py`:
  - `test_make_vec_env_defaults_to_one_plain_copy`: C0 config, so `num_envs == 1` and not `isinstance(env, VecNormalize)`.
  - `test_make_vec_env_builds_n_copies`: `config["n_envs"] = 4`, so `num_envs == 4`.
  - `test_make_vec_env_wraps_vecnormalize_when_enabled`: `normalize_obs: True`, so `isinstance(env, VecNormalize)`, `env.norm_obs is True`, `env.norm_reward is False`.
  - `test_make_vec_env_gives_each_copy_its_own_noise_seed`: C1 config, `n_envs = 2`; reset both copies with the same `seed=0`; the two observations differ (same clean state, different noise).
  - `test_make_model_passes_ent_coef`: `ent_coef: 0.01`, so `model.ent_coef == 0.01`; with the key absent, `model.ent_coef == 0.0`.
  - `test_write_outputs_saves_normalizer_when_enabled`: real tiny model on `make_vec_env` with `normalize_obs: True`, so `vecnormalize.pkl` exists. With it disabled, the file is absent.
  - `test_c3_trains_with_vec_env_and_normalization`: C3 config, `n_envs 2`, `normalize_obs True`, `train(cfg, timesteps=128, n_steps=64, results_root=tmp_path)`; `model.zip` and `vecnormalize.pkl` exist.
  - Update `test_train_applies_overrides_and_learns`: monkeypatch `src.train.make_vec_env` instead of `make_env`; assert `learn` is called with `total_timesteps=128, callback=None`; add an assert that `results_root=tmp_path / "x"` yields `tmp_path / "x" / "C0_clean_seed0"`.
- [ ] **Step 2: Run** `$DRUN -m pytest tests/test_train.py -q`. Expected: the new tests FAIL (ImportError on `make_vec_env`, then attribute errors).
- [ ] **Step 3: Implement** the Interfaces above in `src/train.py`. Update the module docstring (pipeline line and `results/<run_id>/` file list) to mention `vecnormalize.pkl`.
- [ ] **Step 4: Run** `$DRUN -m pytest -q`. Expected: all pass (65 old, adjusted, plus the new ones).
- [ ] **Step 5: Commit (local)** `feat: configurable n_envs, ent_coef and observation normalization`.

### Task 3: Evaluation honours saved normalization

**Files:**
- Modify: `src/evaluate.py` (new `load_obs_normalizer`; `run_episode`, `evaluate_cell`, `evaluate_run` take the transform)
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Consumes: `NORMALIZER_FILE`, `train(...)` from Task 2.
- Produces:
  - `load_obs_normalizer(run_dir, env_id) -> Callable[[np.ndarray], np.ndarray] | None`: `None` when `run_dir / NORMALIZER_FILE` is missing; otherwise `VecNormalize.load(path, DummyVecEnv([lambda: gymnasium.make(env_id)]))` with `training = False`, `norm_reward = False`, returning its `normalize_obs`.
  - `run_episode(model, env, seed, deterministic, success_distance, obs_transform=None)`: applies `obs_transform` to every observation before `model.predict`.
  - `evaluate_cell(model, eval_config, corruption_type, intensity, obs_transform=None)`.
  - `evaluate_run(run_dir, eval_config)`: loads the normalizer once and passes it through. The CSV format is unchanged.

- [ ] **Step 1: Write failing tests** in `tests/test_evaluate.py`:
  - `test_load_obs_normalizer_returns_none_without_stats(tmp_path)`: returns `None`.
  - `test_load_obs_normalizer_normalizes`: tiny normalized C0 run via `train(..., timesteps=256, n_steps=64, results_root=tmp_path)`; for a raw reset observation, the result equals `np.clip((obs - mean) / sqrt(var + 1e-8), -10, 10)` computed from the pickled `obs_rms`.
  - `test_obs_normalizer_is_frozen`: call the transform 100 times on `obs * 50`; `obs_rms.mean` and `.var` are unchanged (keep a handle on the loaded `VecNormalize` via a small helper or re-load and compare).
  - `test_run_episode_applies_obs_transform`: a fake model records the observations it gets; with `obs_transform=lambda o: o * 0`, every recorded observation is all zeros.
  - `test_evaluate_run_end_to_end_with_normalization`: tiny normalized run and an `eval_config` with 1 seed, 1 episode, one `uniform` corruption at `[0.0, 0.1]`; 2 rows; finite `mean_return`.
- [ ] **Step 2: Run** `$DRUN -m pytest tests/test_evaluate.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement** the Interfaces above. Update the module docstring to say normalization stats are applied frozen when present.
- [ ] **Step 4: Run** `$DRUN -m pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit (local)** `feat: evaluate.py applies saved observation normalization`.

### Task 4: Tuning script

**Files:**
- Create: `scripts/tune_ppo.py`
- Test: `tests/test_tune_ppo.py`
- Modify: `.gitignore` (add `tuning/runs/`)

**Interfaces:**
- Consumes: `load_config`, `train(config, timesteps, n_steps, results_root, callback)`, `NORMALIZER_FILE` (Task 2); `load_obs_normalizer`, `evaluate_cell` (Task 3).
- Produces (module constants and functions):
  - `SEARCH_SPACE = {"learning_rate": [1e-4, 3e-4, 1e-3], "n_steps": [512, 1024, 2048], "ent_coef": [0.0, 0.001, 0.01], "n_envs": [1, 4, 8], "normalize_obs": [False, True]}`
  - `REFERENCE = {"learning_rate": 3e-4, "n_steps": 2048, "ent_coef": 0.0, "n_envs": 1, "normalize_obs": False}`
  - `ROUND1_SEEDS = (100, 101)`, `ROUND2_SEEDS = (102, 103, 104)`, `VALIDATION_SEEDS = (1000, 1001, 1002)`, `RESERVED_SEEDS = {0, 1, 2}`, `N_SAMPLES = 24`, `SAMPLE_RNG_SEED = 566`, `TOP_K = 3`
  - `trial_id(params: dict) -> str`: stable and filesystem-safe, e.g. `lr0.0003_ns2048_ent0.0_env1_normF`.
  - `sample_configs(n=N_SAMPLES, rng_seed=SAMPLE_RNG_SEED) -> list[dict]`: `REFERENCE` first, then `n` distinct random combinations excluding `REFERENCE`.
  - `validation_eval_config() -> dict`: `env_id "Reacher-v5"`, `episodes 20`, `seeds list(VALIDATION_SEEDS)`, `deterministic True`, `success_distance 0.05`.
  - `run_trial(base_config: dict, params: dict, seed: int, out_dir: Path) -> dict`: trains C0 with `params` and `seed` into `out_dir / "runs"`, validates with `evaluate_cell(model, validation_eval_config(), "none", 0.0, obs_transform)`, deletes the run folder, and returns a row with `trial_id`, each param, `seed`, `mean_return`, `mean_success_rate`, `train_return_75pct`, `train_return_final`, `wall_seconds`. The first line calls `torch.set_num_threads(1)`.
  - `TrainReturnTracker(BaseCallback)`: at each rollout end, records `mean(ep_info_buffer rewards)` and `num_timesteps`, and exposes `at_fraction(f) -> float` (last recorded value at or before `f * total_timesteps`).
  - `run_round(base_config, param_list, seeds, csv_path, workers) -> list[dict]`: runs every `(params, seed)` pair not already in `csv_path` (matched on `trial_id` and `seed`) through a `multiprocessing.Pool(workers)` and appends each row to the CSV as it completes.
  - `select_top(rows, k=TOP_K) -> list[dict]`: groups by `trial_id`, ranks by mean `mean_return` (higher is better), breaks ties by mean `mean_success_rate`, returns params.
  - `summarize(rows) -> dict`: same grouping across all seeds; returns `{"winner": params, "mean_return", "mean_success_rate", "n_seeds", "still_improving": bool}`, where `still_improving` is true if the winner's mean `train_return_final - train_return_75pct > 0.2`.
  - CLI: `python scripts/tune_ppo.py --round {1,2} [--workers 12] [--out tuning] [--timesteps N] [--samples N]`. Round 1 writes `tuning/round1.csv`. Round 2 reads `round1.csv`, runs `select_top` on `ROUND2_SEEDS`, writes `tuning/round2.csv`, then writes `tuning/summary.json` from `summarize(round1 rows for the top 3 + round2 rows)`. It always loads `configs/clean.yaml`.

- [ ] **Step 1: Write failing tests** in `tests/test_tune_ppo.py`:
  - `test_tuning_seeds_never_touch_final_seeds`: `RESERVED_SEEDS` is disjoint from `ROUND1_SEEDS`, `ROUND2_SEEDS` and `VALIDATION_SEEDS`; also `set(load_config("configs/eval.yaml")["seeds"]) <= RESERVED_SEEDS`, so a later edit to the eval seeds can't silently overlap.
  - `test_sample_configs_reference_first_and_distinct`: length 25, `[0] == REFERENCE`, all `trial_id`s unique, every value drawn from `SEARCH_SPACE`, and deterministic across two calls.
  - `test_validation_is_clean_only`: monkeypatch `train` (writes a fake run dir) and `evaluate_cell` (records `corruption_type`, `intensity`, `eval_config["seeds"]`); call `run_trial`; recorded calls are exactly `[("none", 0.0, [1000, 1001, 1002])]`.
  - `test_run_trial_uses_c0_and_given_seed`: with the same mocks, the config passed to `train` has `condition == "C0"`, `train_corruption.type == "none"`, the given seed, and the params applied.
  - `test_run_round_skips_trials_already_in_csv`: pre-write a CSV containing one `(trial_id, seed)`; monkeypatch `run_trial` to count calls; run with `workers=1` on 2 params x 1 seed; it is called once and the CSV ends with 2 rows.
  - `test_select_top_ranks_by_mean_return_then_success`: synthetic rows with a tie on return broken by success.
  - `test_summarize_flags_still_improving`: synthetic rows, with `final - 75pct = 0.5` giving true and `0.1` giving false.
- [ ] **Step 2: Run** `$DRUN -m pytest tests/test_tune_ppo.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `scripts/tune_ppo.py` to the Interfaces above. Add `tuning/runs/` to `.gitignore`.
- [ ] **Step 4: Run** `$DRUN -m pytest -q`. Expected: all pass.
- [ ] **Step 5: Smoke run.** Run `$DRUN scripts/tune_ppo.py --round 1 --samples 2 --timesteps 4096 --workers 3 --out /tmp/tune_smoke`. Expected: it prints 6 finished trials and leaves no run folders behind.
- [ ] **Step 6: Commit (local)** `feat: add C0-only PPO tuning script`.

### Task 5: Run the search

**Files:**
- Create (outputs): `tuning/round1.csv`, `tuning/round2.csv`, `tuning/summary.json`

- [ ] **Step 1: Time one trial.** Run `$DRUN scripts/tune_ppo.py --round 1 --samples 0 --workers 1 --out tuning/_timing` (reference only, 2 seeds). Report `wall_seconds`, and estimate round 1 as `50 trials x wall_seconds / 12 workers`. Tell the user the estimate before continuing; if it exceeds ~6 h, ask whether to reduce `--samples`.
- [ ] **Step 2: Round 1.** Run `docker run -d --name rrl-tune ... scripts/tune_ppo.py --round 1 --workers 12` (same flags as `$DRUN` minus `--rm`). Watch progress with `docker logs -f rrl-tune` and the row count of `tuning/round1.csv`. Expected: 50 rows.
- [ ] **Step 3: Round 2.** Run `$DRUN scripts/tune_ppo.py --round 2 --workers 9`. Expected: 9 rows in `round2.csv` and `summary.json` written.
- [ ] **Step 4: Report** the winner, its 5-seed mean return and success rate against the reference row, and the `still_improving` flag (flag only, change nothing). Delete `tuning/_timing`.
- [ ] **Step 5: Commit (local)** `results: PPO tuning on C0 (clean, seeds 100-104 / val 1000-1002)`.

### Task 6: Freeze into all four conditions

**Files:**
- Modify: `configs/clean.yaml`, `configs/gaussian_aug.yaml`, `configs/obs_dropout_aug.yaml`, `configs/rolldrop.yaml`, `docs/SPEC.md`, `docs/CONTRIBUTIONS.md`, `README.md` (config description only)
- Test: `tests/test_train.py`

**Interfaces:**
- Consumes: `tuning/summary.json["winner"]`.

- [ ] **Step 1: Write failing test** `test_all_conditions_share_ppo_settings`: for the keys `learning_rate, n_steps, ent_coef, n_envs, normalize_obs, batch_size, n_epochs, gamma, net_arch, total_timesteps`, all four configs have identical values, and they equal `json.load(open("tuning/summary.json"))["winner"]` for the five tuned keys.
- [ ] **Step 2: Run it.** Expected: FAIL (the keys are missing).
- [ ] **Step 3: Edit the four YAMLs** by hand, keeping the comments. Set the five winner values, and change the header to `# C<n>. Frozen on Nov 1; PPO settings re-frozen on <date> from tuning/summary.json (C0, clean only).`
- [ ] **Step 4: Update `SPEC.md`.** Under Config schema, add the three new fields with their defaults. Add a "PPO tuning" section: C0 only, clean only, training seeds 100-104, validation seeds 1000-1002, uniform never used, re-freeze date. Add a `CONTRIBUTIONS.md` row for Chelroy. In the README's description of `configs/`, mention the new fields.
- [ ] **Step 5: Run** `$DRUN -m pytest -q`. Expected: all pass.
- [ ] **Step 6: Commit (local)** `config: freeze tuned PPO settings for C0-C3`. Do not push.
