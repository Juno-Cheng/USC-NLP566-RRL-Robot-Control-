# Contributions

Running log of who did what. Add a row when you merge work.

| Date | Name | What |
| --- | --- | --- |
| 2026-11-04 | Yuzhou Liu | `src/corruptions.py`: implemented the none, gaussian, dropout, and uniform observation corruptions and the seedable `wrap_env` wrapper. `tests/test_corruptions.py`: identity at intensity 0, seed reproducibility, and per-type checks. |
| 2026-11-23 | Chelroy Limas | PPO tuning: `n_envs`, `ent_coef`, `normalize_obs` in `src/train.py` (with `vecnormalize.pkl` support in `src/evaluate.py`), `scripts/tune_ppo.py` (C0, clean only, separate seeds), tuned settings frozen into all four configs, Docker versions pinned. |
| 2026-11-27 | Yuzhou Liu | Final multi-seed pipeline: `scripts/train_seeds.py` (every condition on every training seed, same PPO settings and budget enforced, tuning seeds refused, git commit and versions logged), `configs/eval_final.yaml` (fresh test seeds 2000-2009, uniform matched to Gaussian by std via `a = sqrt(3) * sigma`, success at 5/8/10 cm), `noise_std()` in `src/corruptions.py`, final distance and multi-cutoff success in `src/evaluate.py`, mean ± std across seeds plus poster table in `scripts/plot_curves.py`, `final` stage in `scripts/run_all.sh`, tests. |
