# Contributions

Running log of who did what. Add a row when you merge work.

| Date | Name | What |
| --- | --- | --- |
| 2026-11-04 | Yuzhou Liu | `src/corruptions.py`: implemented the none, gaussian, dropout, and uniform observation corruptions and the seedable `wrap_env` wrapper. `tests/test_corruptions.py`: identity at intensity 0, seed reproducibility, and per-type checks. |
| 2026-11-23 | Chelroy Limas | PPO tuning: `n_envs`, `ent_coef`, `normalize_obs` in `src/train.py` (with `vecnormalize.pkl` support in `src/evaluate.py`), `scripts/tune_ppo.py` (C0, clean only, separate seeds), tuned settings frozen into all four configs, Docker versions pinned. |
