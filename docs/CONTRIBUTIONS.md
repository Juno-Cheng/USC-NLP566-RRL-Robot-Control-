# Contributions

Running log of who did what. Add a row when you merge work.

| Date | Name | What |
| --- | --- | --- |
| 2026-11-04 | Yuzhou Liu | `src/corruptions.py`: implemented the none, gaussian, dropout, and uniform observation corruptions and the seedable `wrap_env` wrapper. `tests/test_corruptions.py`: identity at intensity 0, seed reproducibility, and per-type checks. |
| 2026-11-23 | Chelroy Limas | PPO tuning: `n_envs`, `ent_coef`, `normalize_obs` in `src/train.py` (with `vecnormalize.pkl` support in `src/evaluate.py`), `scripts/tune_ppo.py` (C0, clean only, separate seeds), tuned settings frozen into all four configs, Docker versions pinned. |
| 2026-11-27 | Yuzhou Liu | Multi-seed pipeline and std matching: `scripts/train_seeds.py` trains every condition on every training seed with the same PPO settings and budget (tuning seeds refused, git commit and package versions logged). `configs/eval_final.yaml` uses fresh test seeds 2000-2009 and uniform half-widths `a = sqrt(3) * sigma`, so Gaussian and uniform noise have the same std at every level (`noise_std()` in `src/corruptions.py`, corruption behaviour unchanged). `src/evaluate.py` adds final distance and success at 5/8/10 cm. `scripts/plot_curves.py` reports mean ± sample std across training seeds on a noise-std axis, validates its input and writes the poster table. `final` stage in `scripts/run_all.sh`, tests. |
| 2026-11-28 | Yuzhou Liu | Final experiment: trained C0-C3 on training seeds 0-4 at 1M steps with the Nov 23 PPO settings (20 runs, all finished) and evaluated them on test seeds 2000-2009, 20 episodes each. Plots, tables and per-run eval files in `results/final_1m_summary/`; checkpoints kept locally. |
