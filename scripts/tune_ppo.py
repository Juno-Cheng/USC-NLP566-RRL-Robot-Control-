"""Tune PPO settings on the clean baseline (C0) only, then freeze them for C0-C3.

Rules (docs/SPEC.md, "PPO tuning"):

- Condition C0 and clean observations only. No corruption, and never uniform
  noise, informs a tuning decision.
- Tuning trains on seeds 100-104 and validates on seeds 1000-1002, so it never
  touches the final experiment's training seed 0 or eval.yaml seeds 0-2.

Round 1 tries the current settings plus 24 random combinations of
SEARCH_SPACE on seeds 100 and 101. Round 2 reruns the top 3 on seeds 102-104,
and the best mean clean return over all 5 seeds wins (ties go to success rate).

    configs/clean.yaml --tune_ppo.py--> tuning/round1.csv, round2.csv, summary.json

CLI (run inside the rrl-robot Docker image):

    python scripts/tune_ppo.py --round 1 --workers 12
    python scripts/tune_ppo.py --round 2 --workers 9

Each finished trial is appended to the round's CSV straight away, and a rerun
skips trials already in it, so a crash only loses the trials in flight.
Trained models are deleted after validation; only the CSV rows are kept.
"""

import argparse
import copy
import csv
import itertools
import json
import math
import multiprocessing
import random
import shutil
import statistics
import time
from functools import partial
from pathlib import Path

import torch
from stable_baselines3.common.callbacks import BaseCallback

from src.evaluate import evaluate_cell, load_model, load_obs_normalizer
from src.train import load_config, train

SEARCH_SPACE = {
    "learning_rate": [1e-4, 3e-4, 1e-3],
    "n_steps": [512, 1024, 2048],
    "ent_coef": [0.0, 0.001, 0.01],
    "n_envs": [1, 4, 8],
    "normalize_obs": [False, True],
}
REFERENCE = {
    "learning_rate": 3e-4,
    "n_steps": 2048,
    "ent_coef": 0.0,
    "n_envs": 1,
    "normalize_obs": False,
}
ROUND1_SEEDS = (100, 101)
ROUND2_SEEDS = (102, 103, 104)
VALIDATION_SEEDS = (1000, 1001, 1002)
RESERVED_SEEDS = {0, 1, 2}
N_SAMPLES = 24
SAMPLE_RNG_SEED = 566
TOP_K = 3
STILL_IMPROVING_GAIN = 0.2
BASE_CONFIG = "configs/clean.yaml"

ROW_FIELDS = (
    "trial_id",
    *SEARCH_SPACE,
    "seed",
    "mean_return",
    "mean_success_rate",
    "train_return_75pct",
    "train_return_final",
    "wall_seconds",
)


def trial_id(params):
    """Stable, filesystem-safe name for one setting combination."""
    return (
        f"lr{params['learning_rate']:g}_ns{params['n_steps']}"
        f"_ent{params['ent_coef']:g}_env{params['n_envs']}"
        f"_norm{'T' if params['normalize_obs'] else 'F'}"
    )


def sample_configs(n=N_SAMPLES, rng_seed=SAMPLE_RNG_SEED):
    """REFERENCE first, then n distinct random combinations (never REFERENCE)."""
    keys = list(SEARCH_SPACE)
    combos = [dict(zip(keys, values)) for values in itertools.product(*SEARCH_SPACE.values())]
    others = [c for c in combos if c != REFERENCE]
    return [dict(REFERENCE)] + random.Random(rng_seed).sample(others, n)


def validation_eval_config():
    return {
        "env_id": "Reacher-v5",
        "episodes": 20,
        "seeds": list(VALIDATION_SEEDS),
        "deterministic": True,
        "success_distance": 0.05,
    }


class TrainReturnTracker(BaseCallback):
    """Records the rolling training-episode return at the end of each rollout."""

    def __init__(self, total_timesteps):
        super().__init__()
        self.total_timesteps = total_timesteps
        self.history = []  # (num_timesteps, mean return of the last 100 episodes)

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        buffer = self.model.ep_info_buffer
        if buffer:
            self.history.append(
                (self.num_timesteps, statistics.fmean(ep["r"] for ep in buffer))
            )

    def at_fraction(self, fraction):
        """Last recorded value at or before fraction * total_timesteps, else nan."""
        limit = fraction * self.total_timesteps
        values = [value for step, value in self.history if step <= limit]
        return values[-1] if values else math.nan


def run_trial(base_config, params, seed, out_dir):
    """Train C0 with params on one seed, validate on clean observations, clean up."""
    torch.set_num_threads(1)
    if base_config["condition"] != "C0" or base_config["train_corruption"]["type"] != "none":
        raise ValueError("tuning runs on the clean baseline (C0) only")
    if seed in RESERVED_SEEDS:
        raise ValueError(f"seed {seed} is reserved for the final experiment")

    config = copy.deepcopy(base_config)
    config.update(params)
    config["seed"] = seed
    config["name"] = f"tune_{trial_id(params)}"
    tracker = TrainReturnTracker(config["total_timesteps"])

    start = time.monotonic()
    run_dir = train(config, results_root=Path(out_dir) / "runs", callback=tracker)
    try:
        model = load_model(run_dir / "model.zip")
        obs_transform = load_obs_normalizer(run_dir, config["env_id"])
        agg = evaluate_cell(model, validation_eval_config(), "none", 0.0, obs_transform)
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)

    return {
        "trial_id": trial_id(params),
        **params,
        "seed": seed,
        "mean_return": agg["mean_return"],
        "mean_success_rate": agg["mean_success_rate"],
        "train_return_75pct": tracker.at_fraction(0.75),
        "train_return_final": tracker.at_fraction(1.0),
        "wall_seconds": round(time.monotonic() - start, 1),
    }


def _parse_row(raw):
    row = dict(raw)
    row["learning_rate"] = float(row["learning_rate"])
    row["ent_coef"] = float(row["ent_coef"])
    row["n_steps"] = int(row["n_steps"])
    row["n_envs"] = int(row["n_envs"])
    row["normalize_obs"] = row["normalize_obs"] in ("True", "true", True)
    row["seed"] = int(row["seed"])
    for key in ("mean_return", "mean_success_rate", "train_return_75pct",
                "train_return_final", "wall_seconds"):
        row[key] = float(row[key])
    return row


def read_rows(csv_path):
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        return []
    with open(csv_path, newline="") as f:
        return [_parse_row(raw) for raw in csv.DictReader(f)]


def _append_row(csv_path, row):
    csv_path = Path(csv_path)
    new_file = not csv_path.is_file()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ROW_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({key: row[key] for key in ROW_FIELDS})


def _run_job(base_config, out_dir, job):
    params, seed = job
    return run_trial(base_config, params, seed, out_dir)


def run_round(base_config, param_list, seeds, csv_path, workers):
    """Run every (params, seed) not already in csv_path. Returns all rows."""
    rows = read_rows(csv_path)
    done = {(r["trial_id"], r["seed"]) for r in rows}
    jobs = [(p, s) for p in param_list for s in seeds if (trial_id(p), s) not in done]
    out_dir = Path(csv_path).parent
    total = len(jobs)

    def record(row, finished):
        _append_row(csv_path, row)
        rows.append(row)
        print(f"[{finished}/{total}] {row['trial_id']} seed {row['seed']}: "
              f"return {row['mean_return']:.3f}, success {row['mean_success_rate']:.2f}, "
              f"{row['wall_seconds']}s", flush=True)

    if workers <= 1:
        for finished, job in enumerate(jobs, 1):
            record(run_trial(base_config, job[0], job[1], out_dir), finished)
    else:
        with multiprocessing.Pool(workers, maxtasksperchild=1) as pool:
            results = pool.imap_unordered(partial(_run_job, base_config, out_dir), jobs)
            for finished, row in enumerate(results, 1):
                record(row, finished)
    return rows


def _group(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["trial_id"], []).append(row)
    return groups


def _params(row):
    return {key: row[key] for key in SEARCH_SPACE}


def _rank_key(group):
    return (
        statistics.fmean(r["mean_return"] for r in group),
        statistics.fmean(r["mean_success_rate"] for r in group),
    )


def select_top(rows, k=TOP_K):
    """Params of the k best settings by mean return, ties broken by success rate."""
    ranked = sorted(_group(rows).values(), key=_rank_key, reverse=True)
    return [_params(group[0]) for group in ranked[:k]]


def summarize(rows):
    """The winning settings across every seed in rows, plus a still-improving flag.

    still_improving is None (unknown) when no row recorded training returns.
    """
    best = max(_group(rows).values(), key=_rank_key)
    mean_return, mean_success = _rank_key(best)
    gains = [r["train_return_final"] - r["train_return_75pct"] for r in best]
    gains = [g for g in gains if not math.isnan(g)]
    return {
        "winner": _params(best[0]),
        "mean_return": mean_return,
        "mean_success_rate": mean_success,
        "n_seeds": len(best),
        "still_improving": (
            statistics.fmean(gains) > STILL_IMPROVING_GAIN if gains else None
        ),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Tune PPO on C0 with clean validation.")
    parser.add_argument("--round", type=int, choices=(1, 2), required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out", default="tuning")
    parser.add_argument("--timesteps", type=int, default=None,
                        help="smoke runs only; the real search uses the YAML value")
    parser.add_argument("--samples", type=int, default=N_SAMPLES)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    base = load_config(BASE_CONFIG)
    if args.timesteps is not None:
        base["total_timesteps"] = args.timesteps

    if args.round == 1:
        run_round(base, sample_configs(args.samples), ROUND1_SEEDS, out / "round1.csv",
                  args.workers)
        return

    round1 = read_rows(out / "round1.csv")
    if not round1:
        raise FileNotFoundError(f"run round 1 first: {out / 'round1.csv'} is missing")
    top = select_top(round1)
    round2 = run_round(base, top, ROUND2_SEEDS, out / "round2.csv", args.workers)
    top_ids = {trial_id(p) for p in top}
    summary = summarize([r for r in round1 if r["trial_id"] in top_ids] + round2)
    summary["top_k"] = top
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
