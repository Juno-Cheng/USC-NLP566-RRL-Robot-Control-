"""Train every config on every training seed, in parallel, for the final multi-seed runs.

    python scripts/train_seeds.py \
        --configs configs/clean.yaml configs/gaussian_aug.yaml \
                  configs/obs_dropout_aug.yaml configs/rolldrop.yaml \
        --seeds 0 1 2 --timesteps 1000000 --results-dir results/final_1m --workers 12

Each run goes through src.train.train, so results/<dir>/<run_id>/ holds the usual
model.zip, config.yaml, manifest.json, vecnormalize.pkl and train.csv. On top:

- experiment.json: one entry per launch with the git commit, files that differ
  from it, package versions, host, arguments, seeds, and each config as loaded.
- runs.csv: one row per finished run with status, wall time and peak memory.

Every config must share the same PPO settings and training budget (only
condition, name, train_corruption and rolldrop may differ), and every config runs
on every seed. Seeds used for PPO tuning (scripts/tune_ppo.py) are refused. Runs
whose model.zip already exists are skipped, so a later launch with more seeds
trains only the new ones.
"""

import os

# One thread per run, so parallel runs do not fight over cores.
for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_thread_var, "1")

import argparse
import copy
import csv
import json
import multiprocessing
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import torch

from scripts.tune_ppo import ROUND1_SEEDS, ROUND2_SEEDS, VALIDATION_SEEDS
from src.train import load_config, make_run_id, train

try:
    import resource
except ImportError:  # Windows has no resource module; peak memory is then left blank.
    resource = None

ROOT = Path(__file__).resolve().parents[1]
TUNING_SEEDS = frozenset(ROUND1_SEEDS) | frozenset(ROUND2_SEEDS) | frozenset(VALIDATION_SEEDS)
# Settings every condition must share, with train.py's defaults for optional ones.
SHARED_FIELDS = {
    "env_id": None,
    "algo": None,
    "total_timesteps": None,
    "n_steps": None,
    "batch_size": None,
    "n_epochs": None,
    "learning_rate": None,
    "gamma": None,
    "net_arch": None,
    "ent_coef": 0.0,
    "n_envs": 1,
    "normalize_obs": False,
}
RUN_FIELDS = (
    "run_id",
    "config",
    "seed",
    "timesteps",
    "status",
    "wall_seconds",
    "peak_rss_mb",
    "finished_at",
    "error",
)
PACKAGES = ("torch", "stable-baselines3", "gymnasium", "mujoco", "numpy")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train every config on every seed.")
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--results-dir", required=True, dest="results_dir")
    parser.add_argument("--workers", type=int, default=1)
    return parser.parse_args(argv)


def check_seeds(seeds):
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"duplicate seeds in {seeds}")
    overlap = sorted(set(seeds) & TUNING_SEEDS)
    if overlap:
        raise ValueError(
            f"seeds {overlap} were used for PPO tuning; final runs must avoid {sorted(TUNING_SEEDS)}"
        )


def shared_settings(config, timesteps=None):
    settings = {key: config.get(key, default) for key, default in SHARED_FIELDS.items()}
    if timesteps is not None:
        settings["total_timesteps"] = timesteps
    return settings


def check_shared_settings(configs, timesteps=None):
    """Raise unless every config has the same PPO settings and budget."""
    (reference_path, reference), *others = configs.items()
    expected = shared_settings(reference, timesteps)
    for path, config in others:
        actual = shared_settings(config, timesteps)
        diff = {key: (expected[key], actual[key]) for key in expected if expected[key] != actual[key]}
        if diff:
            raise ValueError(f"{path} differs from {reference_path} in shared settings: {diff}")


def build_jobs(configs, seeds, timesteps, results_dir):
    """Every config x seed as a job dict. Returns (pending, finished)."""
    pending, finished = [], []
    for path, config in configs.items():
        for seed in seeds:
            run_config = copy.deepcopy(config)
            run_config["seed"] = seed
            job = {
                "config": path,
                "seed": seed,
                "run_id": make_run_id(run_config),
                "run_config": run_config,
                "timesteps": timesteps,
                "results_dir": str(results_dir),
            }
            done = (Path(results_dir) / job["run_id"] / "model.zip").is_file()
            (finished if done else pending).append(job)
    run_ids = [job["run_id"] for job in pending + finished]
    duplicates = sorted({run_id for run_id in run_ids if run_ids.count(run_id) > 1})
    if duplicates:
        raise ValueError(f"configs would write the same run folders: {duplicates}")
    return pending, finished


def run_job(job):
    """Train one (config, seed). Never raises, so one failure does not stop the rest."""
    torch.set_num_threads(1)
    start = time.monotonic()
    status, error = "ok", ""
    try:
        train(job["run_config"], timesteps=job["timesteps"], results_root=job["results_dir"])
    except Exception as exc:  # record it and let the other runs finish
        status, error = "failed", f"{type(exc).__name__}: {exc}"
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 if resource else None
    return {
        "run_id": job["run_id"],
        "config": job["config"],
        "seed": job["seed"],
        "timesteps": job["run_config"]["total_timesteps"],
        "status": status,
        "wall_seconds": round(time.monotonic() - start, 1),
        "peak_rss_mb": round(peak_mb, 1) if peak_mb is not None else "",
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "error": error,
    }


def git_state(repo_root=ROOT):
    """Commit plus files whose content differs from it (diff, not stat, so
    line-ending-only stat noise is ignored). None when git is unavailable."""
    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=repo_root, capture_output=True, text=True, check=True
        ).stdout

    try:
        commit = git("rev-parse", "HEAD").strip()
        changed = git("diff", "--name-only", "HEAD").split()
        untracked = git("ls-files", "--others", "--exclude-standard").split()
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_changed_files": None, "git_untracked_files": None}
    return {"git_commit": commit, "git_changed_files": changed, "git_untracked_files": untracked}


def package_versions():
    return {package: metadata.version(package) for package in PACKAGES}


def record_launch(results_dir, entry):
    """Append one launch entry to results_dir/experiment.json."""
    path = Path(results_dir) / "experiment.json"
    record = json.loads(path.read_text()) if path.is_file() else {"launches": []}
    record["launches"].append(entry)
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path


def append_run_row(results_dir, row):
    path = Path(results_dir) / "runs.csv"
    new_file = not path.is_file()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def main(argv=None):
    args = parse_args(argv)
    check_seeds(args.seeds)
    configs = {path: load_config(path) for path in args.configs}
    check_shared_settings(configs, args.timesteps)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    pending, finished = build_jobs(configs, args.seeds, args.timesteps, results_dir)

    record_launch(
        results_dir,
        {
            "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "argv": sys.argv if argv is None else list(argv),
            **git_state(),
            "seeds": args.seeds,
            "timesteps": args.timesteps,
            "workers": args.workers,
            "configs": configs,
            "pending_runs": [job["run_id"] for job in pending],
            "skipped_finished_runs": [job["run_id"] for job in finished],
            "versions": package_versions(),
            "python": platform.python_version(),
            "host": {"platform": platform.platform(), "cpu_count": os.cpu_count()},
        },
    )
    print(f"{len(pending)} runs to train, {len(finished)} already finished")

    failures = 0
    if args.workers <= 1:
        rows = (run_job(job) for job in pending)
        pool = None
    else:
        pool = multiprocessing.Pool(args.workers, maxtasksperchild=1)
        rows = pool.imap_unordered(run_job, pending)
    try:
        for done, row in enumerate(rows, start=1):
            append_run_row(results_dir, row)
            failures += row["status"] != "ok"
            print(f"[{done}/{len(pending)}] {row['run_id']}: {row['status']} "
                  f"in {row['wall_seconds']}s, peak {row['peak_rss_mb']} MB {row['error']}")
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    if failures:
        raise SystemExit(f"{failures} run(s) failed; see {results_dir / 'runs.csv'}")


if __name__ == "__main__":
    main()
