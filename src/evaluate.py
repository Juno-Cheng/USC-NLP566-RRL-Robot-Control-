# Seung Hwan Jung
"""Evaluate each trained run under configs/eval.yaml corruptions.

    results/<run_id>/model.zip  --evaluate.py-->  results/<run_id>/eval.csv

Success uses info["reward_dist"] (minus true distance), not the observation.
If the run saved vecnormalize.pkl (normalize_obs), its stats are applied
frozen to every observation after corruption, matching training.
Seed-level returns go through compute_metrics, then aggregate_seeds.

Every model sees the same test episodes and the same noise: env reset seeds
and the corruption seed depend only on the eval seed and episode index, and
Reacher episodes have a fixed length, so the noise stream lines up across runs.

Columns after CSV_FIELDS (added, existing ones unchanged): noise_std (std of the
additive noise, empty for none/dropout), mean_final_distance, and one
success_rate_<n>cm per cutoff in the optional success_distances list
(default: just success_distance).

CLI (called by scripts/run_all.sh):

    python src/evaluate.py --eval-config configs/eval.yaml --results-dir results
    python src/evaluate.py --eval-config configs/eval_final.yaml --results-dir results/final_1m
"""

import argparse
import csv
import statistics
from pathlib import Path

import gymnasium
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.corruptions import noise_std, wrap_env
from src.metrics import aggregate_seeds, compute_metrics, compute_success
from src.rolldrop import RollDropPolicy
from src.train import NORMALIZER_FILE

SEEN_BY_CONDITION = {
    "C0": {"clean"},
    "C1": {"clean", "gaussian"},
    "C2": {"clean", "dropout"},
    "C3": {"clean"},
}

CSV_FIELDS = (
    "run_id",
    "condition",
    "name",
    "corruption_id",
    "corruption_type",
    "intensity",
    "seen",
    "mean_return",
    "std_across_seeds",
    "mean_success_rate",
)


def success_distances(eval_config):
    """Success cutoffs to report, defaulting to the single success_distance."""
    return list(eval_config.get("success_distances", [eval_config["success_distance"]]))


def success_field(distance):
    """Column name for one cutoff, e.g. 0.08 -> success_rate_8cm."""
    return f"success_rate_{round(distance * 100)}cm"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate trained runs under corruptions.")
    parser.add_argument("--eval-config", required=True)
    parser.add_argument("--results-dir", required=True)
    return parser.parse_args(argv)


def load_eval_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def discover_runs(results_dir):
    results_dir = Path(results_dir)
    if not results_dir.is_dir():
        return []
    return sorted(
        path.parent
        for path in results_dir.glob("*/model.zip")
    )


def is_seen(condition, corruption_id, intensity):
    """Spec A3: intensity 0 is identity. Unseen is any other type with intensity > 0."""
    if intensity == 0 or corruption_id == "clean":
        return True
    return corruption_id in SEEN_BY_CONDITION.get(condition, {"clean"})


def final_distance(info):
    """True fingertip-to-target distance from the simulator, not the corrupted obs."""
    if "reward_dist" not in info:
        raise KeyError("info is missing reward_dist")
    return float(-info["reward_dist"])


def load_model(model_path):
    # Importing RollDropPolicy above lets PPO.load reconstruct C3.
    return PPO.load(str(model_path), device="cpu")


def load_obs_normalizer(run_dir, env_id):
    """Frozen observation normalizer for a run, or None if it has no stats.

    Returns VecNormalize.normalize_obs with training off, so evaluation
    never updates the running mean/variance.
    """
    path = Path(run_dir) / NORMALIZER_FILE
    if not path.is_file():
        return None
    venv = DummyVecEnv([lambda: gymnasium.make(env_id)])
    normalizer = VecNormalize.load(str(path), venv)
    venv.close()  # only the stats are needed from here on
    normalizer.training = False
    normalizer.norm_reward = False
    return normalizer.normalize_obs


def run_episode(model, env, seed, deterministic, success_distance, obs_transform=None):
    """Returns (episode return, success at success_distance, final distance)."""
    obs, info = env.reset(seed=seed)
    episode_return = 0.0
    terminated = False
    truncated = False
    while not (terminated or truncated):
        policy_obs = obs if obs_transform is None else obs_transform(obs)
        action, _ = model.predict(policy_obs, deterministic=deterministic)
        obs, reward, terminated, truncated, info = env.step(action)
        episode_return += float(reward)
    distance = final_distance(info)
    return episode_return, compute_success(distance, success_distance), distance


def evaluate_cell(model, eval_config, corruption_type, intensity, obs_transform=None):
    """One (type, intensity) across eval seeds.

    Returns the aggregate_seeds dict plus mean_final_distance and one
    success_rate_<n>cm entry per cutoff in success_distances(eval_config).
    """
    cutoffs = success_distances(eval_config)
    seed_returns = []
    seed_success_rates = []
    seed_distances = []
    seed_cutoff_rates = {cutoff: [] for cutoff in cutoffs}
    for seed in eval_config["seeds"]:
        env = wrap_env(
            gymnasium.make(eval_config["env_id"]),
            corruption_type,
            intensity,
            seed,
        )
        try:
            episode_returns = []
            success_flags = []
            distances = []
            for episode in range(eval_config["episodes"]):
                ret, ok, distance = run_episode(
                    model,
                    env,
                    seed=seed * 1000 + episode,
                    deterministic=eval_config["deterministic"],
                    success_distance=eval_config["success_distance"],
                    obs_transform=obs_transform,
                )
                episode_returns.append(ret)
                success_flags.append(ok)
                distances.append(distance)
            metrics = compute_metrics(episode_returns, success_flags)
            seed_returns.append(metrics["average_return"])
            seed_success_rates.append(metrics["success_rate"])
            seed_distances.append(statistics.fmean(distances))
            for cutoff in cutoffs:
                seed_cutoff_rates[cutoff].append(
                    statistics.fmean(compute_success(d, cutoff) for d in distances)
                )
        finally:
            env.close()
    agg = aggregate_seeds(seed_returns, seed_success_rates)
    agg["mean_final_distance"] = statistics.fmean(seed_distances)
    for cutoff in cutoffs:
        agg[success_field(cutoff)] = statistics.fmean(seed_cutoff_rates[cutoff])
    return agg


def evaluate_run(run_dir, eval_config):
    run_dir = Path(run_dir)
    with open(run_dir / "config.yaml") as f:
        train_config = yaml.safe_load(f)
    model = load_model(run_dir / "model.zip")
    obs_transform = load_obs_normalizer(run_dir, eval_config["env_id"])
    expects_stats = bool(train_config.get("normalize_obs", False))
    if expects_stats != (obs_transform is not None):
        raise ValueError(
            f"{run_dir}: config.yaml has normalize_obs={expects_stats} but "
            f"{NORMALIZER_FILE} is {'missing' if expects_stats else 'present'}; "
            "evaluating would use the wrong observations"
        )
    rows = []
    for corruption in eval_config["corruptions"]:
        for intensity in corruption["intensities"]:
            agg = evaluate_cell(
                model, eval_config, corruption["type"], intensity, obs_transform
            )
            rows.append(
                {
                    "run_id": run_dir.name,
                    "condition": train_config["condition"],
                    "name": train_config["name"],
                    "corruption_id": corruption["id"],
                    "corruption_type": corruption["type"],
                    "intensity": float(intensity),
                    "seen": is_seen(
                        train_config["condition"],
                        corruption["id"],
                        float(intensity),
                    ),
                    "mean_return": agg["mean_return"],
                    "std_across_seeds": agg["std_across_seeds"],
                    "mean_success_rate": agg["mean_success_rate"],
                    "noise_std": noise_std(corruption["type"], intensity),
                    "mean_final_distance": agg["mean_final_distance"],
                    **{
                        success_field(cutoff): agg[success_field(cutoff)]
                        for cutoff in success_distances(eval_config)
                    },
                }
            )
    return rows


def write_eval_csv(path, rows):
    """Write rows with CSV_FIELDS first, then any extra keys in row order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(CSV_FIELDS)
    if rows:
        fieldnames += [key for key in rows[0] if key not in CSV_FIELDS]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    args = parse_args(argv)
    eval_config = load_eval_config(args.eval_config)
    runs = discover_runs(args.results_dir)
    if not runs:
        raise FileNotFoundError(f"no model.zip under {args.results_dir}")
    for run_dir in runs:
        rows = evaluate_run(run_dir, eval_config)
        out = run_dir / "eval.csv"
        write_eval_csv(out, rows)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
