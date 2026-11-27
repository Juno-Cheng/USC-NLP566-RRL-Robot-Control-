# Chelroy & Juno
"""Train one Reacher-v5 PPO run from a YAML config.

This file is the only training entry point. C0-C3 all go through here.
The YAML picks the condition. This file does not evaluate. It does write a
training curve (return, final distance, success) beside the checkpoint.

    config.yaml --> make_vec_env --> make_model --> PPO.learn --> results/<run_id>/

    make_vec_env runs n_envs copies of make_env (corruption seed = seed + i),
    then VecNormalize on observations when normalize_obs is true.

    C0 / C3: wrap_env is a no-op (train_corruption.type is none)
    C1 / C2: wrap_env from src/corruptions.py corrupts observations
    C0 / C1 / C2: default PPO MlpPolicy
    C3: custom policy from src/rolldrop.py when rolldrop.dropout_p > 0

CLI (called by scripts/run_all.sh):

    python src/train.py --config configs/clean.yaml
    python src/train.py --config configs/clean.yaml --timesteps 10000 --n-steps 256
    python src/train.py --config configs/clean.yaml --timesteps 1000000 --results-dir results/C0_1m

--timesteps and --n-steps override the YAML for smoke/pilot runs only.
--results-dir changes where the run folder is written (default ./results).

Writes results/<run_id>/:

- model.zip: SB3 checkpoint, loaded later by evaluate.py
- config.yaml: copy of the config actually used (including CLI overrides)
- manifest.json: seed, package versions, git commit, run_id
- vecnormalize.pkl: observation normalization stats, only when normalize_obs
  is true. evaluate.py applies them frozen.
- train.csv: at each rollout end, the rolling window of finished episodes
  (return, final fingertip distance, success rate)
- train_curves.png: those three series against timesteps

Optional config fields (defaults reproduce the original single-env setup):
n_envs (1), ent_coef (0.0), normalize_obs (false).

run_id: {condition}_{name}_seed{seed}, e.g. C0_clean_seed0.
sweep_rolldrop.py should add _p{value} so C3 sweep runs do not overwrite.

Fill order: load_config and make_env (C0), then make_model + PPO.learn +
write_outputs, then C1/C2 via wrap_env, then C3 once rolldrop.py exposes a
policy with dropout on during rollouts and off during updates.
"""

import argparse
import csv
import json
import statistics
import subprocess
from importlib import metadata
from pathlib import Path

import gymnasium
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.corruptions import wrap_env
from src.rolldrop import RollDropPolicy

NORMALIZER_FILE = "vecnormalize.pkl"
TRAIN_CURVE_FILE = "train.csv"
TRAIN_CURVE_PLOT = "train_curves.png"
# Same cutoff as configs/eval.yaml and docs/SPEC.md.
SUCCESS_DISTANCE = 0.05
TRAIN_CURVE_FIELDS = (
    "timesteps",
    "mean_return",
    "mean_final_distance",
    "success_rate",
)


def parse_args(argv=None):
    """Parse CLI args.

    Input: argv list, or None to use sys.argv.
    Output: namespace with config (path), timesteps (int or None),
    n_steps (int or None), results_dir (path or None).
    """
    parser = argparse.ArgumentParser(description="Train one condition from a config.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--n-steps", type=int, default=None, dest="n_steps")
    parser.add_argument("--results-dir", default=None, dest="results_dir")
    return parser.parse_args(argv)


def load_config(path):
    """Load one train YAML into a dict.

    Input: path to clean.yaml, gaussian_aug.yaml, obs_dropout_aug.yaml,
    or rolldrop.yaml.
    Output: dict with condition, name, env_id, algo, seed, PPO fields,
    train_corruption, rolldrop.
"""
      
    try:
        with open(path) as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Config file not found: {path}")
    except yaml.YAMLError as e:
        raise yaml.YAMLError(f"Error loading config file: {path}") from e


def make_run_id(config):
    """Build the results folder name for this run.
    Input: config dict.
    Output: string, e.g. C0_clean_seed0.
    """
    return f"{config['condition']}_{config['name']}_seed{config['seed']}"


def make_env(config, index=0):
    """Build Reacher-v5 model and apply train_corruption.

    Input: config dict.
    Output: Gymnasium env. C0/C3 get the plain env. C1/C2 get wrap_env.
    index: which parallel copy this is. Its corruption seed is seed + index,
    so parallel copies never share a noise stream.

    wrap_env(env, type, intensity, seed) lives in src/corruptions.py.
    It returns env unchanged when type is none or intensity is 0.
    """
    env = gymnasium.make(config["env_id"]) # "Makes" the robot environment specifically for "Reacher-v5 (config['env_id'])"
    corr = config["train_corruption"] # "corruption" is a dictionary with two keys: "type" and "intensity"

    # C1/C2: wrap so every later reset/step observation is corrupted.
    # C0/C3: type is none, so wrap_env returns this env unchanged.

    # Creates a ObservationWrapper class that will be passed to the PPO model as the environment
    return wrap_env(env, corr["type"], corr["intensity"], config["seed"] + index)


def make_vec_env(config):
    """Build the vectorized training env.

    n_envs copies of make_env in a DummyVecEnv. Corruption happens inside
    each copy, before VecNormalize, like a noisy sensor feeding a policy that
    rescales its inputs. Rewards are never normalized.
    """
    n_envs = config.get("n_envs", 1)
    # Monitor records episode returns for SB3's logs and callbacks. SB3 adds it
    # itself for a single env, but not for an env that is already vectorized.
    env = DummyVecEnv([
        lambda i=i: Monitor(make_env(config, i), info_keywords=("reward_dist",))
        for i in range(n_envs)
    ])
    if config.get("normalize_obs", False):
        env = VecNormalize(env, norm_obs=True, norm_reward=False)
    return env


def make_model(env, config):
    """Build a PPO model on env.

    Input: env from make_env, config dict.
    Output: stable_baselines3.PPO.

    Shared across C0-C3: n_steps, batch_size, n_epochs, learning_rate,
    gamma, net_arch, seed, ent_coef (default 0.0). algo must be ppo.

    C3: RollDropPolicy from src/rolldrop.py when dropout_p > 0.
    Dropout runs in policy.forward (rollouts) and not in evaluate_actions (updates).
    """
    if config["algo"] != "ppo":
        raise ValueError(f"unsupported algo {config['algo']!r}, expected 'ppo'")
    dropout_p = config["rolldrop"]["dropout_p"]
    policy_kwargs = {"net_arch": config["net_arch"]}
    policy = "MlpPolicy"
    if dropout_p > 0:
        policy = RollDropPolicy
        policy_kwargs["dropout_p"] = dropout_p
    return PPO(
        policy,
        env,
        n_steps=config["n_steps"],
        batch_size=config["batch_size"],
        n_epochs=config["n_epochs"],
        learning_rate=config["learning_rate"],
        gamma=config["gamma"],
        ent_coef=config.get("ent_coef", 0.0),
        policy_kwargs=policy_kwargs,
        seed=config["seed"],
        tensorboard_log=None,
    )


def training_curve_row(episodes, timesteps):
    """One curve point from a window of finished episodes.

    Distance is -reward_dist, matching evaluate.final_distance. An episode
    counts as a success when that distance is under SUCCESS_DISTANCE.
    """
    distances = [-float(episode["reward_dist"]) for episode in episodes]
    return {
        "timesteps": timesteps,
        "mean_return": statistics.fmean(float(episode["r"]) for episode in episodes),
        "mean_final_distance": statistics.fmean(distances),
        "success_rate": sum(distance < SUCCESS_DISTANCE for distance in distances) / len(distances),
    }


class TrainCurveCallback(BaseCallback):
    """Appends a rolling training-curve row at the end of each rollout."""

    def __init__(self, log_path):
        super().__init__()
        self.log_path = Path(log_path)
        self.rows = []
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "w", newline="") as log_file:
            csv.DictWriter(log_file, TRAIN_CURVE_FIELDS).writeheader()

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        buffer = self.model.ep_info_buffer
        if not buffer:
            return
        row = training_curve_row(buffer, self.num_timesteps)
        self.rows.append(row)
        with open(self.log_path, "a", newline="") as log_file:
            writer = csv.DictWriter(log_file, TRAIN_CURVE_FIELDS)
            writer.writerow(row)


def plot_train_curves(rows, out_path):
    """Save return, final distance, and success against timesteps."""
    if not rows:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [row["timesteps"] for row in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    series = (
        ("mean_return", "mean return"),
        ("mean_final_distance", "mean final distance"),
        ("success_rate", "success rate"),
    )
    for ax, (key, label) in zip(axes, series):
        ax.plot(steps, [row[key] for row in rows])
        ax.set_xlabel("timesteps")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _with_curve_callback(curve, extra):
    """The curve logger, plus any caller callback (for example tuning)."""
    if extra is None:
        return curve
    return CallbackList([curve, extra])


def write_outputs(run_dir, model, config):
    """Save model.zip, config.yaml, and manifest.json under run_dir.

    Input: results/<run_id> path, trained model, config dict (already
    with CLI overrides applied).
    Output: None. Creates the directory if needed.

    manifest.json should include condition, name, seed, run_id,
    gymnasium/stable_baselines3/torch versions, and git commit if available.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    model.save(run_dir / "model.zip")
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    manifest = {
        "run_id": run_dir.name,
        "condition": config["condition"],
        "name": config["name"],
        "seed": config["seed"],
        "versions": {
            package: metadata.version(package)
            for package in ("gymnasium", "stable-baselines3", "torch")
        },
    }
    with open(run_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    normalizer_path = run_dir / NORMALIZER_FILE
    if config.get("normalize_obs", False):
        model.get_vec_normalize_env().save(str(normalizer_path))
    else:
        # A rerun of the same run_id without normalization must not leave old stats.
        normalizer_path.unlink(missing_ok=True)


def train(config, timesteps=None, n_steps=None, results_root=None, callback=None):
    """Run one full training job.

    Input: config dict, optional CLI overrides, optional results_root
    (default ./results) and SB3 callback passed to model.learn.
    Output: Path to results/<run_id>/.

    Apply overrides, then make_env, make_model, model.learn, write_outputs.
    Do not call evaluate.py from here.
    """
    # Apply overrides, then make_env, make_model, model.learn, write_outputs.
    if timesteps is not None:
        config["total_timesteps"] = timesteps
    if n_steps is not None:
        config["n_steps"] = n_steps

    # Folder for this run, e.g. results/C0_clean_seed0.
    root = Path(results_root) if results_root is not None else Path.cwd() / "results"
    run_dir = root / make_run_id(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    curve = TrainCurveCallback(run_dir / TRAIN_CURVE_FILE)

    # Build Reacher-v5. and add corruption to the observations as a setting in the model.
    env = make_vec_env(config)

    # PPO trainer + network. Same constructor for C0-C2.
    try:
        # PPO trainer + network. Same constructor for C0-C2.
        model = make_model(env, config)
        model.learn(
            total_timesteps=config["total_timesteps"],
            callback=_with_curve_callback(curve, callback),
        )
        write_outputs(run_dir, model, config)
        plot_train_curves(curve.rows, run_dir / TRAIN_CURVE_PLOT)
    finally:
        env.close()
    return run_dir


def main(argv=None):
    args = parse_args(argv)
    config = load_config(args.config)
    run_dir = train(
        config,
        timesteps=args.timesteps,
        n_steps=args.n_steps,
        results_root=args.results_dir,
    )
    print(f"saved {run_dir}")


if __name__ == "__main__":
    main()
