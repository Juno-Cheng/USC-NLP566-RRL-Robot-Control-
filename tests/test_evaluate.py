import csv
import math
from pathlib import Path

import gymnasium
import numpy as np
import pytest
import yaml

from src.evaluate import (
    CSV_FIELDS,
    discover_runs,
    evaluate_run,
    final_distance,
    is_seen,
    load_obs_normalizer,
    parse_args,
    run_episode,
    write_eval_csv,
)
from src.train import train

ROOT = Path(__file__).resolve().parents[1]


def normalized_run(tmp_path):
    """Tiny C0 run trained with normalize_obs, so vecnormalize.pkl exists."""
    config = yaml.safe_load((ROOT / "configs" / "clean.yaml").read_text())
    config["normalize_obs"] = True
    return train(config, timesteps=256, n_steps=64, results_root=tmp_path)


def test_load_obs_normalizer_returns_none_without_stats(tmp_path):
    assert load_obs_normalizer(tmp_path, "Reacher-v5") is None


def test_load_obs_normalizer_normalizes(tmp_path):
    run_dir = normalized_run(tmp_path)
    transform = load_obs_normalizer(run_dir, "Reacher-v5")
    rms = transform.__self__.obs_rms
    env = gymnasium.make("Reacher-v5")
    obs, _ = env.reset(seed=0)
    env.close()
    expected = np.clip((obs - rms.mean) / np.sqrt(rms.var + 1e-8), -10, 10)
    assert np.allclose(transform(obs), expected)
    assert not np.allclose(transform(obs), obs)


def test_obs_normalizer_is_frozen(tmp_path):
    run_dir = normalized_run(tmp_path)
    transform = load_obs_normalizer(run_dir, "Reacher-v5")
    rms = transform.__self__.obs_rms
    mean, var = rms.mean.copy(), rms.var.copy()
    obs = np.ones(10, dtype=np.float32)
    for _ in range(100):
        transform(obs * 50)
    assert np.array_equal(rms.mean, mean)
    assert np.array_equal(rms.var, var)


class RecordingModel:
    def __init__(self):
        self.seen = []

    def predict(self, obs, deterministic=True):
        self.seen.append(np.array(obs))
        return np.zeros(2, dtype=np.float32), None


def test_run_episode_applies_obs_transform():
    model = RecordingModel()
    env = gymnasium.make("Reacher-v5")
    try:
        run_episode(model, env, seed=0, deterministic=True, success_distance=0.05,
                    obs_transform=lambda o: o * 0)
    finally:
        env.close()
    assert model.seen
    assert all(not obs.any() for obs in model.seen)


def test_evaluate_run_end_to_end_with_normalization(tmp_path):
    run_dir = normalized_run(tmp_path)
    eval_config = {
        "env_id": "Reacher-v5",
        "episodes": 1,
        "seeds": [0],
        "deterministic": True,
        "success_distance": 0.05,
        "corruptions": [{"id": "uniform", "type": "uniform", "intensities": [0.0, 0.1]}],
    }
    rows = evaluate_run(run_dir, eval_config)
    assert len(rows) == 2
    assert all(math.isfinite(row["mean_return"]) for row in rows)


def test_parse_args():
    args = parse_args(["--eval-config", "configs/eval.yaml", "--results-dir", "results"])
    assert args.eval_config == "configs/eval.yaml"
    assert args.results_dir == "results"


def test_final_distance_from_reward_dist():
    assert final_distance({"reward_dist": -0.04}) == pytest.approx(0.04)


def test_final_distance_requires_reward_dist():
    with pytest.raises(KeyError):
        final_distance({})


@pytest.mark.parametrize(
    "condition,corruption_id,intensity,expected",
    [
        ("C0", "clean", 0.0, True),
        ("C0", "gaussian", 0.0, True),
        ("C0", "gaussian", 0.1, False),
        ("C1", "gaussian", 0.1, True),
        ("C1", "dropout", 0.2, False),
        ("C2", "dropout", 0.2, True),
        ("C2", "uniform", 0.1, False),
        ("C3", "clean", 0.0, True),
        ("C3", "uniform", 0.1, False),
    ],
)
def test_is_seen_matches_spec(condition, corruption_id, intensity, expected):
    assert is_seen(condition, corruption_id, intensity) is expected


def test_discover_runs_and_write_csv(tmp_path):
    run_dir = tmp_path / "C0_clean_seed0"
    run_dir.mkdir()
    (run_dir / "model.zip").write_bytes(b"zip")
    assert discover_runs(tmp_path) == [run_dir]

    rows = [
        {
            "run_id": "C0_clean_seed0",
            "condition": "C0",
            "name": "clean",
            "corruption_id": "clean",
            "corruption_type": "none",
            "intensity": 0.0,
            "seen": True,
            "mean_return": -1.0,
            "std_across_seeds": 0.1,
            "mean_success_rate": 0.5,
        }
    ]
    path = run_dir / "eval.csv"
    write_eval_csv(path, rows)
    with open(path, newline="") as f:
        loaded = list(csv.DictReader(f))
    assert list(loaded[0].keys()) == list(CSV_FIELDS)
    assert loaded[0]["condition"] == "C0"


EVAL_ONE_CELL = {
    "env_id": "Reacher-v5",
    "episodes": 1,
    "seeds": [0],
    "deterministic": True,
    "success_distance": 0.05,
    "corruptions": [{"id": "clean", "type": "none", "intensities": [0.0]}],
}


def test_evaluate_run_rejects_missing_normalizer(tmp_path):
    run_dir = normalized_run(tmp_path)
    (run_dir / "vecnormalize.pkl").unlink()
    with pytest.raises(ValueError, match="normalize_obs"):
        evaluate_run(run_dir, EVAL_ONE_CELL)


def test_evaluate_run_rejects_unexpected_normalizer(tmp_path):
    stats = (normalized_run(tmp_path / "a") / "vecnormalize.pkl").read_bytes()
    config = yaml.safe_load((ROOT / "configs" / "clean.yaml").read_text())
    config["normalize_obs"] = False
    run_dir = train(config, timesteps=256, n_steps=64, results_root=tmp_path / "b")
    (run_dir / "vecnormalize.pkl").write_bytes(stats)
    with pytest.raises(ValueError, match="normalize_obs"):
        evaluate_run(run_dir, EVAL_ONE_CELL)
