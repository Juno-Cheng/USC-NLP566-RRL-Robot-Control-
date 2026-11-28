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
    evaluate_cell,
    evaluate_run,
    final_distance,
    is_seen,
    load_obs_normalizer,
    parse_args,
    run_episode,
    success_distances,
    success_field,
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


def test_success_field_names():
    assert [success_field(d) for d in (0.05, 0.08, 0.10)] == [
        "success_rate_5cm",
        "success_rate_8cm",
        "success_rate_10cm",
    ]


def test_success_distances_default_to_single_cutoff():
    assert success_distances(EVAL_ONE_CELL) == [0.05]
    assert success_distances({**EVAL_ONE_CELL, "success_distances": [0.05, 0.1]}) == [0.05, 0.1]


def test_run_episode_returns_final_distance():
    env = gymnasium.make("Reacher-v5")
    try:
        ret, ok, distance = run_episode(RecordingModel(), env, seed=0, deterministic=True,
                                        success_distance=0.05)
    finally:
        env.close()
    assert math.isfinite(ret) and distance > 0
    assert ok == (distance < 0.05)


def test_evaluate_cell_without_cutoff_list_keeps_tuning_fields():
    """tune_ppo.py passes a config without success_distances."""
    agg = evaluate_cell(RecordingModel(), {**EVAL_ONE_CELL, "seeds": [0, 1]}, "none", 0.0)
    assert {"mean_return", "std_across_seeds", "mean_success_rate"} <= set(agg)
    assert agg["success_rate_5cm"] == pytest.approx(agg["mean_success_rate"])
    assert agg["mean_final_distance"] > 0


def test_evaluate_run_reports_distance_noise_std_and_cutoffs(tmp_path):
    run_dir = normalized_run(tmp_path)
    eval_config = {
        **EVAL_ONE_CELL,
        "episodes": 2,
        "success_distances": [0.05, 0.08, 0.10],
        "corruptions": [
            {"id": "clean", "type": "none", "intensities": [0.0]},
            {"id": "dropout", "type": "dropout", "intensities": [0.2]},
            {"id": "uniform", "type": "uniform", "intensities": [math.sqrt(3) * 0.1]},
        ],
    }
    rows = evaluate_run(run_dir, eval_config)
    by_id = {row["corruption_id"]: row for row in rows}
    assert by_id["uniform"]["noise_std"] == pytest.approx(0.1)
    assert by_id["dropout"]["noise_std"] is None
    for row in rows:
        assert row["mean_final_distance"] > 0
        assert row["success_rate_5cm"] == pytest.approx(row["mean_success_rate"])
        assert row["success_rate_5cm"] <= row["success_rate_8cm"] <= row["success_rate_10cm"]

    path = run_dir / "eval.csv"
    write_eval_csv(path, rows)
    with open(path, newline="") as f:
        header = next(csv.reader(f))
    assert header == list(CSV_FIELDS) + [
        "noise_std",
        "mean_final_distance",
        "success_rate_5cm",
        "success_rate_8cm",
        "success_rate_10cm",
    ]


class ConstantActionModel(RecordingModel):
    def __init__(self, action):
        super().__init__()
        self.action = np.asarray(action, dtype=np.float32)

    def predict(self, obs, deterministic=True):
        self.seen.append(np.array(obs))
        return self.action, None


def test_every_model_sees_the_same_test_episodes_and_noise():
    """Different policies move the arm differently, but each episode must start
    from the same state with the same noise draw for every model."""
    eval_config = {**EVAL_ONE_CELL, "episodes": 3, "seeds": [2000, 2001]}
    models = [ConstantActionModel([0.0, 0.0]), ConstantActionModel([1.0, -1.0])]
    for model in models:
        evaluate_cell(model, eval_config, "gaussian", 0.1)
    first_obs = [np.array(model.seen[::50]) for model in models]  # Reacher episodes are 50 steps
    assert len(first_obs[0]) == 6
    assert np.array_equal(first_obs[0], first_obs[1])
    assert not np.array_equal(np.array(models[0].seen), np.array(models[1].seen))
