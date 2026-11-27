import csv
from pathlib import Path

import pytest

from scripts import tune_ppo
from scripts.tune_ppo import (
    REFERENCE,
    RESERVED_SEEDS,
    ROUND1_SEEDS,
    ROUND2_SEEDS,
    SEARCH_SPACE,
    VALIDATION_SEEDS,
    run_round,
    run_trial,
    sample_configs,
    select_top,
    summarize,
    trial_id,
)
from src.train import load_config

ROOT = Path(__file__).resolve().parents[1]


def base_config():
    return load_config(ROOT / "configs" / "clean.yaml")


def test_tuning_seeds_never_touch_final_seeds():
    tuning = set(ROUND1_SEEDS) | set(ROUND2_SEEDS) | set(VALIDATION_SEEDS)
    assert not tuning & RESERVED_SEEDS
    assert set(load_config(ROOT / "configs" / "eval.yaml")["seeds"]) <= RESERVED_SEEDS


def test_sample_configs_reference_first_and_distinct():
    configs = sample_configs()
    assert len(configs) == 25
    assert configs[0] == REFERENCE
    assert len({trial_id(c) for c in configs}) == 25
    for c in configs:
        assert set(c) == set(SEARCH_SPACE)
        assert all(c[k] in SEARCH_SPACE[k] for k in c)
    assert sample_configs() == configs


@pytest.fixture
def mocked_trial(monkeypatch, tmp_path):
    """Replace training and evaluation with recorders; no real PPO runs."""
    calls = {"train": [], "eval": []}

    def fake_train(config, timesteps=None, n_steps=None, results_root=None, callback=None):
        calls["train"].append(config)
        run_dir = Path(results_root) / f"{config['condition']}_{config['name']}_seed{config['seed']}"
        run_dir.mkdir(parents=True)
        (run_dir / "model.zip").write_bytes(b"zip")
        return run_dir

    def fake_eval(model, eval_config, corruption_type, intensity, obs_transform=None):
        calls["eval"].append((corruption_type, intensity, list(eval_config["seeds"])))
        return {"mean_return": -5.0, "std_across_seeds": 0.1, "mean_success_rate": 0.5}

    monkeypatch.setattr(tune_ppo, "train", fake_train)
    monkeypatch.setattr(tune_ppo, "evaluate_cell", fake_eval)
    monkeypatch.setattr(tune_ppo, "load_model", lambda path: object())
    monkeypatch.setattr(tune_ppo, "load_obs_normalizer", lambda run_dir, env_id: None)
    return calls


def test_validation_is_clean_only(mocked_trial, tmp_path):
    run_trial(base_config(), REFERENCE, 100, tmp_path)
    assert mocked_trial["eval"] == [("none", 0.0, [1000, 1001, 1002])]


def test_run_trial_uses_c0_and_given_seed(mocked_trial, tmp_path):
    params = {"learning_rate": 1e-3, "n_steps": 512, "ent_coef": 0.01,
              "n_envs": 4, "normalize_obs": True}
    row = run_trial(base_config(), params, 101, tmp_path)
    (config,) = mocked_trial["train"]
    assert config["condition"] == "C0"
    assert config["train_corruption"]["type"] == "none"
    assert config["seed"] == 101
    assert all(config[k] == v for k, v in params.items())
    assert row["seed"] == 101
    assert row["mean_return"] == -5.0
    assert not any((tmp_path / "runs").iterdir())


def test_run_round_skips_trials_already_in_csv(monkeypatch, tmp_path):
    params = sample_configs(n=1)
    csv_path = tmp_path / "round1.csv"
    done = {"trial_id": trial_id(params[0]), **params[0], "seed": 100,
            "mean_return": -6.0, "mean_success_rate": 0.2, "train_return_75pct": -7.0,
            "train_return_final": -6.5, "wall_seconds": 1.0}
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=tune_ppo.ROW_FIELDS)
        writer.writeheader()
        writer.writerow(done)

    calls = []

    def fake_run_trial(base, p, seed, out_dir):
        calls.append((trial_id(p), seed))
        return {**done, "trial_id": trial_id(p), **p, "seed": seed}

    monkeypatch.setattr(tune_ppo, "run_trial", fake_run_trial)
    rows = run_round(base_config(), params, (100,), csv_path, workers=1)
    assert calls == [(trial_id(params[1]), 100)]
    assert len(rows) == 2
    with open(csv_path, newline="") as f:
        assert len(list(csv.DictReader(f))) == 2


PARAMS = dict(zip("abcd", sample_configs(n=3)))


def row(key, ret, success, r75=-7.0, final=-7.0):
    params = PARAMS[key]
    return {"trial_id": trial_id(params), **params, "seed": 100, "mean_return": ret,
            "mean_success_rate": success, "train_return_75pct": r75,
            "train_return_final": final}


def test_select_top_ranks_by_mean_return_then_success():
    rows = [row("a", -5.0, 0.1), row("a", -7.0, 0.1),   # mean -6.0
            row("b", -6.0, 0.4), row("b", -6.0, 0.4),   # mean -6.0, better success
            row("c", -4.0, 0.0), row("c", -4.0, 0.0),   # mean -4.0
            row("d", -9.0, 0.9)]
    top = select_top(rows, k=3)
    assert top == [PARAMS["c"], PARAMS["b"], PARAMS["a"]]


@pytest.mark.parametrize("gain,flag", [(0.5, True), (0.1, False)])
def test_summarize_flags_still_improving(gain, flag):
    rows = [row("a", -4.0, 0.5, r75=-5.0, final=-5.0 + gain),
            row("b", -8.0, 0.1)]
    summary = summarize(rows)
    assert summary["winner"] == PARAMS["a"]
    assert summary["mean_return"] == -4.0
    assert summary["n_seeds"] == 1
    assert summary["still_improving"] is flag


def test_summarize_reports_unknown_without_training_returns():
    nan = float("nan")
    summary = summarize([row("a", -4.0, 0.5, r75=nan, final=nan)])
    assert summary["still_improving"] is None
