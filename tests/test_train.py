import csv
import json
from pathlib import Path
from unittest.mock import MagicMock

import gymnasium
import numpy as np
import pytest
import yaml
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import VecNormalize

from src.corruptions import CorruptObservation
from src.train import (
    NORMALIZER_FILE,
    TrainCurveCallback,
    load_config,
    main,
    make_env,
    make_model,
    make_run_id,
    make_vec_env,
    parse_args,
    train,
    training_curve_row,
    write_outputs,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    "C0": ROOT / "configs" / "clean.yaml",
    "C1": ROOT / "configs" / "gaussian_aug.yaml",
    "C2": ROOT / "configs" / "obs_dropout_aug.yaml",
    "C3": ROOT / "configs" / "rolldrop.yaml",
}


def clean_config():
    return yaml.safe_load(CONFIGS["C0"].read_text())


def test_parse_args_requires_config():
    with pytest.raises(SystemExit):
        parse_args([])


def test_parse_args_reads_config_path():
    args = parse_args(["--config", "configs/clean.yaml"])
    assert args.config == "configs/clean.yaml"
    assert args.timesteps is None
    assert args.n_steps is None
    assert args.results_dir is None


def test_parse_args_reads_overrides():
    args = parse_args(
        ["--config", "configs/clean.yaml", "--timesteps", "10000", "--n-steps", "256"]
    )
    assert args.timesteps == 10000
    assert args.n_steps == 256


@pytest.mark.parametrize("condition,path", CONFIGS.items())
def test_load_config_reads_yaml(condition, path):
    config = load_config(path)
    assert config["condition"] == condition
    assert config["env_id"] == "Reacher-v5"
    assert config["algo"] == "ppo"
    assert "train_corruption" in config
    assert "rolldrop" in config


def test_make_run_id_uses_condition_name_and_seed():
    assert make_run_id(clean_config()) == "C0_clean_seed0"


def test_make_env_c0_is_not_wrapped():
    env = make_env(clean_config())
    try:
        assert not isinstance(env, CorruptObservation)
        obs, _ = env.reset(seed=0)
        assert obs.shape == (10,)
    finally:
        env.close()


def test_make_env_c1_wraps_gaussian():
    env = make_env(load_config(CONFIGS["C1"]))
    try:
        assert isinstance(env, CorruptObservation)
        assert env.corruption_type == "gaussian"
        assert env.intensity == 0.1
    finally:
        env.close()


def test_make_env_c2_wraps_dropout():
    env = make_env(load_config(CONFIGS["C2"]))
    try:
        assert isinstance(env, CorruptObservation)
        assert env.corruption_type == "dropout"
        assert env.intensity == 0.2
    finally:
        env.close()


def test_make_model_c0_is_ppo():
    from stable_baselines3 import PPO

    env = gymnasium.make("Reacher-v5")
    try:
        model = make_model(env, clean_config())
        assert isinstance(model, PPO)
        assert model.n_steps == clean_config()["n_steps"]
        assert model.batch_size == 64
    finally:
        env.close()


def test_make_model_c3_uses_rolldrop_policy():
    from stable_baselines3 import PPO

    from src.rolldrop import RollDropPolicy

    env = gymnasium.make("Reacher-v5")
    try:
        model = make_model(env, load_config(CONFIGS["C3"]))
        assert isinstance(model, PPO)
        assert isinstance(model.policy, RollDropPolicy)
        assert model.policy.dropout_p == 0.1
    finally:
        env.close()


def test_write_outputs_saves_model_config_and_manifest(tmp_path):
    run_dir = tmp_path / "C0_clean_seed0"
    config = clean_config()
    model = MagicMock()

    def save(path):
        Path(path).write_bytes(b"zip")

    model.save.side_effect = save
    write_outputs(run_dir, model, config)

    assert (run_dir / "model.zip").is_file()
    saved_config = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert saved_config["condition"] == "C0"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["condition"] == "C0"
    assert manifest["name"] == "clean"
    assert manifest["seed"] == 0
    assert manifest["run_id"] == "C0_clean_seed0"


def test_train_applies_overrides_and_learns(tmp_path, monkeypatch):
    config = clean_config()
    fake_env = MagicMock()
    fake_model = MagicMock()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("src.train.make_vec_env", lambda cfg: fake_env)
    monkeypatch.setattr("src.train.make_model", lambda env, cfg: fake_model)
    monkeypatch.setattr("src.train.make_run_id", lambda cfg: "C0_clean_seed0")
    monkeypatch.setattr("src.train.write_outputs", lambda run_dir, model, cfg: None)

    run_dir = train(config, timesteps=128, n_steps=64)

    assert config["total_timesteps"] == 128
    assert config["n_steps"] == 64
    fake_model.learn.assert_called_once()
    learn_kwargs = fake_model.learn.call_args.kwargs
    assert learn_kwargs["total_timesteps"] == 128
    assert isinstance(learn_kwargs["callback"], TrainCurveCallback)
    fake_env.close.assert_called_once()
    assert Path(run_dir) == tmp_path / "results" / "C0_clean_seed0"

    other = train(clean_config(), results_root=tmp_path / "x")
    assert Path(other) == tmp_path / "x" / "C0_clean_seed0"


def without_new_fields(config):
    """A config written before n_envs/ent_coef/normalize_obs existed."""
    for key in ("n_envs", "ent_coef", "normalize_obs"):
        config.pop(key, None)
    return config


def test_training_curve_row_distance_and_success():
    episodes = [
        {"r": -4.0, "reward_dist": -0.04},
        {"r": -8.0, "reward_dist": -0.10},
    ]
    row = training_curve_row(episodes, 2048)
    assert row["timesteps"] == 2048
    assert row["mean_return"] == pytest.approx(-6.0)
    assert row["mean_final_distance"] == pytest.approx(0.07)
    assert row["success_rate"] == pytest.approx(0.5)


def test_curve_callback_appends_logged_window(tmp_path):
    callback = TrainCurveCallback(tmp_path / "train.csv")
    callback.model = MagicMock()
    callback.model.ep_info_buffer = [
        {"r": -4.0, "reward_dist": -0.02},
        {"r": -5.0, "reward_dist": -0.20},
    ]
    callback.num_timesteps = 1024
    callback._on_rollout_end()
    assert callback.rows[0]["mean_final_distance"] == pytest.approx(0.11)
    assert callback.rows[0]["success_rate"] == pytest.approx(0.5)
    with open(tmp_path / "train.csv", newline="") as log_file:
        loaded = list(csv.DictReader(log_file))
    assert loaded[0]["timesteps"] == "1024"


def test_monitor_records_reward_dist():
    env = make_vec_env(clean_config())
    try:
        monitor = env.venv.envs[0]
        assert isinstance(monitor, Monitor)
        assert "reward_dist" in monitor.info_keywords
    finally:
        env.close()


def test_make_vec_env_defaults_to_one_plain_copy():
    env = make_vec_env(without_new_fields(clean_config()))
    try:
        assert env.num_envs == 1
        assert not isinstance(env, VecNormalize)
    finally:
        env.close()


def test_make_vec_env_builds_n_copies():
    config = clean_config()
    config["n_envs"] = 4
    env = make_vec_env(config)
    try:
        assert env.num_envs == 4
    finally:
        env.close()


def test_make_vec_env_wraps_vecnormalize_when_enabled():
    config = clean_config()
    config["normalize_obs"] = True
    env = make_vec_env(config)
    try:
        assert isinstance(env, VecNormalize)
        assert env.norm_obs is True
        assert env.norm_reward is False
    finally:
        env.close()


def test_make_vec_env_gives_each_copy_its_own_noise_seed():
    config = load_config(CONFIGS["C1"])
    config["n_envs"] = 2
    env = make_vec_env(config)
    try:
        first, _ = env.envs[0].reset(seed=0)
        second, _ = env.envs[1].reset(seed=0)
        assert not np.allclose(first, second)
    finally:
        env.close()


def test_make_model_passes_ent_coef():
    config = without_new_fields(clean_config())
    env = make_vec_env(config)
    try:
        assert make_model(env, config).ent_coef == 0.0
        config["ent_coef"] = 0.01
        assert make_model(env, config).ent_coef == 0.01
    finally:
        env.close()


@pytest.mark.parametrize("normalize", [True, False])
def test_write_outputs_saves_normalizer_when_enabled(tmp_path, normalize):
    config = clean_config()
    config["normalize_obs"] = normalize
    config["n_steps"] = 64
    env = make_vec_env(config)
    try:
        model = make_model(env, config)
        write_outputs(tmp_path, model, config)
    finally:
        env.close()
    assert (tmp_path / NORMALIZER_FILE).is_file() is normalize


def test_training_records_episode_returns(tmp_path):
    """SB3 only logs episode returns when each copy is wrapped in Monitor."""
    config = clean_config()
    config["n_envs"] = 2
    config["n_steps"] = 64
    env = make_vec_env(config)
    try:
        model = make_model(env, config)
        model.learn(total_timesteps=256)
        assert len(model.ep_info_buffer) > 0
        assert "reward_dist" in model.ep_info_buffer[0]
    finally:
        env.close()


def test_c3_trains_with_vec_env_and_normalization(tmp_path):
    config = load_config(CONFIGS["C3"])
    config["n_envs"] = 2
    config["normalize_obs"] = True
    run_dir = train(config, timesteps=128, n_steps=64, results_root=tmp_path)
    assert (run_dir / "model.zip").is_file()
    assert (run_dir / NORMALIZER_FILE).is_file()


def test_main_loads_config_and_calls_train(monkeypatch):
    called = {}

    def fake_train(config, timesteps=None, n_steps=None, results_root=None, callback=None):
        called["config"] = config
        called["timesteps"] = timesteps
        called["n_steps"] = n_steps

    monkeypatch.setattr("src.train.train", fake_train)
    main(
        [
            "--config",
            str(CONFIGS["C0"]),
            "--timesteps",
            "10000",
            "--n-steps",
            "256",
        ]
    )
    assert called["config"]["condition"] == "C0"
    assert called["timesteps"] == 10000
    assert called["n_steps"] == 256


SHARED_PPO_KEYS = (
    "learning_rate", "n_steps", "ent_coef", "n_envs", "normalize_obs",
    "batch_size", "n_epochs", "gamma", "net_arch", "total_timesteps",
)
TUNED_KEYS = ("learning_rate", "n_steps", "ent_coef", "n_envs", "normalize_obs")


def test_all_conditions_share_ppo_settings():
    """C0-C3 differ only in their robustness mechanism (SPEC A2)."""
    configs = {c: load_config(path) for c, path in CONFIGS.items()}
    for key in SHARED_PPO_KEYS:
        values = {c: cfg.get(key) for c, cfg in configs.items()}
        assert len({json.dumps(v) for v in values.values()}) == 1, (key, values)
        assert values["C0"] is not None, key
    winner = json.loads((ROOT / "tuning" / "summary.json").read_text())["winner"]
    for key in TUNED_KEYS:
        assert configs["C0"][key] == winner[key], key


def test_write_outputs_removes_stale_normalizer(tmp_path):
    """Retraining a run without normalization must not leave old stats behind."""
    (tmp_path / NORMALIZER_FILE).write_bytes(b"stale")
    config = without_new_fields(clean_config())
    config["n_steps"] = 64
    env = make_vec_env(config)
    try:
        write_outputs(tmp_path, make_model(env, config), config)
    finally:
        env.close()
    assert not (tmp_path / NORMALIZER_FILE).exists()
