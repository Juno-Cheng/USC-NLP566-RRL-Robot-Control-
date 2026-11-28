import math
from pathlib import Path

import gymnasium
import numpy
import pytest
import yaml

from src.corruptions import (
    CORRUPTION_TYPES,
    CorruptObservation,
    apply_corruption,
    noise_std,
    wrap_env,
)

NOISY_TYPES = ("gaussian", "dropout", "uniform")
ROOT = Path(__file__).resolve().parents[1]


def load_yaml(name):
    return yaml.safe_load((ROOT / "configs" / name).read_text())


def intensities_by_id(eval_config):
    return {c["id"]: c["intensities"] for c in eval_config["corruptions"]}


def make_obs(size=10):
    return numpy.random.default_rng(123).uniform(-1.0, 1.0, size=size)


def rollout(corruption_type, intensity, seed, steps=10):
    """Observations from a short Reacher-v5 run with fixed env seed and zero actions."""
    env = wrap_env(gymnasium.make("Reacher-v5"), corruption_type, intensity, seed)
    obs, _ = env.reset(seed=0)
    observations = [obs]
    for _ in range(steps):
        obs, *_ = env.step(numpy.zeros(env.action_space.shape))
        observations.append(obs)
    env.close()
    return numpy.array(observations)


@pytest.mark.parametrize("corruption_type", CORRUPTION_TYPES)
def test_intensity_zero_is_identity(corruption_type):
    obs = make_obs()
    out = apply_corruption(obs, corruption_type, 0.0, numpy.random.default_rng(0))
    numpy.testing.assert_array_equal(out, obs)
    assert out is not obs


def test_none_is_identity_at_any_intensity():
    obs = make_obs()
    out = apply_corruption(obs, "none", 0.5, numpy.random.default_rng(0))
    numpy.testing.assert_array_equal(out, obs)


@pytest.mark.parametrize("corruption_type", CORRUPTION_TYPES)
def test_wrap_env_skips_wrapper_at_intensity_zero(corruption_type):
    env = gymnasium.make("Reacher-v5")
    assert wrap_env(env, corruption_type, 0.0, seed=0) is env
    env.close()


@pytest.mark.parametrize("corruption_type", NOISY_TYPES)
def test_wrap_env_adds_wrapper_above_zero(corruption_type):
    env = wrap_env(gymnasium.make("Reacher-v5"), corruption_type, 0.1, seed=0)
    assert isinstance(env, CorruptObservation)
    env.close()


@pytest.mark.parametrize("corruption_type", NOISY_TYPES)
def test_same_seed_same_noise(corruption_type):
    obs = make_obs()
    first = apply_corruption(obs, corruption_type, 0.5, numpy.random.default_rng(7))
    second = apply_corruption(obs, corruption_type, 0.5, numpy.random.default_rng(7))
    other = apply_corruption(obs, corruption_type, 0.5, numpy.random.default_rng(8))
    numpy.testing.assert_array_equal(first, second)
    assert not numpy.array_equal(first, other)


@pytest.mark.parametrize("corruption_type", NOISY_TYPES)
def test_wrapped_env_same_seed_same_observations(corruption_type):
    first = rollout(corruption_type, 0.1, seed=3)
    second = rollout(corruption_type, 0.1, seed=3)
    other = rollout(corruption_type, 0.1, seed=4)
    clean = rollout("none", 0.0, seed=3)
    numpy.testing.assert_array_equal(first, second)
    assert not numpy.array_equal(first, other)
    assert not numpy.array_equal(first, clean)


def test_gaussian_std_matches_intensity():
    obs = numpy.zeros(100_000)
    out = apply_corruption(obs, "gaussian", 0.2, numpy.random.default_rng(0))
    assert abs(out.mean()) < 0.01
    assert abs(out.std() - 0.2) < 0.01


def test_dropout_zeroes_values_at_intensity_rate():
    obs = numpy.ones(100_000)
    out = apply_corruption(obs, "dropout", 0.2, numpy.random.default_rng(0))
    assert set(numpy.unique(out)) <= {0.0, 1.0}
    assert abs((out == 0).mean() - 0.2) < 0.01


def test_uniform_noise_stays_in_range():
    obs = numpy.zeros(100_000)
    out = apply_corruption(obs, "uniform", 0.1, numpy.random.default_rng(0))
    assert numpy.all(numpy.abs(out) <= 0.1)
    assert out.min() < -0.09 and out.max() > 0.09


def test_unknown_type_raises():
    with pytest.raises(ValueError):
        apply_corruption(make_obs(), "salt_and_pepper", 0.1, numpy.random.default_rng(0))


def test_negative_intensity_raises():
    with pytest.raises(ValueError):
        apply_corruption(make_obs(), "gaussian", -0.1, numpy.random.default_rng(0))


def test_noise_std_definitions():
    assert noise_std("gaussian", 0.2) == pytest.approx(0.2)
    assert noise_std("uniform", math.sqrt(3) * 0.2) == pytest.approx(0.2)
    assert noise_std("uniform", 0.0) == 0.0
    assert noise_std("dropout", 0.2) is None
    assert noise_std("none", 0.0) is None
    with pytest.raises(ValueError):
        noise_std("salt_and_pepper", 0.1)


@pytest.mark.parametrize("sigma", [0.05, 0.2, 0.4])
def test_uniform_half_width_sqrt3_sigma_has_gaussian_std(sigma):
    obs = numpy.zeros(400_000)
    gaussian = apply_corruption(obs, "gaussian", sigma, numpy.random.default_rng(0))
    uniform = apply_corruption(obs, "uniform", math.sqrt(3) * sigma, numpy.random.default_rng(1))
    assert gaussian.std() == pytest.approx(sigma, rel=0.01)
    assert uniform.std() == pytest.approx(sigma, rel=0.01)
    assert uniform.std() == pytest.approx(noise_std("uniform", math.sqrt(3) * sigma), rel=0.01)


def test_apply_corruption_still_reads_uniform_intensity_as_half_width():
    out = apply_corruption(numpy.zeros(100_000), "uniform", 0.1, numpy.random.default_rng(0))
    assert numpy.abs(out).max() <= 0.1
    assert out.std() == pytest.approx(0.1 / math.sqrt(3), rel=0.01)


def test_eval_final_matches_uniform_to_gaussian_std():
    levels = intensities_by_id(load_yaml("eval_final.yaml"))
    assert len(levels["uniform"]) == len(levels["gaussian"])
    for sigma, half_width in zip(levels["gaussian"], levels["uniform"]):
        assert half_width == pytest.approx(math.sqrt(3) * sigma, rel=1e-12, abs=1e-15)
        assert noise_std("uniform", half_width) == pytest.approx(noise_std("gaussian", sigma), abs=1e-12)


def test_eval_final_changes_only_seeds_uniform_and_cutoffs():
    old = load_yaml("eval.yaml")
    new = load_yaml("eval_final.yaml")
    for key in ("env_id", "episodes", "deterministic", "success_distance"):
        assert new[key] == old[key]
    old_levels, new_levels = intensities_by_id(old), intensities_by_id(new)
    assert list(new_levels) == list(old_levels)
    for corruption_id in ("clean", "gaussian", "dropout"):
        assert new_levels[corruption_id] == old_levels[corruption_id]
    assert new["success_distances"] == [0.05, 0.08, 0.10]


def test_eval_final_seeds_are_fresh():
    from scripts.tune_ppo import ROUND1_SEEDS, ROUND2_SEEDS, VALIDATION_SEEDS

    used = set(load_yaml("eval.yaml")["seeds"]) | set(range(5))
    used |= set(ROUND1_SEEDS) | set(ROUND2_SEEDS) | set(VALIDATION_SEEDS)
    seeds = load_yaml("eval_final.yaml")["seeds"]
    assert len(seeds) == len(set(seeds)) == 3
    assert not set(seeds) & used
