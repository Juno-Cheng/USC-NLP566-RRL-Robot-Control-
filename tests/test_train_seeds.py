import csv
import json
from pathlib import Path

import pytest

from scripts import train_seeds
from scripts.train_seeds import (
    TUNING_SEEDS,
    build_jobs,
    check_seeds,
    check_shared_settings,
    git_state,
    main,
)
from src.train import load_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG_NAMES = ("clean.yaml", "gaussian_aug.yaml", "obs_dropout_aug.yaml", "rolldrop.yaml")


def all_configs():
    return {name: load_config(ROOT / "configs" / name) for name in CONFIG_NAMES}


def test_refuses_tuning_and_duplicate_seeds():
    assert {100, 101, 102, 103, 104, 1000, 1001, 1002} <= TUNING_SEEDS
    check_seeds([0, 1, 2, 3, 4])
    with pytest.raises(ValueError, match="tuning"):
        check_seeds([0, 100])
    with pytest.raises(ValueError, match="duplicate"):
        check_seeds([0, 0])


def test_frozen_configs_share_ppo_settings_and_budget():
    check_shared_settings(all_configs(), timesteps=1_000_000)


def test_mismatched_ppo_settings_are_refused():
    configs = all_configs()
    configs["rolldrop.yaml"]["ent_coef"] = 0.01
    with pytest.raises(ValueError, match="ent_coef"):
        check_shared_settings(configs)


def test_every_config_runs_on_every_seed(tmp_path):
    pending, finished = build_jobs(all_configs(), [0, 1, 2], 1_000_000, tmp_path)
    assert finished == []
    assert len(pending) == 12
    assert {job["run_id"] for job in pending} == {
        f"{prefix}_seed{seed}"
        for prefix in ("C0_clean", "C1_gaussian_aug", "C2_obs_dropout_aug", "C3_rolldrop")
        for seed in (0, 1, 2)
    }
    assert all(job["run_config"]["seed"] == job["seed"] for job in pending)


def test_finished_runs_are_skipped(tmp_path):
    (tmp_path / "C0_clean_seed0").mkdir()
    (tmp_path / "C0_clean_seed0" / "model.zip").write_bytes(b"zip")
    pending, finished = build_jobs({"clean.yaml": all_configs()["clean.yaml"]}, [0, 1], None, tmp_path)
    assert [job["run_id"] for job in finished] == ["C0_clean_seed0"]
    assert [job["run_id"] for job in pending] == ["C0_clean_seed1"]


def test_finished_checkpoint_is_never_retrained(tmp_path, monkeypatch):
    """A finished run's model.zip is left byte-for-byte untouched by a relaunch."""
    run_dir = tmp_path / "C0_clean_seed0"
    run_dir.mkdir()
    (run_dir / "model.zip").write_bytes(b"original checkpoint")
    monkeypatch.setattr(train_seeds, "train", lambda *a, **k: pytest.fail("retrained a finished run"))
    main(["--configs", str(ROOT / "configs" / "clean.yaml"), "--seeds", "0", "--results-dir", str(tmp_path)])
    assert (run_dir / "model.zip").read_bytes() == b"original checkpoint"


def test_configs_that_share_a_run_folder_are_refused(tmp_path):
    clean = all_configs()["clean.yaml"]
    with pytest.raises(ValueError, match="same run folders"):
        build_jobs({"a.yaml": clean, "b.yaml": clean}, [0], None, tmp_path)


def test_git_state_reports_commit():
    state = git_state()
    assert state["git_commit"] is None or len(state["git_commit"]) == 40


def test_main_trains_and_records_the_launch(tmp_path):
    out = tmp_path / "final"
    args = [
        "--configs", str(ROOT / "configs" / "clean.yaml"),
        "--seeds", "3",
        "--timesteps", "256",
        "--results-dir", str(out),
        "--workers", "1",
    ]
    main(args)
    run_dir = out / "C0_clean_seed3"
    assert (run_dir / "model.zip").is_file()
    assert json.loads((run_dir / "manifest.json").read_text())["seed"] == 3

    launch = json.loads((out / "experiment.json").read_text())["launches"][0]
    assert launch["seeds"] == [3]
    assert launch["timesteps"] == 256
    assert launch["pending_runs"] == ["C0_clean_seed3"]
    assert {"torch", "stable-baselines3", "gymnasium"} <= set(launch["versions"])
    assert "git_commit" in launch

    with open(out / "runs.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["run_id"], r["status"], r["timesteps"]) for r in rows] == [("C0_clean_seed3", "ok", "256")]

    # A second launch skips the finished run and appends a second record.
    main(args)
    record = json.loads((out / "experiment.json").read_text())
    assert record["launches"][1]["pending_runs"] == []
    assert record["launches"][1]["skipped_finished_runs"] == ["C0_clean_seed3"]


def test_failed_run_is_recorded_and_reported(tmp_path, monkeypatch):
    def broken_train(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(train_seeds, "train", broken_train)
    out = tmp_path / "final"
    with pytest.raises(SystemExit, match="1 run"):
        main([
            "--configs", str(ROOT / "configs" / "clean.yaml"),
            "--seeds", "0",
            "--results-dir", str(out),
        ])
    with open(out / "runs.csv", newline="") as f:
        row = next(csv.DictReader(f))
    assert row["status"] == "failed"
    assert "boom" in row["error"]
