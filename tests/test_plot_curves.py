import importlib.util
import math
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_plot_module():
    path = ROOT / "scripts" / "plot_curves.py"
    spec = importlib.util.spec_from_file_location("plot_curves", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_plot_and_seen_unseen_table(tmp_path):
    plot_curves = load_plot_module()
    rows = [
        {
            "run_id": "C0_clean_seed0",
            "condition": "C0",
            "name": "clean",
            "corruption_id": "clean",
            "corruption_type": "none",
            "intensity": 0.0,
            "seen": True,
            "mean_return": -4.0,
            "std_across_seeds": 0.1,
            "mean_success_rate": 0.5,
        },
        {
            "run_id": "C0_clean_seed0",
            "condition": "C0",
            "name": "clean",
            "corruption_id": "gaussian",
            "corruption_type": "gaussian",
            "intensity": 0.1,
            "seen": False,
            "mean_return": -8.0,
            "std_across_seeds": 0.1,
            "mean_success_rate": 0.2,
        },
        {
            "run_id": "C0_clean_seed0",
            "condition": "C0",
            "name": "clean",
            "corruption_id": "dropout",
            "corruption_type": "dropout",
            "intensity": 0.2,
            "seen": False,
            "mean_return": -9.0,
            "std_across_seeds": 0.1,
            "mean_success_rate": 0.2,
        },
        {
            "run_id": "C0_clean_seed0",
            "condition": "C0",
            "name": "clean",
            "corruption_id": "uniform",
            "corruption_type": "uniform",
            "intensity": 0.1,
            "seen": False,
            "mean_return": -10.0,
            "std_across_seeds": 0.1,
            "mean_success_rate": 0.1,
        },
    ]
    eval_path = tmp_path / "C0_clean_seed0" / "eval.csv"
    eval_path.parent.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(eval_path, index=False)

    df = plot_curves.load_eval_tables(tmp_path)
    out = plot_curves.plot_robustness_curves(df, tmp_path / "robustness_curves.png")
    assert Path(out).is_file()
    table = plot_curves.seen_unseen_table(df)
    row = table.iloc[0]
    assert row["condition"] == "C0"
    assert row["clean_return"] == pytest.approx(-4.0)
    assert row["unseen_absolute_drop"] == pytest.approx(5.0)
    assert row["n_seeds"] == 1
    assert pd.isna(row["clean_return_std"])


SQRT3 = math.sqrt(3)


def eval_rows(seed, condition, name, offset):
    """New-format eval.csv rows for one run: clean, gaussian and uniform at
    sigma 0.1 (uniform stored as half-width sqrt(3) * 0.1), dropout at 0.2."""
    settings = [
        ("clean", "none", 0.0, None, True, -4.0),
        ("gaussian", "gaussian", 0.1, 0.1, False, -6.0),
        ("dropout", "dropout", 0.2, None, False, -5.0),
        ("uniform", "uniform", SQRT3 * 0.1, 0.1, False, -7.0),
    ]
    return [
        {
            "run_id": f"{condition}_{name}_seed{seed}",
            "condition": condition,
            "name": name,
            "corruption_id": corruption_id,
            "corruption_type": corruption_type,
            "intensity": intensity,
            "seen": seen,
            "mean_return": base + offset,
            "std_across_seeds": 0.1,
            "mean_success_rate": 0.5 + offset / 10,
            "noise_std": std,
            "mean_final_distance": 0.05,
            "success_rate_5cm": 0.5 + offset / 10,
            "success_rate_8cm": 0.7,
            "success_rate_10cm": 0.9,
        }
        for corruption_id, corruption_type, intensity, std, seen, base in settings
    ]


def write_runs(tmp_path, runs):
    for seed, condition, name, offset in runs:
        path = tmp_path / f"{condition}_{name}_seed{seed}" / "eval.csv"
        path.parent.mkdir(parents=True)
        pd.DataFrame(eval_rows(seed, condition, name, offset)).to_csv(path, index=False)


def test_multi_seed_runs_are_averaged_with_sample_std(tmp_path):
    plot_curves = load_plot_module()
    write_runs(tmp_path, [(0, "C0", "clean", -1.0), (1, "C0", "clean", 1.0)])
    df = plot_curves.load_eval_tables(tmp_path)

    summary = plot_curves.aggregate_runs(df)
    clean = summary[summary["corruption_id"] == "clean"].iloc[0]
    assert clean["n_runs"] == 2
    assert clean["mean_return_mean"] == pytest.approx(-4.0)
    assert clean["mean_return_std"] == pytest.approx(math.sqrt(2))  # ddof=1 of -5, -3
    assert clean["success_rate_10cm_mean"] == pytest.approx(0.9)

    table = plot_curves.seen_unseen_table(df).iloc[0]
    assert table["n_seeds"] == 2
    assert table["clean_return"] == pytest.approx(-4.0)
    assert table["clean_return_std"] == pytest.approx(math.sqrt(2))
    assert table["unseen_absolute_drop_std"] == pytest.approx(0.0)

    assert Path(plot_curves.plot_robustness_curves(df, tmp_path / "curves.png")).is_file()


def test_gaussian_and_uniform_share_the_noise_std_axis(tmp_path):
    plot_curves = load_plot_module()
    write_runs(tmp_path, [(0, "C0", "clean", 0.0)])
    df = plot_curves.load_eval_tables(tmp_path)
    x = plot_curves.plot_x(df)
    by_id = dict(zip(df["corruption_id"], x))
    assert by_id["gaussian"] == pytest.approx(0.1)
    assert by_id["uniform"] == pytest.approx(0.1)
    assert by_id["dropout"] == pytest.approx(0.2)


def test_old_eval_csv_without_noise_std_keeps_intensity_axis():
    plot_curves = load_plot_module()
    df = pd.DataFrame(
        {"corruption_type": ["gaussian", "uniform"], "intensity": [0.1, 0.4]}
    )
    assert list(plot_curves.plot_x(df)) == [0.1, 0.4]


def test_poster_table_formats_mean_and_std(tmp_path):
    plot_curves = load_plot_module()
    write_runs(tmp_path, [
        (0, "C0", "clean", -1.0), (1, "C0", "clean", 1.0), (0, "C2", "obs_dropout_aug", 0.0),
    ])
    df = plot_curves.load_eval_tables(tmp_path)
    table = plot_curves.poster_table(df).set_index("condition")
    assert table.loc["C0", "n_seeds"] == 2
    assert table.loc["C0", "clean_return"] == "-4.00 ± 1.41"
    assert table.loc["C0", "gaussian_return_change"] == "-2.00 ± 0.00"
    assert table.loc["C0", "clean_success_rate_10cm"] == "90% ± 0%"
    assert table.loc["C2", "clean_return"] == "-4.00"
    caption = plot_curves.poster_caption(df)
    assert "uniform at intensity 0.173, noise std 0.1" in caption
    path = plot_curves.write_markdown_table(plot_curves.poster_table(df), tmp_path / "t.md", caption)
    assert "| condition |" in path.read_text(encoding="utf-8")


def two_condition_table(tmp_path):
    plot_curves = load_plot_module()
    write_runs(tmp_path, [
        (0, "C0", "clean", 0.0), (1, "C0", "clean", 0.5),
        (0, "C1", "gaussian_aug", 0.0), (1, "C1", "gaussian_aug", 0.5),
    ])
    return plot_curves, plot_curves.load_eval_tables(tmp_path)


def test_validate_accepts_a_complete_grid(tmp_path):
    plot_curves, df = two_condition_table(tmp_path)
    assert plot_curves.validate_eval_table(df) is df


def test_validate_rejects_duplicate_rows(tmp_path):
    plot_curves, df = two_condition_table(tmp_path)
    with pytest.raises(ValueError, match="duplicate rows"):
        plot_curves.validate_eval_table(pd.concat([df, df.iloc[[0]]]))


def test_validate_rejects_missing_settings(tmp_path):
    plot_curves, df = two_condition_table(tmp_path)
    df = df.drop(df[(df["run_id"] == "C1_gaussian_aug_seed1") & (df["corruption_id"] == "uniform")].index)
    with pytest.raises(ValueError, match="different eval settings"):
        plot_curves.validate_eval_table(df)


def test_validate_rejects_nan_metrics(tmp_path):
    plot_curves, df = two_condition_table(tmp_path)
    df.loc[0, "success_rate_8cm"] = float("nan")
    with pytest.raises(ValueError, match="missing metric values"):
        plot_curves.validate_eval_table(df)


def test_validate_rejects_missing_uniform_noise_std(tmp_path):
    plot_curves, df = two_condition_table(tmp_path)
    df.loc[df["corruption_id"] == "uniform", "noise_std"] = float("nan")
    with pytest.raises(ValueError, match="noise_std"):
        plot_curves.validate_eval_table(df)


def test_validate_rejects_unequal_training_seeds(tmp_path):
    plot_curves, df = two_condition_table(tmp_path)
    df = df[df["run_id"] != "C1_gaussian_aug_seed1"]
    with pytest.raises(ValueError, match="different seeds"):
        plot_curves.validate_eval_table(df)


def test_main_writes_every_output(tmp_path):
    plot_curves, _ = two_condition_table(tmp_path)
    plot_curves.main(["--results-dir", str(tmp_path)])
    for name in ("robustness_curves.png", "seen_vs_unseen.csv", "summary_by_intensity.csv",
                 "poster_table.csv", "poster_table.md"):
        assert (tmp_path / name).is_file()
