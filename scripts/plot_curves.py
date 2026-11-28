
"""Plot robustness curves and summary tables from eval.csv files.

    results/*/eval.csv  --plot_curves.py-->  robustness_curves.png, seen_vs_unseen.csv,
                                             summary_by_intensity.csv, poster_table.csv/.md

Several training seeds of one condition are averaged. Curves show the mean
across runs with a +/- 1 std band, and tables give mean and std across runs.
Std is the sample std over training seeds (ddof=1). A single run plots and
tabulates exactly as before, with empty std columns.

When eval.csv has a noise_std column (written by src/evaluate.py), gaussian and
uniform are plotted against noise std, so std-matched levels line up. Older
eval.csv files without it are plotted against intensity.

CLI (called by scripts/run_all.sh):

    python scripts/plot_curves.py --results-dir results
"""

import argparse
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.corruptions import noise_std
from src.metrics import compute_degradation

CORRUPTION_TYPES = ("gaussian", "dropout", "uniform")
SETTING_KEYS = ["condition", "name", "corruption_id", "corruption_type", "intensity"]
BASE_METRICS = ("mean_return", "mean_final_distance", "mean_success_rate")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Plot robustness curves from eval.csv files.")
    parser.add_argument("--results-dir", required=True)
    return parser.parse_args(argv)


def _as_bool(series):
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().isin(["true", "1"])


def load_eval_tables(results_dir):
    paths = sorted(Path(results_dir).glob("*/eval.csv"))
    if not paths:
        raise FileNotFoundError(f"no eval.csv under {results_dir}")
    df = pd.concat((pd.read_csv(path) for path in paths), ignore_index=True)
    df["seen"] = _as_bool(df["seen"])
    return df


def training_seed(run_id):
    match = re.search(r"_seed(\d+)$", str(run_id))
    return int(match.group(1)) if match else None


def validate_eval_table(df):
    """Raise ValueError if the runs cannot be averaged safely.

    Checks: no duplicate (run, setting) rows; each run belongs to one
    condition; every run has the same eval settings; no missing metric values
    (noise_std may be empty only for none/dropout); every condition was
    trained on the same set of training seeds.
    """
    problems = []
    settings = ["run_id", "corruption_id", "intensity"]
    duplicated = df[df.duplicated(settings, keep=False)]
    if not duplicated.empty:
        problems.append(f"duplicate rows: {sorted(set(duplicated['run_id']))}")
    owners = df.groupby("run_id")[["condition", "name"]].nunique()
    mixed = owners[(owners > 1).any(axis=1)].index.tolist()
    if mixed:
        problems.append(f"run_id with more than one condition/name: {mixed}")
    grids = df.groupby("run_id")[["corruption_id", "intensity"]].apply(
        lambda run: frozenset(zip(run["corruption_id"], run["intensity"]))
    )
    if grids.nunique() > 1:
        reference = grids.mode().iloc[0]
        problems.append(f"runs with different eval settings: {grids[grids != reference].index.tolist()}")
    metrics = metric_columns(df) + ["std_across_seeds"]
    missing = df[df[metrics].isna().any(axis=1)]
    if not missing.empty:
        problems.append(f"missing metric values in runs: {sorted(set(missing['run_id']))}")
    if "noise_std" in df.columns:
        additive = df["corruption_type"].isin(["gaussian", "uniform"])
        if df.loc[additive, "noise_std"].isna().any():
            problems.append("missing noise_std for gaussian/uniform rows")
    seeds = df.assign(seed=df["run_id"].map(training_seed)).groupby("condition")["seed"]
    seed_sets = seeds.apply(lambda s: frozenset(s.dropna().astype(int)))
    if seed_sets.nunique() > 1:
        problems.append(f"conditions trained on different seeds: {seed_sets.map(sorted).to_dict()}")
    if problems:
        raise ValueError("eval tables are not safe to aggregate: " + "; ".join(problems))
    return df


def cutoff_columns(df):
    """success_rate_<n>cm columns present in df, ordered by n."""
    columns = [c for c in df.columns if c.startswith("success_rate_") and c.endswith("cm")]
    return sorted(columns, key=lambda c: int(c[len("success_rate_"):-len("cm")]))


def metric_columns(df):
    return [c for c in BASE_METRICS if c in df.columns] + cutoff_columns(df)


def plot_x(df):
    """Noise std for gaussian/uniform rows when eval.csv records it, else intensity."""
    x = df["intensity"].astype(float)
    if "noise_std" not in df.columns:
        return x
    std = pd.to_numeric(df["noise_std"], errors="coerce")
    use_std = df["corruption_type"].isin(["gaussian", "uniform"]) & std.notna()
    return x.where(~use_std, std)


def aggregate_runs(df):
    """Mean, sample std and run count across training seeds for each eval setting."""
    df = df.assign(x=plot_x(df))
    metrics = metric_columns(df)
    grouped = df.groupby(SETTING_KEYS + ["x"])
    summary = grouped[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["n_runs"] = grouped.size()
    return summary.reset_index()


def x_label(corruption_type, std_axis):
    if corruption_type == "dropout":
        return "dropout probability"
    return "noise std" if std_axis else "intensity"


def plot_robustness_curves(df, out_path):
    summary = aggregate_runs(df)
    std_axis = "noise_std" in df.columns
    fig, axes = plt.subplots(1, len(CORRUPTION_TYPES), figsize=(12, 4), sharey=True)
    for ax, corruption_type in zip(axes, CORRUPTION_TYPES):
        subset = summary[summary["corruption_type"] == corruption_type].sort_values("x")
        for (condition, name), group in subset.groupby(["condition", "name"]):
            n_runs = int(group["n_runs"].max())
            label = f"{condition}:{name}" if n_runs == 1 else f"{condition}:{name} (n={n_runs})"
            mean = group["mean_return_mean"]
            (line,) = ax.plot(group["x"], mean, marker="o", label=label)
            std = group["mean_return_std"]
            if std.notna().any():
                ax.fill_between(group["x"], mean - std, mean + std,
                                color=line.get_color(), alpha=0.2)
        ax.set_title(corruption_type)
        ax.set_xlabel(x_label(corruption_type, std_axis))
        ax.grid(True, alpha=0.3)
    multi_seed = int(summary["n_runs"].max()) > 1
    axes[0].set_ylabel("mean return (mean +/- std over seeds)" if multi_seed else "mean return")
    axes[-1].legend()
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _seen_unseen_returns(group):
    """(clean, seen, unseen) mean return over the rows of group. Unseen may be None."""
    clean = group[group["corruption_id"] == "clean"]
    if clean.empty:
        raise ValueError(f"{group['condition'].iloc[0]}:{group['name'].iloc[0]} has no clean eval row")
    seen = group[group["seen"]]
    unseen = group[~group["seen"] & (group["intensity"] > 0)]
    return (
        float(clean["mean_return"].mean()),
        float(seen["mean_return"].mean()) if not seen.empty else None,
        float(unseen["mean_return"].mean()) if not unseen.empty else None,
    )


def _sample_std(values):
    values = [v for v in values if v is not None]
    return statistics.stdev(values) if len(values) > 1 else None


def seen_unseen_table(df):
    rows = []
    for (condition, name), group in df.groupby(["condition", "name"]):
        clean_return, seen_return, unseen_return = _seen_unseen_returns(group)
        drop = (
            compute_degradation(clean_return, unseen_return)
            if unseen_return is not None
            else {"absolute_drop": None, "relative_drop": None}
        )
        per_run = [_seen_unseen_returns(run) for _, run in group.groupby("run_id")]
        rows.append(
            {
                "condition": condition,
                "name": name,
                "clean_return": clean_return,
                "seen_return": seen_return,
                "unseen_return": unseen_return,
                "unseen_absolute_drop": drop["absolute_drop"],
                "unseen_relative_drop": drop["relative_drop"],
                "n_seeds": len(per_run),
                "clean_return_std": _sample_std([r[0] for r in per_run]),
                "seen_return_std": _sample_std([r[1] for r in per_run]),
                "unseen_return_std": _sample_std([r[2] for r in per_run]),
                "unseen_absolute_drop_std": _sample_std(
                    [r[0] - r[2] for r in per_run if r[2] is not None]
                ),
            }
        )
    return pd.DataFrame(rows)


def per_run_highlights(df):
    """One row per run: clean return and success, and the change in return at
    each corruption type's highest intensity (the midterm Table 1 layout)."""
    cutoffs = cutoff_columns(df)
    rows = []
    for (condition, name, run_id), run in df.groupby(["condition", "name", "run_id"]):
        clean = run[run["corruption_id"] == "clean"]
        if clean.empty:
            raise ValueError(f"{run_id} has no clean eval row")
        clean_return = float(clean["mean_return"].iloc[0])
        row = {"condition": condition, "name": name, "run_id": run_id, "clean_return": clean_return}
        for corruption_type in CORRUPTION_TYPES:
            typed = run[run["corruption_type"] == corruption_type]
            if typed.empty:
                continue
            top = typed[typed["intensity"] == typed["intensity"].max()]
            row[f"{corruption_type}_max_intensity"] = float(top["intensity"].iloc[0])
            row[f"{corruption_type}_return_change"] = float(top["mean_return"].iloc[0]) - clean_return
        for column in cutoffs:
            row[f"clean_{column}"] = float(clean[column].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def format_mean_std(values, percent=False):
    """'mean ± std' over runs (sample std), or just the mean for a single run."""
    values = [float(v) for v in values if pd.notna(v)]
    if not values:
        return ""
    scale, fmt, unit = (100.0, ".0f", "%") if percent else (1.0, ".2f", "")
    mean = statistics.fmean(values) * scale
    if len(values) == 1:
        return f"{mean:{fmt}}{unit}"
    std = statistics.stdev(values) * scale
    return f"{mean:{fmt}}{unit} ± {std:{fmt}}{unit}"


def poster_table(df):
    """Per condition: clean return, return change at the highest intensity of
    each corruption, and clean success at each cutoff, all as mean ± std."""
    runs = per_run_highlights(df)
    value_columns = [
        c for c in runs.columns
        if c not in ("condition", "name", "run_id") and not c.endswith("_max_intensity")
    ]
    rows = []
    for (condition, name), group in runs.groupby(["condition", "name"]):
        row = {"condition": condition, "name": name, "n_seeds": len(group)}
        for column in value_columns:
            row[column] = format_mean_std(group[column], percent=column.startswith("clean_success"))
        rows.append(row)
    return pd.DataFrame(rows)


def poster_caption(df):
    """Which highest intensity each return-change column refers to."""
    parts = []
    for corruption_type in CORRUPTION_TYPES:
        typed = df[df["corruption_type"] == corruption_type]
        if typed.empty:
            continue
        top = float(typed["intensity"].max())
        std = noise_std(corruption_type, top)
        detail = f"p = {top:g}" if std is None else f"intensity {top:.3g}, noise std {std:.3g}"
        parts.append(f"{corruption_type} at {detail}")
    return "Return change at the highest level: " + "; ".join(parts) + "."


def write_markdown_table(table, path, caption=""):
    header = "| " + " | ".join(table.columns) + " |"
    divider = "| " + " | ".join("---" for _ in table.columns) + " |"
    lines = [header, divider]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in table.itertuples(index=False)]
    if caption:
        lines += ["", caption]
    path = Path(path)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv=None):
    args = parse_args(argv)
    results_dir = Path(args.results_dir)
    df = validate_eval_table(load_eval_tables(results_dir))
    curves_path = plot_robustness_curves(df, results_dir / "robustness_curves.png")
    table = seen_unseen_table(df)
    table_path = results_dir / "seen_vs_unseen.csv"
    table.to_csv(table_path, index=False)
    summary_path = results_dir / "summary_by_intensity.csv"
    aggregate_runs(df).to_csv(summary_path, index=False)
    poster = poster_table(df)
    poster_csv = results_dir / "poster_table.csv"
    poster.to_csv(poster_csv, index=False, encoding="utf-8")
    poster_md = write_markdown_table(poster, results_dir / "poster_table.md", poster_caption(df))
    print(table.to_string(index=False))
    print(poster.to_string(index=False))
    for path in (curves_path, table_path, summary_path, poster_csv, poster_md):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
