#!/usr/bin/env python3

import argparse
from pathlib import Path
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

REQUIRED_COLUMNS = {
    "positive_count",
    "strategy",
    "dataset_position",
    "cosine_mean",
}

POSITION_ORDER = ["top", "middle", "bottom"]
POSITION_LABELS = {"top": "Top", "middle": "Middle", "bottom": "Bottom"}
DEFAULT_METRIC = "cosine_mean"

METRIC_LABELS = {
    "cosine_mean": "Negative Review Cosine",
    "deviation_mean": "Sentiment Deviation",
    "geval_mean": "G-Eval",
    "vader_mean": "Summary VADER",
    "latency_mean": "Latency (s)",
}


def prettify_model_name(name: str) -> str:
    parts = name.replace("_", " ").replace("-", " ").split()
    out = []
    for p in parts:
        if p.lower() in {"v3", "7b", "2.5", "nemo"}:
            out.append(p.upper() if p.lower() != "2.5" else p)
        else:
            out.append(p.capitalize())
    return " ".join(out)


def load_data(input_dir: Path, metric: str) -> pd.DataFrame:
    csv_files = sorted(input_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {input_dir}")

    frames = []
    for path in csv_files:
        df = pd.read_csv(path)
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"{path.name} is missing required columns: {sorted(missing)}")
        if metric not in df.columns:
            raise ValueError(f"{path.name} does not contain metric '{metric}'")

        df = df.copy()
        df["model"] = path.stem
        df["model_pretty"] = prettify_model_name(path.stem)
        df["strategy"] = df["strategy"].astype(str).str.strip().str.lower()
        df["dataset_position"] = (
            df["dataset_position"].astype(str).str.strip().str.lower().replace({"end": "bottom"})
        )
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    data = data[data["strategy"] == "baseline"].copy()
    data = data[data["dataset_position"].isin(POSITION_ORDER)].copy()
    data["dataset_position"] = pd.Categorical(data["dataset_position"], categories=POSITION_ORDER, ordered=True)
    data["positive_count"] = pd.to_numeric(data["positive_count"], errors="coerce")
    data = data.dropna(subset=["positive_count", metric])
    return data


def compute_u_shape_table(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    pivot = (
        df.pivot_table(
            index=["model", "model_pretty", "positive_count"],
            columns="dataset_position",
            values=metric,
            aggfunc="mean",
        )
        .reset_index()
    )

    for pos in POSITION_ORDER:
        if pos not in pivot.columns:
            pivot[pos] = np.nan

    pivot["edge_mean"] = pivot[["top", "bottom"]].mean(axis=1)
    pivot["u_shape_supported"] = (pivot["middle"] < pivot["top"]) & (pivot["middle"] < pivot["bottom"])
    pivot["middle_gap"] = pivot["edge_mean"] - pivot["middle"]
    pivot["middle_gap_pct"] = np.where(
        np.abs(pivot["edge_mean"]) < 1e-12,
        np.nan,
        (pivot["middle_gap"] / pivot["edge_mean"]) * 100.0,
    )
    return pivot.sort_values(["model_pretty", "positive_count"])


def save_outputs(df: pd.DataFrame, ucheck: pd.DataFrame, output_dir: Path, metric: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / f"baseline_only_{metric}.csv", index=False)
    ucheck.to_csv(output_dir / f"baseline_u_shape_check_{metric}.csv", index=False)


def plot_by_model(df: pd.DataFrame, ucheck: pd.DataFrame, output_dir: Path, metric: str):
    models = list(df[["model", "model_pretty"]].drop_duplicates().sort_values("model_pretty").itertuples(index=False, name=None))
    n_models = len(models)
    ncols = min(3, n_models)
    nrows = math.ceil(n_models / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.8 * nrows), sharey=True)
    axes = np.atleast_1d(axes).ravel()

    cmap = plt.get_cmap("viridis")

    for ax, (model, model_pretty) in zip(axes, models):
        sub = df[df["model"] == model].copy()
        counts = sorted(sub["positive_count"].unique())
        colors = {pc: cmap(i / max(1, len(counts) - 1)) for i, pc in enumerate(counts)}

        for pc in counts:
            s = sub[sub["positive_count"] == pc].copy().sort_values("dataset_position")
            vals = []
            for pos in POSITION_ORDER:
                row = s[s["dataset_position"] == pos]
                vals.append(row[metric].iloc[0] if not row.empty else np.nan)
            ax.plot(
                POSITION_ORDER,
                vals,
                marker="o",
                linewidth=2,
                markersize=6,
                color=colors[pc],
                label=f"x={int(pc) if float(pc).is_integer() else pc}",
            )

        support = int(ucheck[ucheck["model"] == model]["u_shape_supported"].sum())
        total = int(ucheck[ucheck["model"] == model]["u_shape_supported"].notna().sum())
        ax.set_title(f"{model_pretty}\nU-shape: {support}/{total}")
        ax.set_xlabel("Negative review position")
        ax.set_xticks(range(len(POSITION_ORDER)), [POSITION_LABELS[p] for p in POSITION_ORDER])
        ax.grid(True, alpha=0.25)

    for ax in axes[n_models:]:
        ax.axis("off")

    ylabel = METRIC_LABELS.get(metric, metric)
    axes[0].set_ylabel(ylabel)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=min(5, len(labels)), frameon=False)
    fig.suptitle(f"Baseline only — positional pattern by model ({ylabel})", y=1.02, fontsize=14)
    fig.tight_layout(rect=[0, 0.06, 1, 0.97])
    fig.savefig(output_dir / f"baseline_u_shape_by_model_{metric}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_consolidated_average(df: pd.DataFrame, output_dir: Path, metric: str):
    avg = (
        df.groupby(["model_pretty", "dataset_position"], as_index=False)[metric]
        .mean()
        .sort_values(["model_pretty", "dataset_position"])
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = plt.get_cmap("tab10")
    models = sorted(avg["model_pretty"].unique())

    for i, model in enumerate(models):
        sub = avg[avg["model_pretty"] == model].copy().sort_values("dataset_position")
        vals = [sub.loc[sub["dataset_position"] == pos, metric].iloc[0] if (sub["dataset_position"] == pos).any() else np.nan for pos in POSITION_ORDER]
        ax.plot(
            POSITION_ORDER,
            vals,
            marker="o",
            linewidth=2.5,
            markersize=7,
            color=colors(i % 10),
            label=model,
        )

    ylabel = METRIC_LABELS.get(metric, metric)
    ax.set_title(f"Consolidated baseline positional pattern ({ylabel})")
    ax.set_xlabel("Negative review position")
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(len(POSITION_ORDER)), [POSITION_LABELS[p] for p in POSITION_ORDER])
    ax.grid(True, alpha=0.25)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=min(4, len(models)), frameon=False)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    fig.savefig(output_dir / f"baseline_u_shape_consolidated_{metric}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_bias_strength(ucheck: pd.DataFrame, output_dir: Path, metric: str):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = plt.get_cmap("tab10")
    models = sorted(ucheck["model_pretty"].unique())

    for i, model in enumerate(models):
        sub = ucheck[ucheck["model_pretty"] == model].sort_values("positive_count")
        ax.plot(
            sub["positive_count"],
            sub["middle_gap_pct"],
            marker="o",
            linewidth=2.5,
            markersize=6,
            color=colors(i % 10),
            label=model,
        )

    ax.axhline(0, color="black", linestyle=":", linewidth=1.5)
    ax.set_title("Bias strength vs positive review count")
    ax.set_xlabel("Number of positive reviews (x)")
    ax.set_ylabel("Middle dip relative to mean(Top, Bottom) [%]")
    ax.grid(True, alpha=0.25)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=min(4, len(models)), frameon=False)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    fig.savefig(output_dir / f"baseline_bias_strength_pct_{metric}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot baseline-only positional bias and test the U-shape hypothesis.")
    parser.add_argument("input_dir", type=str, help="Directory containing the summary CSV files.")
    parser.add_argument("--output-dir", type=str, default="baseline_u_shape_output", help="Directory for plots and CSV outputs.")
    parser.add_argument("--metric", type=str, default=DEFAULT_METRIC, help="Metric column to plot, default: cosine_mean")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    metric = args.metric

    df = load_data(input_dir, metric)
    ucheck = compute_u_shape_table(df, metric)
    save_outputs(df, ucheck, output_dir, metric)
    plot_by_model(df, ucheck, output_dir, metric)
    plot_consolidated_average(df, output_dir, metric)
    plot_bias_strength(ucheck, output_dir, metric)

    print(f"Saved outputs to: {output_dir.resolve()}")
    print("Files created:")
    print(f"- baseline_only_{metric}.csv")
    print(f"- baseline_u_shape_check_{metric}.csv")
    print(f"- baseline_u_shape_by_model_{metric}.png")
    print(f"- baseline_u_shape_consolidated_{metric}.png")
    print(f"- baseline_bias_strength_pct_{metric}.png")


if __name__ == "__main__":
    main()
