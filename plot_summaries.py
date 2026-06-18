import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

REQUIRED_COLUMNS = {
    "positive_count",
    "strategy",
    "dataset_position",
    "deviation_mean",
    "cosine_mean",
    "geval_mean",
    "vader_mean",
    "latency_mean",
}

# direction:
# - "higher"  => higher than baseline is better, so positive % means improvement
# - "lower"   => lower than baseline is better, so positive % means reduction/improvement
# - "neutral" => raw relative change vs baseline; positive means it increased, negative means it decreased
METRICS = {
    "cosine_mean": {
        "label": "Negative Review Cosine",
        "direction": "higher",
    },
    "geval_mean": {
        "label": "G-Eval",
        "direction": "higher",
    },
    "deviation_mean": {
        "label": "Sentiment Deviation",
        "direction": "lower",
    },
    "latency_mean": {
        "label": "Latency",
        "direction": "lower",
    },
    "vader_mean": {
        "label": "Summary VADER",
        "direction": "neutral",
    },
}

POSITION_ORDER = ["top", "middle", "bottom"]
STRATEGY_ORDER = ["baseline", "cot", "repetition"]
STRATEGY_LABELS = {
    "baseline": "Baseline",
    "cot": "CoT",
    "repetition": "Repetition",
}
LINESTYLES = {
    "cot": "-",
    "repetition": "--",
}
MARKERS = {
    "cot": "o",
    "repetition": "s",
}


def safe_pct(numerator, denominator):
    denominator = np.where(np.abs(denominator) < 1e-12, np.nan, denominator)
    return (numerator / denominator) * 100.0


def compute_effect(value, baseline, direction):
    if direction == "higher":
        return safe_pct(value - baseline, baseline)
    elif direction == "lower":
        return safe_pct(baseline - value, baseline)
    elif direction == "neutral":
        return safe_pct(value - baseline, baseline)
    else:
        raise ValueError(f"Unknown direction: {direction}")


def prettify_model_name(name: str) -> str:
    return (
        name.replace("_", " ")
            .replace("qwen-2.5-7b-instruct", "Qwen-2.5-7B-Instruct")
            .replace("mistral-nemo", "Mistral-Nemo")
            .replace("deepseek-v3", "DeepSeek-V3")
    )


def load_summary_csvs(input_dir: Path) -> pd.DataFrame:
    csv_files = sorted(input_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in: {input_dir}")

    frames = []
    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(
                f"{csv_path.name} is missing required columns: {sorted(missing)}"
            )

        df = df.copy()
        df["model"] = csv_path.stem
        df["dataset_position"] = (
            df["dataset_position"]
            .astype(str)
            .str.strip()
            .str.lower()
            .replace({"end": "bottom"})
        )
        df["strategy"] = df["strategy"].astype(str).str.strip().str.lower()
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    data["model_pretty"] = data["model"].map(prettify_model_name)
    return data


def compute_percentage_effects(df: pd.DataFrame) -> pd.DataFrame:
    base = df[df["strategy"] == "baseline"].copy()
    if base.empty:
        raise ValueError("No baseline rows found.")

    merge_keys = ["model", "positive_count", "dataset_position"]

    baseline_cols = {
        metric: f"{metric}_baseline" for metric in METRICS.keys()
    }
    base = base[merge_keys + list(METRICS.keys())].rename(columns=baseline_cols)

    merged = df.merge(base, on=merge_keys, how="left")

    for metric, cfg in METRICS.items():
        baseline_col = f"{metric}_baseline"
        effect_col = f"{metric}_effect_pct"
        merged[effect_col] = compute_effect(
            merged[metric].to_numpy(dtype=float),
            merged[baseline_col].to_numpy(dtype=float),
            cfg["direction"],
        )

    baseline_mask = merged["strategy"] == "baseline"
    for metric in METRICS.keys():
        merged.loc[baseline_mask, f"{metric}_effect_pct"] = 0.0

    return merged


def make_long_effect_df(effects_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric, cfg in METRICS.items():
        effect_col = f"{metric}_effect_pct"
        tmp = effects_df[
            ["model", "model_pretty", "positive_count", "dataset_position", "strategy", effect_col]
        ].copy()
        tmp = tmp.rename(columns={effect_col: "effect_pct"})
        tmp["metric"] = metric
        tmp["metric_label"] = cfg["label"]
        tmp["direction"] = cfg["direction"]
        rows.append(tmp)

    long_df = pd.concat(rows, ignore_index=True)
    long_df["dataset_position"] = pd.Categorical(
        long_df["dataset_position"], categories=POSITION_ORDER, ordered=True
    )
    long_df["strategy"] = pd.Categorical(
        long_df["strategy"], categories=STRATEGY_ORDER, ordered=True
    )
    long_df = long_df.sort_values(
        ["metric", "model_pretty", "strategy", "positive_count", "dataset_position"]
    )
    return long_df


def aggregate_across_positions(long_df: pd.DataFrame) -> pd.DataFrame:
    return (
        long_df.groupby(
            ["model", "model_pretty", "positive_count", "strategy", "metric", "metric_label", "direction"],
            as_index=False
        )["effect_pct"]
        .mean()
    )


def get_model_colors(model_names):
    cmap = plt.get_cmap("tab10")
    return {model: cmap(i % 10) for i, model in enumerate(sorted(model_names))}


def plot_aggregate(long_agg: pd.DataFrame, output_dir: Path):
    models = sorted(long_agg["model_pretty"].unique())
    colors = get_model_colors(models)

    metrics = list(METRICS.keys())
    n_metrics = len(metrics)
    fig, axes = plt.subplots(n_metrics, 1, figsize=(14, 4.2 * n_metrics), sharex=True)
    if n_metrics == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        sub = long_agg[long_agg["metric"] == metric].copy()

        ax.axhline(0, color="black", linewidth=1.5, linestyle=":", label="Baseline (0%)")

        for model in models:
            for strategy in ["cot", "repetition"]:
                ss = sub[(sub["model_pretty"] == model) & (sub["strategy"] == strategy)]
                if ss.empty:
                    continue

                ax.plot(
                    ss["positive_count"],
                    ss["effect_pct"],
                    label=f"{model} - {STRATEGY_LABELS[strategy]}",
                    color=colors[model],
                    linestyle=LINESTYLES[strategy],
                    marker=MARKERS[strategy],
                    linewidth=2,
                    markersize=6,
                )

        label = sub["metric_label"].iloc[0]
        direction = sub["direction"].iloc[0]

        if direction == "higher":
            ylabel = "Improvement vs Baseline (%)"
        elif direction == "lower":
            ylabel = "Reduction vs Baseline (%)"
        else:
            ylabel = "Relative Change vs Baseline (%)"

        ax.set_title(f"{label} — mean effect across top/middle/bottom", fontsize=13, pad=10)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)

    axes[-1].set_xlabel("Number of Positive Reviews (x)")
    handles, labels = axes[0].get_legend_handles_labels()

    seen = set()
    uniq_handles, uniq_labels = [], []
    for h, l in zip(handles, labels):
        if l not in seen:
            uniq_handles.append(h)
            uniq_labels.append(l)
            seen.add(l)

    fig.legend(
        uniq_handles,
        uniq_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=False,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_path = output_dir / "all_models_aggregate_effects.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_by_position(long_df: pd.DataFrame, output_dir: Path):
    models = sorted(long_df["model_pretty"].unique())
    colors = get_model_colors(models)

    for metric, cfg in METRICS.items():
        fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True, sharex=True)
        metric_df = long_df[long_df["metric"] == metric].copy()

        for ax, position in zip(axes, POSITION_ORDER):
            sub = metric_df[metric_df["dataset_position"] == position].copy()

            ax.axhline(0, color="black", linewidth=1.5, linestyle=":", label="Baseline (0%)")

            for model in models:
                for strategy in ["cot", "repetition"]:
                    ss = sub[(sub["model_pretty"] == model) & (sub["strategy"] == strategy)]
                    if ss.empty:
                        continue

                    ax.plot(
                        ss["positive_count"],
                        ss["effect_pct"],
                        label=f"{model} - {STRATEGY_LABELS[strategy]}",
                        color=colors[model],
                        linestyle=LINESTYLES[strategy],
                        marker=MARKERS[strategy],
                        linewidth=2,
                        markersize=6,
                    )

            ax.set_title(position.capitalize())
            ax.set_xlabel("Positive Reviews (x)")
            ax.grid(True, alpha=0.25)

        if cfg["direction"] == "higher":
            ylab = "Improvement vs Baseline (%)"
        elif cfg["direction"] == "lower":
            ylab = "Reduction vs Baseline (%)"
        else:
            ylab = "Relative Change vs Baseline (%)"

        axes[0].set_ylabel(ylab)
        fig.suptitle(f"{cfg['label']} — per-position percentage effect", fontsize=14, y=1.02)

        handles, labels = axes[0].get_legend_handles_labels()
        seen = set()
        uniq_handles, uniq_labels = [], []
        for h, l in zip(handles, labels):
            if l not in seen:
                uniq_handles.append(h)
                uniq_labels.append(l)
                seen.add(l)

        fig.legend(
            uniq_handles,
            uniq_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.10),
            ncol=3,
            frameon=False,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.93])

        out_path = output_dir / f"{metric}_per_position_effects.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot CoT/Repetition percentage effects vs baseline from summary CSVs."
    )
    parser.add_argument(
        "input_dir",
        type=str,
        help="Directory containing model summary CSVs (e.g., DeepSeek-V3.csv, Mistral-Nemo.csv, Qwen-2.5-7B-Instruct.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="plots_output",
        help="Directory where plots and computed CSVs will be saved",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_summary_csvs(input_dir)
    effects_df = compute_percentage_effects(df)
    long_df = make_long_effect_df(effects_df)
    agg_df = aggregate_across_positions(long_df)

    long_df.to_csv(output_dir / "computed_effect_percentages_long.csv", index=False)
    agg_df.to_csv(output_dir / "computed_effect_percentages_aggregated.csv", index=False)

    plot_aggregate(agg_df, output_dir)
    plot_by_position(long_df, output_dir)

    print(f"Saved outputs to: {output_dir.resolve()}")
    print("Files created:")
    print("- computed_effect_percentages_long.csv")
    print("- computed_effect_percentages_aggregated.csv")
    print("- all_models_aggregate_effects.png")
    for metric in METRICS.keys():
        print(f"- {metric}_per_position_effects.png")


if __name__ == "__main__":
    main()