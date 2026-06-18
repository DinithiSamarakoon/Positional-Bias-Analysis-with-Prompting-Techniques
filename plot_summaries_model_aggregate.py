import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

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

STRATEGY_ORDER = ["baseline", "cot", "repetition"]
PLOT_STRATEGIES = ["cot", "repetition"]
STRATEGY_LABELS = {
    "baseline": "Baseline",
    "cot": "CoT",
    "repetition": "Repetition",
}


def safe_pct(numerator, denominator):
    denominator = np.where(np.abs(denominator) < 1e-12, np.nan, denominator)
    return (numerator / denominator) * 100.0


def compute_effect(value, baseline, direction):
    if direction == "higher":
        return safe_pct(value - baseline, baseline)
    if direction == "lower":
        return safe_pct(baseline - value, baseline)
    if direction == "neutral":
        return safe_pct(value - baseline, baseline)
    raise ValueError(f"Unknown direction: {direction}")


def prettify_model_name(name: str) -> str:
    return (
        name.replace("_", " ")
        .replace("qwen-2.5-7b-instruct", "Qwen-2.5-7B-Instruct")
        .replace("mistral-nemo", "Mistral-Nemo")
        .replace("deepseek-v3", "DeepSeek-V3")
    )


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def direction_to_ylabel(direction: str) -> str:
    if direction == "higher":
        return "Improvement vs Baseline (%)"
    if direction == "lower":
        return "Reduction vs Baseline (%)"
    return "Relative Change vs Baseline (%)"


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
    baseline_cols = {metric: f"{metric}_baseline" for metric in METRICS.keys()}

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
            [
                "model",
                "model_pretty",
                "positive_count",
                "dataset_position",
                "strategy",
                effect_col,
            ]
        ].copy()
        tmp = tmp.rename(columns={effect_col: "effect_pct"})
        tmp["metric"] = metric
        tmp["metric_label"] = cfg["label"]
        tmp["direction"] = cfg["direction"]
        rows.append(tmp)

    long_df = pd.concat(rows, ignore_index=True)
    long_df["strategy"] = pd.Categorical(
        long_df["strategy"], categories=STRATEGY_ORDER, ordered=True
    )
    long_df = long_df.sort_values(
        ["metric", "model_pretty", "strategy", "positive_count", "dataset_position"]
    )
    return long_df


def aggregate_overall(long_df: pd.DataFrame) -> pd.DataFrame:
    return (
        long_df.groupby(
            ["model", "model_pretty", "strategy", "metric", "metric_label", "direction"],
            as_index=False,
        )["effect_pct"]
        .mean()
    )


def lighten_color(color, amount=0.40):
    c = np.array(to_rgb(color))
    return tuple(c + (1 - c) * amount)


def darken_color(color, amount=0.12):
    c = np.array(to_rgb(color))
    return tuple(c * (1 - amount))


def get_model_base_colors(model_names):
    explicit = {
        "gemini": "#2e8b57",
        "gpt": "#1f77b4",
        "claude": "#9467bd",
        "mistral": "#d62728",
        "qwen": "#ff7f0e",
        "deepseek": "#17becf",
        "llama": "#8c564b",
    }

    cmap = plt.get_cmap("tab10")
    colors = {}
    fallback_idx = 0

    for model in sorted(model_names):
        model_lower = model.lower()
        matched = None
        for key, color in explicit.items():
            if key in model_lower:
                matched = color
                break
        if matched is None:
            matched = cmap(fallback_idx % 10)
            fallback_idx += 1
        colors[model] = matched

    return colors


def plot_metric_overall(metric_df: pd.DataFrame, metric_cfg: dict, output_dir: Path):
    metric_label = metric_cfg["label"]
    models = sorted(metric_df["model_pretty"].unique())
    base_colors = get_model_base_colors(models)

    width = 0.34
    x = np.arange(len(models), dtype=float)

    cot_vals = []
    repetition_vals = []
    cot_colors = []
    repetition_colors = []

    for model in models:
        model_rows = metric_df[metric_df["model_pretty"] == model]
        cot_value = model_rows.loc[model_rows["strategy"] == "cot", "effect_pct"]
        repetition_value = model_rows.loc[model_rows["strategy"] == "repetition", "effect_pct"]

        cot_vals.append(float(cot_value.iloc[0]) if not cot_value.empty else np.nan)
        repetition_vals.append(float(repetition_value.iloc[0]) if not repetition_value.empty else np.nan)

        base = base_colors[model]
        cot_colors.append(lighten_color(base, 0.40))
        repetition_colors.append(darken_color(base, 0.12))

    fig, ax = plt.subplots(figsize=(max(8, len(models) * 1.8), 5.5))

    ax.bar(
        x - width / 2,
        cot_vals,
        width=width,
        color=cot_colors,
        edgecolor="black",
        linewidth=0.5,
        zorder=3,
        label="CoT",
    )
    ax.bar(
        x + width / 2,
        repetition_vals,
        width=width,
        color=repetition_colors,
        edgecolor="black",
        linewidth=0.5,
        zorder=3,
        label="Repetition",
    )

    ax.axhline(0, color="black", linewidth=1.2, linestyle="--", zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_ylabel(direction_to_ylabel(metric_cfg["direction"]))
    ax.set_xlabel("Model")
    ax.set_title(f"{metric_label} — overall effect of CoT vs Repetition")
    ax.grid(axis="y", alpha=0.25, linestyle=":", zorder=0)
    ax.set_axisbelow(True)

    legend_handles = [
        Patch(facecolor="#d8d8d8", edgecolor="black", linewidth=0.5, label="Baseline = 0% reference line"),
        Patch(facecolor=lighten_color("#2e8b57", 0.40), edgecolor="black", linewidth=0.5, label="CoT = lighter model shade"),
        Patch(facecolor=darken_color("#2e8b57", 0.12), edgecolor="black", linewidth=0.5, label="Repetition = deeper model shade"),
    ]
    ax.legend(handles=legend_handles, frameon=False)

    fig.tight_layout()
    out_path = output_dir / f"{slugify(metric_df['metric'].iloc[0])}_overall_model_bars.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_all_metrics_overall(overall_df: pd.DataFrame, output_dir: Path):
    for metric, cfg in METRICS.items():
        metric_df = overall_df[
            (overall_df["metric"] == metric)
            & (overall_df["strategy"].isin(PLOT_STRATEGIES))
        ].copy()
        if metric_df.empty:
            continue
        plot_metric_overall(metric_df, cfg, output_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate summary metric effects across position and positive-review count, then plot CoT and repetition by model."
    )
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Directory containing one summary CSV per model.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("summary_plots"),
        help="Directory to save output figures.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = load_summary_csvs(args.input_dir)
    effects_df = compute_percentage_effects(df)
    long_df = make_long_effect_df(effects_df)
    overall_df = aggregate_overall(long_df)

    long_df.to_csv(args.output_dir / "computed_effect_percentages_long.csv", index=False)
    overall_df.to_csv(args.output_dir / "computed_effect_percentages_overall_by_model.csv", index=False)

    plot_all_metrics_overall(overall_df, args.output_dir)

    print(f"Saved outputs to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
