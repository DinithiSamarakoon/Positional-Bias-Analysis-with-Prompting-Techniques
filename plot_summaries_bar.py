import argparse
import math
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
    long_df["dataset_position"] = pd.Categorical(
        long_df["dataset_position"],
        categories=POSITION_ORDER,
        ordered=True,
    )
    long_df["strategy"] = pd.Categorical(
        long_df["strategy"],
        categories=STRATEGY_ORDER,
        ordered=True,
    )
    long_df = long_df.sort_values(
        ["metric", "model_pretty", "strategy", "positive_count", "dataset_position"]
    )
    return long_df


def aggregate_across_positions(long_df: pd.DataFrame) -> pd.DataFrame:
    return (
        long_df.groupby(
            [
                "model",
                "model_pretty",
                "positive_count",
                "strategy",
                "metric",
                "metric_label",
                "direction",
            ],
            as_index=False,
        )["effect_pct"]
        .mean()
    )


def lighten_color(color, amount=0.35):
    c = np.array(to_rgb(color))
    return tuple(c + (1 - c) * amount)


def darken_color(color, amount=0.18):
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


def get_strategy_colors_for_model(model_color):
    return {
        "baseline": "#b8b8b8",
        "cot": lighten_color(model_color, 0.40),
        "repetition": darken_color(model_color, 0.12),
    }


def prepare_bar_pivot(df: pd.DataFrame) -> pd.DataFrame:
    pivot = (
        df.pivot_table(
            index="positive_count",
            columns="strategy",
            values="effect_pct",
            aggfunc="mean",
        )
        .reindex(columns=STRATEGY_ORDER)
        .sort_index()
    )
    return pivot


def draw_grouped_bars(ax, pivot: pd.DataFrame, colors: dict, show_legend=False):
    x = np.arange(len(pivot.index), dtype=float)
    width = 0.24
    offsets = {
        "baseline": -width,
        "cot": 0.0,
        "repetition": width,
    }

    for strategy in STRATEGY_ORDER:
        values = pivot[strategy].fillna(0.0).to_numpy(dtype=float)
        ax.bar(
            x + offsets[strategy],
            values,
            width=width,
            color=colors[strategy],
            edgecolor="black",
            linewidth=0.4,
            label=STRATEGY_LABELS[strategy] if show_legend else None,
            zorder=3,
        )

    ax.axhline(0, color="black", linewidth=1.2, linestyle="--", zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in pivot.index])
    ax.grid(axis="y", alpha=0.25, linestyle=":", zorder=0)
    ax.set_axisbelow(True)


def plot_aggregate_bars(long_agg: pd.DataFrame, output_dir: Path):
    models = sorted(long_agg["model_pretty"].unique())
    base_colors = get_model_base_colors(models)

    n_models = len(models)
    ncols = 2 if n_models > 1 else 1
    nrows = math.ceil(n_models / ncols)

    for metric, cfg in METRICS.items():
        metric_df = long_agg[long_agg["metric"] == metric].copy()

        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(7.2 * ncols, 4.2 * nrows),
            sharey=True,
            constrained_layout=True,
        )
        axes = np.atleast_1d(axes).ravel()

        for ax, model in zip(axes, models):
            sub = metric_df[metric_df["model_pretty"] == model].copy()
            pivot = prepare_bar_pivot(sub)
            strategy_colors = get_strategy_colors_for_model(base_colors[model])

            draw_grouped_bars(ax, pivot, strategy_colors)
            ax.set_title(model, fontsize=11, pad=8)
            ax.set_xlabel("Number of Positive Reviews (x)")

        for ax in axes[len(models):]:
            ax.set_visible(False)

        ylabel = direction_to_ylabel(cfg["direction"])
        for row_start in range(0, len(axes), ncols):
            if row_start < len(axes):
                axes[row_start].set_ylabel(ylabel)

        legend_handles = [
            Patch(facecolor="#b8b8b8", edgecolor="black", linewidth=0.4, label="Baseline"),
            Patch(facecolor=lighten_color("#2e8b57", 0.40), edgecolor="black", linewidth=0.4, label="CoT (lighter model shade)"),
            Patch(facecolor=darken_color("#2e8b57", 0.12), edgecolor="black", linewidth=0.4, label="Repetition (deeper model shade)"),
        ]
        fig.legend(
            handles=legend_handles,
            loc="upper center",
            ncol=3,
            frameon=False,
            bbox_to_anchor=(0.5, 1.02),
        )

        fig.suptitle(
            f"{cfg['label']} — mean effect across top/middle/bottom",
            fontsize=14,
            y=1.06,
        )

        out_path = output_dir / f"{slugify(metric)}_aggregate_bars.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)


def plot_by_position_bars(long_df: pd.DataFrame, output_dir: Path):
    models = sorted(long_df["model_pretty"].unique())
    base_colors = get_model_base_colors(models)

    for metric, cfg in METRICS.items():
        metric_df = long_df[long_df["metric"] == metric].copy()

        nrows = len(models)
        ncols = len(POSITION_ORDER)

        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(5.3 * ncols, 3.6 * nrows),
            sharey=True,
            sharex=False,
            constrained_layout=True,
        )

        if nrows == 1 and ncols == 1:
            axes = np.array([[axes]])
        elif nrows == 1:
            axes = np.array([axes])
        elif ncols == 1:
            axes = np.array([[ax] for ax in axes])

        for r, model in enumerate(models):
            strategy_colors = get_strategy_colors_for_model(base_colors[model])

            for c, position in enumerate(POSITION_ORDER):
                ax = axes[r, c]
                sub = metric_df[
                    (metric_df["model_pretty"] == model)
                    & (metric_df["dataset_position"] == position)
                ].copy()

                if sub.empty:
                    ax.set_visible(False)
                    continue

                pivot = prepare_bar_pivot(sub)
                draw_grouped_bars(ax, pivot, strategy_colors)

                if r == 0:
                    ax.set_title(position.capitalize(), fontsize=11, pad=8)

                if c == 0:
                    ax.set_ylabel(f"{model}\n{direction_to_ylabel(cfg['direction'])}")
                else:
                    ax.set_ylabel("")

                if r == nrows - 1:
                    ax.set_xlabel("Number of Positive Reviews (x)")
                else:
                    ax.set_xlabel("")

        legend_handles = [
            Patch(facecolor="#b8b8b8", edgecolor="black", linewidth=0.4, label="Baseline"),
            Patch(facecolor=lighten_color("#2e8b57", 0.40), edgecolor="black", linewidth=0.4, label="CoT (lighter model shade)"),
            Patch(facecolor=darken_color("#2e8b57", 0.12), edgecolor="black", linewidth=0.4, label="Repetition (deeper model shade)"),
        ]
        fig.legend(
            handles=legend_handles,
            loc="upper center",
            ncol=3,
            frameon=False,
            bbox_to_anchor=(0.5, 1.02),
        )

        fig.suptitle(
            f"{cfg['label']} — effect by dataset position",
            fontsize=14,
            y=1.05,
        )

        out_path = output_dir / f"{slugify(metric)}_by_position_bars.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot summary metric effects vs baseline using grouped bar charts."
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
    long_agg = aggregate_across_positions(long_df)

    plot_aggregate_bars(long_agg, args.output_dir)
    plot_by_position_bars(long_df, args.output_dir)

    print(f"Saved plots to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()