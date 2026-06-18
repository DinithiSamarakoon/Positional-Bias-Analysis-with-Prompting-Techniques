from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt


METRICS = [
    "sentiment_deviation",
    "expected_vader_score",
    "summary_vader_score",
    "negative_review_cosine_similarity",
    "geval_score",
    "latency_s",
    "output_words",
]

METRIC_LABELS: dict[str, str] = {
    "sentiment_deviation": "Sentiment Deviation",
    "expected_vader_score": "Expected VADER Score",
    "summary_vader_score": "Summary VADER Score",
    "negative_review_cosine_similarity": "Negative Review Cosine Similarity",
    "geval_score": "G-Eval Score",
    "latency_s": "Latency (s)",
    "output_words": "Output Length (words)",
}

STRATEGIES = ["baseline", "cot", "repetition"]
POSITIONS = ["top", "middle", "bottom"]

REQUIRED_DIMENSION_COLUMNS = {
    "model",
    "strategy",
    "dataset_position",
    "positive_review_count",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot metric-vs-positive-review-count comparisons using all relevant CSV files "
            "in a directory."
        ),
    )
    parser.add_argument(
        "--input-dir",
        default="experiment_outputs",
        help="Directory containing CSV files to analyze.",
    )
    parser.add_argument(
        "--save-dir",
        default="",
        help="Directory to save plots and aggregated CSV. Defaults to input-dir/plots_compare_<timestamp>.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search for CSV files recursively under input-dir.",
    )
    parser.add_argument(
        "--metrics",
        nargs="*",
        default=[],
        help=(
            "Optional subset of metrics to plot. "
            "Available: sentiment_deviation expected_vader_score summary_vader_score "
            "negative_review_cosine_similarity geval_score latency_s output_words"
        ),
    )
    return parser.parse_args()


def _to_float(value: str | None) -> float | None:
    if value in {None, "", "-"}:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value: str | None) -> int | None:
    if value in {None, ""}:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _normalize_position(raw: str | None) -> str:
    if not raw:
        return ""
    value = raw.strip().lower()
    if value == "end":
        return "bottom"
    return value


def _load_csv(path: Path) -> tuple[list[dict], set[str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        columns = set(reader.fieldnames or [])

    return rows, columns


def _discover_csv_files(folder: Path, recursive: bool) -> list[Path]:
    pattern = "**/*.csv" if recursive else "*.csv"
    return sorted(path for path in folder.glob(pattern) if path.is_file())


def _is_usable_detailed_csv(columns: set[str], requested_metrics: list[str]) -> bool:
    if not REQUIRED_DIMENSION_COLUMNS.issubset(columns):
        return False

    if requested_metrics:
        return any(metric in columns for metric in requested_metrics)

    return any(metric in columns for metric in METRICS)


def _collect_records(csv_files: list[Path], requested_metrics: list[str]) -> tuple[list[dict], list[Path], list[Path]]:
    records: list[dict] = []
    used_files: list[Path] = []
    skipped_files: list[Path] = []

    active_metrics = requested_metrics if requested_metrics else list(METRICS)

    for csv_path in csv_files:
        rows, columns = _load_csv(csv_path)
        if not _is_usable_detailed_csv(columns, active_metrics):
            skipped_files.append(csv_path)
            continue

        used_files.append(csv_path)
        for row in rows:
            model = (row.get("model") or "").strip()
            strategy = (row.get("strategy") or "").strip().lower()
            dataset_position = _normalize_position(row.get("dataset_position"))
            positive_review_count = _to_int(row.get("positive_review_count"))

            if not model:
                continue
            if strategy not in STRATEGIES:
                continue
            if dataset_position not in POSITIONS:
                continue
            if positive_review_count is None:
                continue

            for metric in active_metrics:
                value = _to_float(row.get(metric))
                if value is None:
                    continue
                records.append(
                    {
                        "model": model,
                        "strategy": strategy,
                        "dataset_position": dataset_position,
                        "positive_review_count": positive_review_count,
                        "metric": metric,
                        "value": value,
                    }
                )

    return records, used_files, skipped_files


def _aggregate_records(records: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str, str, int, str], list[float]] = {}
    for record in records:
        key = (
            record["model"],
            record["strategy"],
            record["dataset_position"],
            record["positive_review_count"],
            record["metric"],
        )
        grouped.setdefault(key, []).append(record["value"])

    aggregated_rows: list[dict] = []
    for (model, strategy, dataset_position, positive_review_count, metric), values in sorted(grouped.items()):
        aggregated_rows.append(
            {
                "model": model,
                "strategy": strategy,
                "dataset_position": dataset_position,
                "positive_review_count": positive_review_count,
                "metric": metric,
                "mean_value": mean(values),
                "n": len(values),
            }
        )

    return aggregated_rows


def _write_aggregated_csv(aggregated_rows: list[dict], output_path: Path):
    fieldnames = [
        "model",
        "strategy",
        "dataset_position",
        "positive_review_count",
        "metric",
        "mean_value",
        "n",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in aggregated_rows:
            writer.writerow(
                {
                    "model": row["model"],
                    "strategy": row["strategy"],
                    "dataset_position": row["dataset_position"],
                    "positive_review_count": row["positive_review_count"],
                    "metric": row["metric"],
                    "mean_value": round(row["mean_value"], 6),
                    "n": row["n"],
                }
            )


def _sanitize_name(name: str) -> str:
    safe = name.lower().replace(" ", "_").replace("/", "_").replace("\\", "_")
    return "".join(char for char in safe if char.isalnum() or char in {"_", "-"})


def _save_figure(path: Path):
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close()


def _collect_legend_entries(axes_list) -> tuple[list, list[str]]:
    entries: dict[str, object] = {}
    for axis in axes_list:
        handles, labels = axis.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            if label and label not in entries:
                entries[label] = handle
    labels = list(entries.keys())
    handles = [entries[label] for label in labels]
    return handles, labels


def _build_color_map(labels: list[str], cmap_name: str = "tab20") -> dict[str, tuple]:
    cmap = plt.get_cmap(cmap_name)
    colors = getattr(cmap, "colors", None)
    if not colors:
        colors = [cmap(index / max(1, len(labels) - 1)) for index in range(len(labels))]
    return {label: colors[index % len(colors)] for index, label in enumerate(labels)}


def _plot_metric_comparison(aggregated_rows: list[dict], metric: str, save_dir: Path):
    metric_rows = [row for row in aggregated_rows if row["metric"] == metric]
    if not metric_rows:
        return False

    models = sorted({row["model"] for row in metric_rows})
    if not models:
        return False
    model_colors = _build_color_map(models, cmap_name="tab20")

    fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(18, 12), sharex=True, sharey=True)

    for strategy_index, strategy in enumerate(STRATEGIES):
        for position_index, position in enumerate(POSITIONS):
            axis = axes[strategy_index][position_index]
            subset = [
                row
                for row in metric_rows
                if row["strategy"] == strategy and row["dataset_position"] == position
            ]

            for model in models:
                points = sorted(
                    (
                        (row["positive_review_count"], row["mean_value"])
                        for row in subset
                        if row["model"] == model
                    ),
                    key=lambda point: point[0],
                )
                if not points:
                    continue
                x_values = [point[0] for point in points]
                y_values = [point[1] for point in points]
                axis.plot(
                    x_values,
                    y_values,
                    marker="o",
                    linewidth=1.8,
                    alpha=0.9,
                    label=model,
                    color=model_colors[model],
                )

            axis.grid(True, alpha=0.25)
            axis.set_title(f"{strategy.upper()} | {position.upper()}")

            if strategy_index == len(STRATEGIES) - 1:
                axis.set_xlabel("Positive Review Count")
            if position_index == 0:
                axis.set_ylabel(METRIC_LABELS.get(metric, metric))
            axis_legend_handles, _ = axis.get_legend_handles_labels()
            if axis_legend_handles:
                axis.legend(title="Model", loc="best", fontsize=7, title_fontsize=8, framealpha=0.9)

    fig.suptitle(f"{METRIC_LABELS.get(metric, metric)} vs Positive Review Count", fontsize=14)
    _save_figure(save_dir / f"comparison_{metric}.png")
    return True


def _plot_model_overview(aggregated_rows: list[dict], model: str, metric: str, save_dir: Path):
    rows = [row for row in aggregated_rows if row["model"] == model and row["metric"] == metric]
    if not rows:
        return False
    strategy_colors = _build_color_map(STRATEGIES, cmap_name="tab10")

    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(18, 5), sharex=True, sharey=True)
    for position_index, position in enumerate(POSITIONS):
        axis = axes[position_index]
        for strategy in STRATEGIES:
            points = sorted(
                (
                    (row["positive_review_count"], row["mean_value"])
                    for row in rows
                    if row["dataset_position"] == position and row["strategy"] == strategy
                ),
                key=lambda point: point[0],
            )
            if not points:
                continue
            x_values = [point[0] for point in points]
            y_values = [point[1] for point in points]
            axis.plot(
                x_values,
                y_values,
                marker="o",
                linewidth=1.8,
                alpha=0.9,
                label=strategy,
                color=strategy_colors[strategy],
            )

        axis.grid(True, alpha=0.25)
        axis.set_title(position.upper())
        axis.set_xlabel("Positive Review Count")
        if position_index == 0:
            axis.set_ylabel(METRIC_LABELS.get(metric, metric))
        axis_legend_handles, _ = axis.get_legend_handles_labels()
        if axis_legend_handles:
            axis.legend(title="Strategy", loc="best", fontsize=8, title_fontsize=9, framealpha=0.9)

    fig.suptitle(f"{model} | {METRIC_LABELS.get(metric, metric)}", fontsize=14)
    output_name = f"model_{_sanitize_name(model)}_{metric}.png"
    _save_figure(save_dir / output_name)
    return True


def _plot_baseline_position_effect(aggregated_rows: list[dict], metric: str, save_dir: Path):
    rows = [
        row
        for row in aggregated_rows
        if row["metric"] == metric and row["strategy"] == "baseline"
    ]
    if not rows:
        return False

    models = sorted({row["model"] for row in rows})
    if not models:
        return False

    ncols = 2
    nrows = (len(models) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(8 * ncols, 4.5 * nrows),
        sharex=True,
        sharey=True,
    )

    if hasattr(axes, "flatten"):
        axes_flat = list(axes.flatten())
    else:
        axes_flat = [axes]

    position_colors = _build_color_map(POSITIONS, cmap_name="tab10")
    used_axes = []

    for model_index, model in enumerate(models):
        axis = axes_flat[model_index]
        used_axes.append(axis)
        model_rows = [row for row in rows if row["model"] == model]

        for position in POSITIONS:
            points = sorted(
                (
                    (row["positive_review_count"], row["mean_value"])
                    for row in model_rows
                    if row["dataset_position"] == position
                ),
                key=lambda point: point[0],
            )
            if not points:
                continue

            x_values = [point[0] for point in points]
            y_values = [point[1] for point in points]
            axis.plot(
                x_values,
                y_values,
                marker="o",
                linewidth=1.8,
                alpha=0.92,
                label=position,
                color=position_colors[position],
            )

        axis.grid(True, alpha=0.25)
        axis.set_title(model)
        axis.set_xlabel("Positive Review Count")
        if model_index % ncols == 0:
            axis.set_ylabel(METRIC_LABELS.get(metric, metric))

    for axis in axes_flat[len(models) :]:
        axis.axis("off")

    legend_handles, legend_labels = _collect_legend_entries(used_axes)
    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            title="Dataset Position",
            loc="upper center",
            ncol=len(POSITIONS),
            fontsize=8,
            title_fontsize=9,
            framealpha=0.9,
        )

    fig.suptitle(
        f"Baseline Position Effect | {METRIC_LABELS.get(metric, metric)}",
        fontsize=14,
        y=1.02,
    )
    output_name = f"baseline_position_effect_{metric}.png"
    _save_figure(save_dir / output_name)
    return True


def main():
    args = parse_args()
    input_dir = Path(args.input_dir).resolve()

    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist or is not a folder: {input_dir}")

    requested_metrics = [metric for metric in args.metrics if metric in METRICS]
    unknown_metrics = [metric for metric in args.metrics if metric not in METRICS]
    if unknown_metrics:
        print(f"Ignoring unknown metrics: {', '.join(unknown_metrics)}")

    csv_files = _discover_csv_files(input_dir, recursive=args.recursive)
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in: {input_dir}")

    if args.save_dir:
        save_dir = Path(args.save_dir).resolve()
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = input_dir / f"plots_compare_{timestamp}"
    save_dir.mkdir(parents=True, exist_ok=True)

    records, used_files, skipped_files = _collect_records(csv_files, requested_metrics=requested_metrics)
    if not records:
        raise RuntimeError(
            "No usable rows found. Ensure directory contains detailed experiment CSV files with columns: "
            "model, strategy, dataset_position, positive_review_count, and metric columns."
        )

    aggregated_rows = _aggregate_records(records)
    aggregated_csv_path = save_dir / "aggregated_metric_comparison.csv"
    _write_aggregated_csv(aggregated_rows, aggregated_csv_path)

    metrics_to_plot = sorted({row["metric"] for row in aggregated_rows})
    model_names = sorted({row["model"] for row in aggregated_rows})

    generated_plot_count = 0
    for metric in metrics_to_plot:
        if _plot_metric_comparison(aggregated_rows, metric, save_dir):
            generated_plot_count += 1
        if _plot_baseline_position_effect(aggregated_rows, metric, save_dir):
            generated_plot_count += 1
        for model in model_names:
            if _plot_model_overview(aggregated_rows, model, metric, save_dir):
                generated_plot_count += 1

    print("Comparison visualization complete")
    print(f"Input directory: {input_dir}")
    print(f"CSV files found: {len(csv_files)}")
    print(f"CSV files used: {len(used_files)}")
    print(f"CSV files skipped: {len(skipped_files)}")
    if skipped_files:
        print("Skipped files (schema mismatch):")
        for path in skipped_files:
            print(f"- {path.name}")
    print(f"Aggregated comparison CSV: {aggregated_csv_path}")
    print(f"Plots generated: {generated_plot_count}")
    print(f"Saved plots in: {save_dir}")


if __name__ == "__main__":
    main()