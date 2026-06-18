from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean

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
            "Analyze experiment CSV files and generate a written report with trends, "
            "position effects, and conclusions."
        ),
    )
    parser.add_argument(
        "--input-dir",
        default="experiment_outputs",
        help="Directory containing CSV files to analyze.",
    )
    parser.add_argument(
        "--output-report",
        default="",
        help=(
            "Optional path for the generated markdown report. "
            "Defaults to input-dir/analysis_report_<timestamp>.md"
        ),
    )
    parser.add_argument(
        "--output-aggregated-csv",
        default="",
        help=(
            "Optional path for aggregated results CSV. "
            "Defaults to the report folder with name analysis_aggregated_metrics.csv"
        ),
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
            "Optional subset of metrics to include. "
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


def _mean_by(rows: list[dict], keys: tuple[str, ...], value_key: str = "mean_value") -> dict[tuple, float]:
    grouped: dict[tuple, list[float]] = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        grouped.setdefault(key, []).append(float(row[value_key]))
    return {key: mean(values) for key, values in grouped.items()}


def _format_float(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def _summarize_strategy_trends(aggregated_rows: list[dict], metrics_to_plot: list[str]) -> list[str]:
    lines: list[str] = []
    for metric in metrics_to_plot:
        rows = [row for row in aggregated_rows if row["metric"] == metric]
        if not rows:
            continue

        strategy_means = _mean_by(rows, ("strategy",))
        ordered = sorted(strategy_means.items(), key=lambda item: item[1], reverse=True)
        summary = ", ".join(f"{strategy}={_format_float(value)}" for (strategy,), value in ordered)
        lines.append(f"- {METRIC_LABELS.get(metric, metric)}: {summary}")
    return lines


def _summarize_position_effects(aggregated_rows: list[dict], metrics_to_plot: list[str]) -> tuple[list[str], dict[str, float], dict[str, float]]:
    lines: list[str] = []
    metric_spread_tracker: dict[str, list[float]] = {}
    model_spread_tracker: dict[str, list[float]] = {}

    for metric in metrics_to_plot:
        baseline_rows = [
            row
            for row in aggregated_rows
            if row["metric"] == metric and row["strategy"] == "baseline"
        ]
        if not baseline_rows:
            continue

        models = sorted({row["model"] for row in baseline_rows})
        lines.append(f"- {METRIC_LABELS.get(metric, metric)}")
        for model in models:
            rows = [row for row in baseline_rows if row["model"] == model]
            position_means = _mean_by(rows, ("dataset_position",))
            ordered = [
                (position, position_means[(position,)])
                for position in POSITIONS
                if (position,) in position_means
            ]
            if not ordered:
                continue

            values = [value for _, value in ordered]
            spread = max(values) - min(values)
            metric_spread_tracker.setdefault(metric, []).append(spread)
            model_spread_tracker.setdefault(model, []).append(spread)

            detail = ", ".join(
                f"{position}={_format_float(value)}" for position, value in ordered
            )
            lines.append(f"  - {model}: {detail} (spread={_format_float(spread)})")

    avg_metric_spread = {
        metric: mean(spreads)
        for metric, spreads in metric_spread_tracker.items()
        if spreads
    }
    avg_model_spread = {
        model: mean(spreads)
        for model, spreads in model_spread_tracker.items()
        if spreads
    }

    return lines, avg_metric_spread, avg_model_spread


def _summarize_positive_count_trends(aggregated_rows: list[dict], metrics_to_plot: list[str]) -> tuple[list[str], dict[str, float]]:
    lines: list[str] = []
    magnitude_tracker: dict[str, list[float]] = {}

    for metric in metrics_to_plot:
        rows = [row for row in aggregated_rows if row["metric"] == metric]
        if not rows:
            continue

        deltas: list[float] = []
        grouped: dict[tuple[str, str, str], list[tuple[int, float]]] = {}
        for row in rows:
            key = (row["model"], row["strategy"], row["dataset_position"])
            grouped.setdefault(key, []).append((row["positive_review_count"], row["mean_value"]))

        for key, points in grouped.items():
            sorted_points = sorted(points, key=lambda point: point[0])
            if len(sorted_points) < 2:
                continue
            first_x, first_y = sorted_points[0]
            last_x, last_y = sorted_points[-1]
            if last_x == first_x:
                continue
            delta = last_y - first_y
            deltas.append(delta)

        if not deltas:
            continue

        avg_delta = mean(deltas)
        avg_abs_delta = mean(abs(value) for value in deltas)
        magnitude_tracker[metric] = avg_abs_delta
        direction = "upward" if avg_delta > 0 else "downward" if avg_delta < 0 else "flat"
        lines.append(
            f"- {METRIC_LABELS.get(metric, metric)}: average delta={_format_float(avg_delta)} "
            f"({direction}), average absolute delta={_format_float(avg_abs_delta)}"
        )

    return lines, magnitude_tracker


def _build_conclusions(
    aggregated_rows: list[dict],
    metrics_to_plot: list[str],
    avg_metric_spread: dict[str, float],
    avg_model_spread: dict[str, float],
    trend_magnitude: dict[str, float],
) -> list[str]:
    lines: list[str] = []

    strategy_wins = Counter()
    for metric in metrics_to_plot:
        rows = [row for row in aggregated_rows if row["metric"] == metric]
        if not rows:
            continue
        strategy_means = _mean_by(rows, ("strategy",))
        if not strategy_means:
            continue
        winning_strategy = max(strategy_means.items(), key=lambda item: item[1])[0][0]
        strategy_wins[winning_strategy] += 1

    if strategy_wins:
        strategy, wins = strategy_wins.most_common(1)[0]
        lines.append(
            f"- Across metrics, {strategy} most frequently has the highest average value "
            f"({wins}/{len(metrics_to_plot)} metrics)."
        )

    if avg_metric_spread:
        sensitive_metric, spread = max(avg_metric_spread.items(), key=lambda item: item[1])
        stable_metric, stable_spread = min(avg_metric_spread.items(), key=lambda item: item[1])
        lines.append(
            f"- Baseline position sensitivity is strongest for {METRIC_LABELS.get(sensitive_metric, sensitive_metric)} "
            f"(avg spread={_format_float(spread)}), while {METRIC_LABELS.get(stable_metric, stable_metric)} "
            f"is comparatively stable (avg spread={_format_float(stable_spread)})."
        )

    if avg_model_spread:
        sensitive_model, spread = max(avg_model_spread.items(), key=lambda item: item[1])
        stable_model, stable_spread = min(avg_model_spread.items(), key=lambda item: item[1])
        lines.append(
            f"- By baseline position effect, {sensitive_model} is the most position-sensitive model "
            f"(avg spread={_format_float(spread)}), while {stable_model} is the most position-stable "
            f"(avg spread={_format_float(stable_spread)})."
        )

    if trend_magnitude:
        strongest_trend_metric, magnitude = max(trend_magnitude.items(), key=lambda item: item[1])
        weakest_trend_metric, weakest_magnitude = min(trend_magnitude.items(), key=lambda item: item[1])
        lines.append(
            f"- Varying positive-review count changes {METRIC_LABELS.get(strongest_trend_metric, strongest_trend_metric)} "
            f"the most on average (|delta|={_format_float(magnitude)}), and "
            f"{METRIC_LABELS.get(weakest_trend_metric, weakest_trend_metric)} the least "
            f"(|delta|={_format_float(weakest_magnitude)})."
        )

    lines.append(
        "- Interpretation note: this report is descriptive (higher/lower comparisons) and does not assume that higher is always better for every metric."
    )

    return lines


def _build_report_text(
    input_dir: Path,
    csv_files: list[Path],
    used_files: list[Path],
    skipped_files: list[Path],
    aggregated_rows: list[dict],
    metrics_to_plot: list[str],
) -> str:
    models = sorted({row["model"] for row in aggregated_rows})
    positive_counts = sorted({row["positive_review_count"] for row in aggregated_rows})

    strategy_lines = _summarize_strategy_trends(aggregated_rows, metrics_to_plot)
    position_lines, avg_metric_spread, avg_model_spread = _summarize_position_effects(aggregated_rows, metrics_to_plot)
    trend_lines, trend_magnitude = _summarize_positive_count_trends(aggregated_rows, metrics_to_plot)
    conclusion_lines = _build_conclusions(
        aggregated_rows,
        metrics_to_plot,
        avg_metric_spread,
        avg_model_spread,
        trend_magnitude,
    )

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines: list[str] = []
    lines.append("# Experiment Results Analysis")
    lines.append("")
    lines.append(f"Generated: {timestamp}")
    lines.append("")
    lines.append("## Data Scope")
    lines.append(f"- Input directory: {input_dir}")
    lines.append(f"- CSV files discovered: {len(csv_files)}")
    lines.append(f"- CSV files used: {len(used_files)}")
    lines.append(f"- CSV files skipped: {len(skipped_files)}")
    if skipped_files:
        lines.append("- Skipped files:")
        for path in skipped_files:
            lines.append(f"  - {path.name}")
    lines.append(f"- Models: {', '.join(models) if models else 'N/A'}")
    lines.append(
        f"- Positive review counts: {', '.join(str(count) for count in positive_counts) if positive_counts else 'N/A'}"
    )
    lines.append(f"- Metrics analyzed: {', '.join(METRIC_LABELS.get(metric, metric) for metric in metrics_to_plot)}")
    lines.append("")

    lines.append("## Cross-Strategy Trends")
    lines.extend(strategy_lines if strategy_lines else ["- No strategy trend data available."])
    lines.append("")

    lines.append("## Baseline Position Effects (Top vs Middle vs Bottom)")
    lines.extend(position_lines if position_lines else ["- No baseline position-effect data available."])
    lines.append("")

    lines.append("## Positive-Count Trends")
    lines.extend(trend_lines if trend_lines else ["- No positive-count trend data available."])
    lines.append("")

    lines.append("## Conclusions and Discussion")
    lines.extend(conclusion_lines if conclusion_lines else ["- No conclusions could be computed."])
    lines.append("")

    return "\n".join(lines)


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

    records, used_files, skipped_files = _collect_records(csv_files, requested_metrics=requested_metrics)
    if not records:
        raise RuntimeError(
            "No usable rows found. Ensure directory contains detailed experiment CSV files with columns: "
            "model, strategy, dataset_position, positive_review_count, and metric columns."
        )

    aggregated_rows = _aggregate_records(records)
    metrics_to_plot = sorted({row["metric"] for row in aggregated_rows})

    if args.output_report:
        report_path = Path(args.output_report).resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = input_dir / f"analysis_report_{timestamp}.md"

    if args.output_aggregated_csv:
        aggregated_csv_path = Path(args.output_aggregated_csv).resolve()
        aggregated_csv_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        aggregated_csv_path = report_path.parent / "analysis_aggregated_metrics.csv"

    _write_aggregated_csv(aggregated_rows, aggregated_csv_path)

    report_text = _build_report_text(
        input_dir=input_dir,
        csv_files=csv_files,
        used_files=used_files,
        skipped_files=skipped_files,
        aggregated_rows=aggregated_rows,
        metrics_to_plot=metrics_to_plot,
    )
    report_path.write_text(report_text, encoding="utf-8")

    print("Experiment analysis complete")
    print(f"Input directory: {input_dir}")
    print(f"CSV files found: {len(csv_files)}")
    print(f"CSV files used: {len(used_files)}")
    print(f"CSV files skipped: {len(skipped_files)}")
    print(f"Aggregated analysis CSV: {aggregated_csv_path}")
    print(f"Analysis report: {report_path}")


if __name__ == "__main__":
    main()
