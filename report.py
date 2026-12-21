# Build comparison reports from an existing tuning session; no training or generation runs here.
# runs.json identifies the runs, whose saved settings, statistics, metrics, and samples
# supply the report. Save the summary table, plots, and combined samples in the session folder.
# Run paths in runs.json are relative to the project root, two levels above tuning/001.
"""Summarise a tuning session with: python report.py --session tuning/001."""

import argparse
import csv
import json
import math
from pathlib import Path
import re


# Turn one runs.json entry into a summary row using its saved configuration, stats,
# and metrics. Retain requested settings when files are missing; find the best validation
# checkpoint and only report final losses when metrics reach the recorded completion step.
def summarise_run(run, project_directory):
    row = {
        "rank": "",
        "run_name": Path(run["run_directory"]).name if run["run_directory"] else "",
        "run_directory": run["run_directory"],
        "status": run["status"],
    }
    # Keep requested settings even if training never created a run folder.
    for flag, value in run["configuration"].items():
        row[flag.removeprefix("--").replace("-", "_").upper()] = value

    if not run["run_directory"]:
        return row
    run_directory = project_directory / run["run_directory"]
    for filename in ("config.json", "run_stats.json"):
        path = run_directory / filename
        if path.exists():
            # Saved configuration includes effective defaults and overrides.
            row.update(json.loads(path.read_text(encoding="utf-8")))

    metrics_path = run_directory / "metrics.csv"
    if metrics_path.exists():
        with metrics_path.open(newline="", encoding="utf-8") as file:
            metrics = list(csv.DictReader(file))
        if metrics:
            best = min(metrics, key=lambda metric: float(metric["validation_loss"]))
            row["best_step"] = int(best["step"])
            row["best_train_loss"] = float(best["train_loss"])
            row["best_validation_loss"] = float(best["validation_loss"])
            # Early-stopped runs finish at completed_steps; older runs use NUM_STEPS.
            # Leave final losses blank if metrics do not reach that expected final step.
            final = metrics[-1]
            if int(final["step"]) == row.get("completed_steps", row.get("NUM_STEPS")):
                row["final_train_loss"] = float(final["train_loss"])
                row["final_validation_loss"] = float(final["validation_loss"])
    return row


# Write summary.csv with one row per session run, including failed and pending runs.
# Rank completed runs with validation metrics by lowest best loss, leaving others unranked.
# Collect settings columns across all rows, keep result columns at the end, and return the path.
def write_summary(session_directory):
    session_directory = Path(session_directory).resolve()
    project_directory = session_directory.parent.parent
    runs = json.loads((session_directory / "runs.json").read_text(encoding="utf-8"))
    rows = [summarise_run(run, project_directory) for run in runs]

    # Rank completed runs first; retain other runs in their original order.
    rows.sort(key=lambda row: (
        0 if row["status"] == "completed" and "best_validation_loss" in row else 1,
        row["best_validation_loss"]
        if row["status"] == "completed" and "best_validation_loss" in row else float("inf"),
    ))
    rank = 0
    for row in rows:
        if row["status"] == "completed" and "best_validation_loss" in row:
            rank += 1
            row["rank"] = rank

    columns = ["rank", "run_name", "run_directory", "status"]
    result_columns = [
        "completed_steps", "stopped_early",
        "parameter_count", "training_tokens_processed", "training_duration_seconds",
        "best_training_tokens_processed", "best_training_duration_seconds",
        "best_step", "best_train_loss", "best_validation_loss",
        "final_train_loss", "final_validation_loss",
    ]
    for row in rows:
        for name in row:
            if name not in columns and name not in result_columns:
                columns.append(name)
    columns.extend(result_columns)

    summary_path = session_directory / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return summary_path


# Read each run's metrics.csv and save loss_curves.png with training and validation
# loss against step in separate panels. Match each run's colour across both panels,
# label incomplete runs, skip missing/empty metrics, and return the saved image path.
def plot_loss_curves(session_directory):
    from matplotlib.figure import Figure

    session_directory = Path(session_directory).resolve()
    project_directory = session_directory.parent.parent
    runs = json.loads((session_directory / "runs.json").read_text(encoding="utf-8"))
    figure = Figure(figsize=(12, 5), layout="constrained")
    axes = figure.subplots(1, 2, sharex=True, sharey=True)

    for run in runs:
        if not run["run_directory"]:
            continue
        run_directory = project_directory / run["run_directory"]
        metrics_path = run_directory / "metrics.csv"
        if not metrics_path.exists():
            continue
        with metrics_path.open(newline="", encoding="utf-8") as file:
            metrics = list(csv.DictReader(file))
        if not metrics:
            continue

        steps = [int(row["step"]) for row in metrics]
        label = run_directory.name
        if run["status"] != "completed":
            label += f" ({run['status']})"
        training_line, = axes[0].plot(
            steps, [float(row["train_loss"]) for row in metrics],
            marker=".", label=label,
        )
        axes[1].plot(
            steps, [float(row["validation_loss"]) for row in metrics],
            marker=".", color=training_line.get_color(), label=label,
        )

    for axis, title in zip(axes, ("Training loss", "Validation loss")):
        axis.set_title(title)
        axis.set_xlabel("Training step")
        axis.set_ylabel("Cross-entropy loss")
        axis.grid(alpha=0.3)
        if axis.lines:
            axis.legend()
        else:
            axis.text(0.5, 0.5, "No recorded metrics", ha="center", va="center",
                      transform=axis.transAxes)
    figure.suptitle(f"Tuning session {session_directory.name}")
    plot_path = session_directory / "loss_curves.png"
    figure.savefig(plot_path, dpi=150)
    return plot_path


# Save two scatter plots: best validation loss against total training duration and
# parameter count. Use completed runs with finite measurements, label points with
# run IDs, and return both image paths. These plots compare whole runs, not individual steps.
def plot_run_comparisons(session_directory):
    from matplotlib.figure import Figure

    session_directory = Path(session_directory).resolve()
    project_directory = session_directory.parent.parent
    runs = json.loads((session_directory / "runs.json").read_text(encoding="utf-8"))
    rows = [summarise_run(run, project_directory) for run in runs
            if run["status"] == "completed"]
    plot_paths = []

    for measurement, xlabel, filename in (
        ("training_duration_seconds", "Total training duration (seconds)",
         "validation_loss_vs_duration.png"),
        ("parameter_count", "Parameter count", "validation_loss_vs_parameters.png"),
    ):
        figure = Figure(figsize=(7, 5), layout="constrained")
        axis = figure.subplots()
        points = []
        for row in rows:
            x = row.get(measurement)
            y = row.get("best_validation_loss")
            if x is not None and y is not None and math.isfinite(x) and math.isfinite(y):
                points.append((x, y, row["run_name"]))

        if points:
            axis.scatter([point[0] for point in points], [point[1] for point in points])
            for x, y, run_name in points:
                run_id = re.split(r"[_-]", run_name, maxsplit=1)[0]
                axis.annotate(run_id, (x, y), xytext=(5, 5), textcoords="offset points")
            axis.margins(0.15)
        else:
            axis.text(0.5, 0.5, "No completed runs with recorded measurements",
                      ha="center", va="center", transform=axis.transAxes)
        axis.set_xlabel(xlabel)
        axis.set_ylabel("Best validation loss")
        axis.set_title(f"Tuning session {session_directory.name}")
        axis.grid(alpha=0.3)
        plot_path = session_directory / filename
        figure.savefig(plot_path, dpi=150)
        plot_paths.append(plot_path)
    return plot_paths


# Copy existing sample.txt contents into the session's samples.txt in session order.
# Label each section with run name and status, retain any saved generation-settings header,
# mark missing samples as unavailable, and return the output path without regenerating text.
def combine_samples(session_directory):
    session_directory = Path(session_directory).resolve()
    project_directory = session_directory.parent.parent
    runs = json.loads((session_directory / "runs.json").read_text(encoding="utf-8"))
    sections = []
    for run_number, run in enumerate(runs, start=1):
        name = f"Run {run_number}"
        sample = "Sample unavailable."
        if run["run_directory"]:
            run_directory = project_directory / run["run_directory"]
            name = run_directory.name
            sample_path = run_directory / "sample.txt"
            if sample_path.exists():
                sample = sample_path.read_text(encoding="utf-8")
        sections.append(f"=== {name} ({run['status']}) ===\n\n{sample}")

    samples_path = session_directory / "samples.txt"
    samples_path.write_text("\n\n".join(sections), encoding="utf-8")
    return samples_path


# Read --session, generate every report artifact, and print its saved location.
# tune.py calls this after successful training; it can also rerun reports independently.
def main():
    parser = argparse.ArgumentParser(description="Write a tuning session summary, plots, and samples.")
    parser.add_argument("--session", type=Path, required=True,
                        help="Tuning session directory, such as tuning/001")
    args = parser.parse_args()
    print(f"Saved summary: {write_summary(args.session)}")
    print(f"Saved loss curves: {plot_loss_curves(args.session)}")
    for plot_path in plot_run_comparisons(args.session):
        print(f"Saved comparison: {plot_path}")
    print(f"Saved samples: {combine_samples(args.session)}")


if __name__ == "__main__":
    main()
