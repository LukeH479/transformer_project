from pathlib import Path
from tempfile import NamedTemporaryFile
import csv
import json
import re

import config


def get_next_run_id():
    highest_id = 0
    summary_path = Path("runs.csv")
    if summary_path.exists():
        with summary_path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                run_id = (row.get("run_id") or "").strip()
                if re.fullmatch(r"[0-9]+", run_id):
                    highest_id = max(highest_id, int(run_id))

    for directory in Path("runs").glob("*"):
        if not directory.is_dir():
            continue
        match = re.fullmatch(r"([0-9]+)(?:[_-].+)?", directory.name)
        if match:
            highest_id = max(highest_id, int(match.group(1)))

    return highest_id + 1


def create_run_directory(run_id):
    # A run name must identify one folder directly inside runs/.
    if not run_id.strip() or run_id in (".", "..") or Path(run_id).name != run_id or "\\" in run_id:
        raise ValueError("Run name must be a single, nonempty folder name")
    run_directory = Path("runs") / run_id
    # Refuse to reuse an existing directory so earlier runs cannot be overwritten.
    run_directory.mkdir(parents=True, exist_ok=False)
    return run_directory


def save_config(run_directory, num_steps=config.NUM_STEPS, peak_learning_rate=config.PEAK_LEARNING_RATE,
                train_seed=config.TRAIN_SEED, warmup_percent=config.WARMUP_PERCENT,
                embedding_dim=config.EMBEDDING_DIM, num_heads=config.NUM_HEADS,
                num_layers=config.NUM_LAYERS, context_length=config.CONTEXT_LENGTH,
                grad_clip_norm=config.GRAD_CLIP_NORM, restart_from=None):
    # Save the effective settings and the source run, if training continues one.
    settings = {
        name: value for name, value in vars(config).items()
        if name.isupper()
    }
    settings["NUM_STEPS"] = num_steps
    settings["PEAK_LEARNING_RATE"] = peak_learning_rate
    settings["WARMUP_PERCENT"] = warmup_percent
    settings["TRAIN_SEED"] = train_seed
    settings["EMBEDDING_DIM"] = embedding_dim
    settings["NUM_HEADS"] = num_heads
    settings["NUM_LAYERS"] = num_layers
    settings["CONTEXT_LENGTH"] = context_length
    settings["GRAD_CLIP_NORM"] = grad_clip_norm
    settings["restart_from"] = str(restart_from) if restart_from is not None else None
    (run_directory / "config.json").write_text(
        json.dumps(settings, indent=4) + "\n", encoding="utf-8"
    )


def save_run_stats(run_directory, parameter_count, training_tokens_processed=0,
                   training_duration_seconds=None,
                   best_training_tokens_processed=None, best_training_duration_seconds=None):
    stats = {
        "parameter_count": parameter_count,
        "training_tokens_processed": training_tokens_processed,
        "training_duration_seconds": training_duration_seconds,
        "best_training_tokens_processed": best_training_tokens_processed,
        "best_training_duration_seconds": best_training_duration_seconds,
    }
    (run_directory / "run_stats.json").write_text(
        json.dumps(stats, indent=4) + "\n", encoding="utf-8"
    )


def save_metrics(run_directory, step, train_loss, validation_loss):
    metrics_path = run_directory / "metrics.csv"
    # Append progress, writing the column headings only when the file is empty.
    with metrics_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if file.tell() == 0:
            writer.writerow(["step", "train_loss", "validation_loss"])
        writer.writerow([step, train_loss, validation_loss])


def update_summary_columns(settings, summary_path="runs.csv"):
    summary_path = Path(summary_path)
    with summary_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames
        if not columns:
            raise ValueError("runs.csv must already have column headings")
        rows = list(reader)

    new_columns = [name for name in settings if name not in columns]
    # Keep the summary fields at the end, after all existing and new settings.
    summary_columns = ["comment", "recording_method", "final_train_loss", "final_validation_loss"]
    updated_columns = [name for name in columns + new_columns if name not in summary_columns]
    updated_columns += summary_columns
    if updated_columns == columns:
        return
    columns = updated_columns

    # Write beside the original so replacement happens only after writing succeeds.
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", newline="", encoding="utf-8", dir=summary_path.parent,
            prefix=summary_path.name + ".", suffix=".tmp", delete=False,
        ) as file:
            temporary_path = Path(file.name)
            writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            # Missing historical settings become blank cells, not today's values.
            writer.writerows(rows)
        temporary_path.replace(summary_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def save_run_summary(run_directory, summary_path="runs.csv"):
    settings = json.loads((run_directory / "config.json").read_text(encoding="utf-8"))
    stats_path = run_directory / "run_stats.json"
    if stats_path.exists():
        settings.update(json.loads(stats_path.read_text(encoding="utf-8")))
    with (run_directory / "metrics.csv").open(newline="", encoding="utf-8") as file:
        final_metrics = None
        best_metrics = None
        for row in csv.DictReader(file):
            final_metrics = row
            if best_metrics is None or float(row["validation_loss"]) < float(best_metrics["validation_loss"]):
                best_metrics = row
    if final_metrics is None or int(final_metrics["step"]) != settings["NUM_STEPS"]:
        raise ValueError("The run must have final-step metrics before recording its summary")

    settings["best_step"] = int(best_metrics["step"])
    settings["best_train_loss"] = float(best_metrics["train_loss"])
    settings["best_validation_loss"] = float(best_metrics["validation_loss"])

    # Add missing configuration and stats columns before reading the header for this row.
    update_summary_columns(settings, summary_path)
    summary_path = Path(summary_path)
    with summary_path.open(newline="", encoding="utf-8") as file:
        columns = next(csv.reader(file), None)
    if not columns:
        raise ValueError("runs.csv must already have column headings")

    summary = dict(settings)
    summary.update({
        "run_id": int(re.split(r"[_-]", run_directory.name, maxsplit=1)[0]),
        "comment": "",
        "recording_method": "automatic",
        "final_train_loss": final_metrics["train_loss"],
        "final_validation_loss": final_metrics["validation_loss"],
    })
    # A manually edited CSV may be missing its final newline.
    with summary_path.open("rb") as file:
        file.seek(-1, 2)
        needs_newline = file.read(1) not in (b"\n", b"\r")
    with summary_path.open("a", newline="", encoding="utf-8") as file:
        if needs_newline:
            file.write("\n")
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writerow(summary)
