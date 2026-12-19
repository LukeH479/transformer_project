from pathlib import Path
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
        match = re.fullmatch(r"([0-9]+)(?:_.+)?", directory.name)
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


def save_config(run_directory):
    # Save the existing uppercase settings without adding any extra fields.
    settings = {
        name: value for name, value in vars(config).items()
        if name.isupper()
    }
    (run_directory / "config.json").write_text(
        json.dumps(settings, indent=4) + "\n", encoding="utf-8"
    )


def save_metrics(run_directory, step, train_loss, validation_loss):
    metrics_path = run_directory / "metrics.csv"
    # Append progress, writing the column headings only when the file is empty.
    with metrics_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if file.tell() == 0:
            writer.writerow(["step", "train_loss", "validation_loss"])
        writer.writerow([step, train_loss, validation_loss])


def save_run_summary(run_directory, summary_path="runs.csv"):
    settings = json.loads((run_directory / "config.json").read_text(encoding="utf-8"))
    with (run_directory / "metrics.csv").open(newline="", encoding="utf-8") as file:
        final_metrics = None
        for row in csv.DictReader(file):
            final_metrics = row
    if final_metrics is None or int(final_metrics["step"]) != settings["NUM_STEPS"]:
        raise ValueError("The run must have final-step metrics before recording its summary")

    # Use the existing header; newer configuration fields are ignored for now.
    summary_path = Path(summary_path)
    with summary_path.open(newline="", encoding="utf-8") as file:
        columns = next(csv.reader(file), None)
    if not columns:
        raise ValueError("runs.csv must already have column headings")

    summary = dict(settings)
    summary.update({
        "run_id": int(run_directory.name.split("_", 1)[0]),
        "comment": "",
        "recording_method": "automatic",
        "final_train_loss": final_metrics["train_loss"],
        "final_validation_loss": final_metrics["validation_loss"],
    })
    with summary_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writerow(summary)
