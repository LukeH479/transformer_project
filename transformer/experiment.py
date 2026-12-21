# Manage individual training-run records: allocate IDs and folders, save configuration,
# data/tokenizer/code metadata, training statistics, and evaluation metrics, then append
# completed runs to the project-wide runs.csv. Session reports are handled by report.py.
# Relative paths such as runs/ and runs.csv assume execution from the project root.
from pathlib import Path
from tempfile import NamedTemporaryFile
import csv
import hashlib
import json
import re
import subprocess

from transformer import config


# Return one more than the highest numeric ID found in runs.csv or existing run folders.
# Recognise plain IDs and names with hyphen/underscore suffixes so old runs remain supported.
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


# Create and return a new folder under runs/ for the supplied run name (ID plus optional suffix).
# Reject paths and existing folders so a new run cannot overwrite an earlier one.
def create_run_directory(run_id):
    # A run name must identify one folder directly inside runs/.
    if not run_id.strip() or run_id in (".", "..") or Path(run_id).name != run_id or "\\" in run_id:
        raise ValueError("Run name must be a single, nonempty folder name")
    run_directory = Path("runs") / run_id
    # Refuse to reuse an existing directory so earlier runs cannot be overwritten.
    run_directory.mkdir(parents=True, exist_ok=False)
    return run_directory


# Write config.json with shared config defaults overridden by this run's supplied settings.
# Include its comment and optional source run; NUM_STEPS remains the planned maximum budget.
def save_config(run_directory, num_steps=config.NUM_STEPS, peak_learning_rate=config.PEAK_LEARNING_RATE,
                train_seed=config.TRAIN_SEED, warmup_percent=config.WARMUP_PERCENT,
                embedding_dim=config.EMBEDDING_DIM, num_heads=config.NUM_HEADS,
                num_layers=config.NUM_LAYERS, context_length=config.CONTEXT_LENGTH,
                grad_clip_norm=config.GRAD_CLIP_NORM, restart_from=None, comment="",
                patience=config.PATIENCE):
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
    settings["PATIENCE"] = patience
    settings["restart_from"] = str(restart_from) if restart_from is not None else None
    settings["comment"] = comment
    (run_directory / "config.json").write_text(
        json.dumps(settings, indent=4) + "\n", encoding="utf-8"
    )


# Write metadata.json identifying the loaded dataset text, split, and ordered tokenizer rules.
# Record actual vocabulary size and the current Git commit/code-change flag; Git failures
# leave those fields null. Hash text as used in training, rather than rereading the source file.
def save_run_metadata(run_directory, text, dataset_path, merge_rules,
                      split_fraction=config.SPLIT_SIZE):
    # Hash the loaded text, matching the content used to create the data splits.
    # Preserve merge order, using a consistent JSON representation for hashing.
    tokenizer_rules = [
        [left, right, token_id]
        for (left, right), token_id in merge_rules.items()
    ]
    tokenizer_json = json.dumps(tokenizer_rules, separators=(",", ":"))
    code = {"git_commit": None, "has_uncommitted_changes": None}
    project_directory = Path(__file__).resolve().parent.parent
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=project_directory,
            capture_output=True, text=True, check=True, timeout=5,
        )
        # Ignore generated results; include tracked and untracked code/config files.
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all", "--",
             "*.py", "tune.json", "requirements.txt"],
            cwd=project_directory, capture_output=True, text=True, check=True, timeout=5,
        )
        code["git_commit"] = commit.stdout.strip()
        code["has_uncommitted_changes"] = bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        # Metadata recording must still work outside Git or without Git installed.
        pass
    metadata = {
        "dataset": {
            "path": str(dataset_path),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "training_fraction": split_fraction,
            "split_position": int(len(text) * split_fraction),
            "split_unit": "characters",
        },
        "tokenizer": {
            "type": "byte_level_bpe",
            "sha256": hashlib.sha256(tokenizer_json.encode("utf-8")).hexdigest(),
            "actual_vocab_size": 256 + len(merge_rules),
        },
        "code": code,
    }
    (run_directory / "metadata.json").write_text(
        json.dumps(metadata, indent=4) + "\n", encoding="utf-8"
    )


# Write run_stats.json with model size, token/time totals, costs at the best checkpoint,
# and actual completion/early-stopping information supplied by the training loop.
# Initial calls can leave measurements unknown; the final call replaces them with results.
def save_run_stats(run_directory, parameter_count, training_tokens_processed=0,
                   training_duration_seconds=None,
                   best_training_tokens_processed=None, best_training_duration_seconds=None,
                   completed_steps=None, stopped_early=None):
    stats = {
        "parameter_count": parameter_count,
        "training_tokens_processed": training_tokens_processed,
        "training_duration_seconds": training_duration_seconds,
        "best_training_tokens_processed": best_training_tokens_processed,
        "best_training_duration_seconds": best_training_duration_seconds,
        "completed_steps": completed_steps,
        "stopped_early": stopped_early,
    }
    (run_directory / "run_stats.json").write_text(
        json.dumps(stats, indent=4) + "\n", encoding="utf-8"
    )


# Append one evaluation point to metrics.csv: training step and the supplied train/validation losses.
# The training loop computes the losses; this function only records them and creates the header.
def save_metrics(run_directory, step, train_loss, validation_loss):
    metrics_path = run_directory / "metrics.csv"
    # Append progress, writing the column headings only when the file is empty.
    with metrics_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if file.tell() == 0:
            writer.writerow(["step", "train_loss", "validation_loss"])
        writer.writerow([step, train_loss, validation_loss])


# Extend an existing summary CSV's columns to accommodate new settings and statistics.
# Preserve historical rows with blank cells for previously unrecorded fields, keep comment/final
# loss fields at the end, and replace the original only after the rewritten file is complete.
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


# Combine config.json, optional run_stats.json, and metrics.csv into one appended summary row.
# Find the best validation checkpoint separately from final losses. Require metrics at the actual
# completion step (or planned NUM_STEPS for older runs), then extend the CSV columns as needed.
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
    # Early stopping is successful completion; an interrupted run lacks matching final records.
    completed_steps = settings.get("completed_steps", settings["NUM_STEPS"])
    if final_metrics is None or int(final_metrics["step"]) != completed_steps:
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
        "comment": settings.get("comment", ""),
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
