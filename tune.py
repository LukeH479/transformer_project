# Select configurations from tune.json, train them sequentially, track the session,
# and generate its report. Run with --search random --num-runs 3 or --search grid.

import argparse
from itertools import product
import json
import math
from pathlib import Path
import random
import subprocess
import sys


# Combine fixed settings with random search values, returning the requested number of unique configurations.
def select_random_configurations(settings, num_runs):
    if num_runs <= 0:
        raise ValueError("--num-runs must be positive")
    max_runs = math.prod(len(set(values)) for values in settings["search"].values())
    if num_runs > max_runs:
        raise ValueError(f"--num-runs cannot exceed {max_runs} unique combinations")

    selected = set()
    configurations = []
    while len(configurations) < num_runs:
        configuration = settings["fixed"].copy()
        for flag, values in settings["search"].items():
            configuration[flag] = random.choice(values)
        combination = tuple(configuration.items())
        if combination in selected:
            continue
        selected.add(combination)
        configurations.append(configuration)
    return configurations


# Combine fixed settings with every unique combination of the search values.
def select_grid_configurations(settings):
    flags = list(settings["search"])
    # Remove repeated candidate values without changing their order.
    value_lists = [list(dict.fromkeys(settings["search"][flag])) for flag in flags]
    configurations = []
    for values in product(*value_lists):
        configuration = settings["fixed"].copy()
        configuration.update(zip(flags, values))
        configurations.append(configuration)
    return configurations


# Convert one configuration into CLI flags and run main.py train, raising an error if it fails.
def train_configuration(configuration):
    project_directory = Path(__file__).resolve().parent
    command = [sys.executable, str(project_directory / "main.py"), "train"]
    for flag, value in configuration.items():
        if isinstance(value, bool):
            if value:
                command.append(flag)
        else:
            command.extend([flag, str(value)])
    subprocess.run(command, cwd=project_directory, check=True)


# Save each selected configuration, its training folder, and its current status to runs.json.
def save_session_runs(session_directory, runs):
    (session_directory / "runs.json").write_text(
        json.dumps(runs, indent=4) + "\n", encoding="utf-8"
    )


# Create a numbered session folder, save its settings and comment, and register pending runs.
def create_tuning_session(settings, search_method, num_runs, configurations, comment=""):
    tuning_directory = Path(__file__).resolve().parent / "tuning"
    session_id = max(
        (int(path.name) for path in tuning_directory.glob("*")
         if path.is_dir() and path.name.isdigit()),
        default=0,
    ) + 1
    session_directory = tuning_directory / f"{session_id:03d}"
    session_directory.mkdir(parents=True, exist_ok=False)
    snapshot = {
        "comment": comment,
        "search_method": search_method,
        "requested_num_runs": num_runs,
        "settings": settings,
    }
    (session_directory / "settings.json").write_text(
        json.dumps(snapshot, indent=4) + "\n", encoding="utf-8"
    )

    runs = []
    for configuration in configurations:
        configuration = configuration.copy()
        marker = f"tune-{session_directory.name}"
        name = configuration.get("--name")
        configuration["--name"] = f"{name}-{marker}" if name else marker
        runs.append({
            "configuration": configuration,
            "run_directory": None,
            "status": "pending",
        })
    save_session_runs(session_directory, runs)
    return session_directory, runs


# Read CLI options and settings, select and train configurations, update statuses, and launch the report.
def main():
    parser = argparse.ArgumentParser(description="Select and train tuning configurations.")
    parser.add_argument("--search", choices=["random", "grid"], default="random",
                        help="Selection method (default: random)")
    parser.add_argument("--num-runs", type=int,
                        help="Number of configurations to select for random search")
    parser.add_argument("--comment", default="",
                        help="Purpose or hypothesis of this tuning session")
    args = parser.parse_args()
    if args.search == "random" and args.num_runs is None:
        parser.error("--num-runs is required for random search")
    if args.search == "grid" and args.num_runs is not None:
        parser.error("--num-runs only applies to random search; grid selects all combinations")

    settings_path = Path(__file__).with_name("tune.json")
    settings = json.loads(settings_path.read_text(encoding="utf-8"))

    try:
        if args.search == "random":
            configurations = select_random_configurations(settings, args.num_runs)
        else:
            configurations = select_grid_configurations(settings)
    except ValueError as error:
        parser.error(str(error))

    session_directory, runs = create_tuning_session(
        settings, args.search, args.num_runs, configurations, comment=args.comment
    )
    print(f"Tuning session: {session_directory}", flush=True)

    for run_number, run in enumerate(runs, start=1):
        configuration = run["configuration"]
        print(f"Run {run_number}:")
        print(json.dumps(configuration, indent=4), flush=True)
        run["status"] = "running"
        save_session_runs(session_directory, runs)
        runs_directory = session_directory.parent.parent / "runs"
        previous_directories = set(runs_directory.glob("*"))
        try:
            train_configuration(configuration)
        except (subprocess.CalledProcessError, OSError, KeyboardInterrupt):
            run["status"] = "failed"
            raise
        else:
            run["status"] = "completed"
        finally:
            # Runs share a session suffix, so only consider newly created folders.
            for directory in set(runs_directory.glob("*")) - previous_directories:
                if directory.is_dir() and directory.name.endswith("-" + configuration["--name"]):
                    run["run_directory"] = str(directory.relative_to(session_directory.parent.parent))
                    break
            save_session_runs(session_directory, runs)

    project_directory = Path(__file__).resolve().parent
    subprocess.run(
        [sys.executable, str(project_directory / "report.py"),
         "--session", str(session_directory)],
        cwd=project_directory,
        check=True,
    )


if __name__ == "__main__":
    main()
