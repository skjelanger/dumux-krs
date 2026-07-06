#!/usr/bin/env python3

from __future__ import annotations

import itertools
import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------
# User settings
# ---------------------------------------------------------------------

# Path to your compiled DuMux executable.
# Change this to the actual executable name/path.
EXECUTABLE = Path("../../build-cmake/appl/pnm-bubbles/pnm_bubbles").resolve()

# Base input file to modify for each run.
BASE_INPUT = Path("showcase.input").resolve()

# Where all batch runs are written.
CAMPAIGN_DIR = Path("campaign_runs").resolve()

# Ryzen 7 7700 has 8 physical cores / 16 threads.
# If each simulation is single-core, 8 is reasonable.
# Use 6 or 7 if you want the machine to stay responsive.
MAX_WORKERS = 6

# Optional: avoid hidden OpenMP oversubscription.
ENV_OVERRIDES = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}


# ---------------------------------------------------------------------
# Parameter sweep
# ---------------------------------------------------------------------

G_VALUES = [10, 50, 100]
MEAN_PORE_RADII = [60e-6]
STD_PORE_RADII = [20e-6]
DELETION_PROBABILITIES = [0.60]
RANDOM_SEEDS = [32]
MAX_DTS = [1.0e-5, 2.5e-5, 5e-5, 1e-4, 2e-4, 4e-4, 8e-4]

# Set this true if you want to overwrite previous run directories.
OVERWRITE_EXISTING_RUNS = False

# ---------------------------------------------------------------------
# Input-file editing helpers
# ---------------------------------------------------------------------

def set_param(text: str, section: str, key: str, value: Any) -> str:
    """
    Replace key inside [section], preserving trailing comments when possible.
    """
    value_str = str(value)

    section_pattern = re.compile(
        rf"(^\[{re.escape(section)}\]\s*$)(.*?)(?=^\[|\Z)",
        re.MULTILINE | re.DOTALL,
    )

    match = section_pattern.search(text)
    if not match:
        raise ValueError(f"Section [{section}] not found")

    header = match.group(1)
    body = match.group(2)

    key_pattern = re.compile(
        rf"^(\s*{re.escape(key)}\s*=\s*)([^#\n]*)(.*)$",
        re.MULTILINE,
    )

    key_match = key_pattern.search(body)
    if not key_match:
        raise ValueError(f"Key {key} not found in section [{section}]")

    def replace_key(m: re.Match) -> str:
        prefix = m.group(1)
        suffix = m.group(3)
        return f"{prefix}{value_str}{suffix}"

    new_body = key_pattern.sub(replace_key, body, count=1)
    return text[:match.start()] + header + new_body + text[match.end():]


def get_current_value(text: str, section: str, key: str) -> str:
    section_pattern = re.compile(
        rf"^\[{re.escape(section)}\]\s*$(.*?)(?=^\[|\Z)",
        re.MULTILINE | re.DOTALL,
    )
    match = section_pattern.search(text)
    if not match:
        raise ValueError(f"Section [{section}] not found")

    body = match.group(1)
    key_pattern = re.compile(
        rf"^\s*{re.escape(key)}\s*=\s*([^#\n]*)(?:#.*)?$",
        re.MULTILINE,
    )
    key_match = key_pattern.search(body)
    if not key_match:
        raise ValueError(f"Key {key} not found in section [{section}]")

    return key_match.group(1).strip()


def deletion_probability_string(base_text: str, value: float) -> str:
    """
    Your current DeletionProbability has 13 entries.
    This preserves the same number of entries and sets all to `value`.
    """
    old = get_current_value(base_text, "Grid", "DeletionProbability")
    n = len(old.split())
    if n == 0:
        n = 1
    return " ".join([f"{value:g}"] * n)


def make_modified_input(base_text: str, case: dict[str, Any]) -> str:
    text = base_text

    text = set_param(text, "Problem", "gForce", case["g_force"])

    text = set_param(text, "TimeLoop", "MaxTimeStepSize", case["max_dt"])

    # Optional but recommended:
    # keep initial dt no larger than max dt
    dt_initial = min(float(get_current_value(base_text, "TimeLoop", "DtInitial")), case["max_dt"])
    text = set_param(text, "TimeLoop", "DtInitial", f"{dt_initial:g}")

    text = set_param(text, "Grid", "MeanPoreInscribedRadius", case["mean_pore_radius"])
    text = set_param(text, "Grid", "StandardDeviationPoreInscribedRadius", case["std_pore_radius"])

    deletion_string = deletion_probability_string(base_text, case["deletion_probability"])
    text = set_param(text, "Grid", "DeletionProbability", deletion_string)

    text = set_param(text, "Grid", "DeletionRandomNumberSeed", case["random_seed"])
    text = set_param(text, "Grid", "ParameterRandomNumberSeed", case["random_seed"])

    return text


# ---------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------

STAT_PATTERNS = {
    "exact_fixed_point_acceptances": r"Exact fixed-point acceptances:\s+([0-9]+)",
    "two_back_acceptances": r"Two-back/two-cycle acceptances:\s+([0-9]+)",
    "coupling_timestep_reductions": r"Coupling timestep reductions:\s+([0-9]+)",

    "bubbles_created": r"Bubbles created:\s+([0-9]+)",
    "bubbles_merged": r"Bubbles merged:\s+([0-9]+)",
    "bubbles_dissolved_invaded": r"Bubbles dissolvedInvaded:\s+([0-9]+)",
    "bubbles_stuck": r"Bubbles stuck:\s+([0-9]+)",
    "bubbles_dissolved_too_big": r"Bubbles dissolvedTooBig:\s+([0-9]+)",
    "bubbles_stuck_inlet": r"Bubbles stuckInlet:\s+([0-9]+)",
    "bubbles_exited": r"Bubbles exited:\s+([0-9]+)",
    "multi_throat_jumping_bubbles": r"Multi-throat jumping bubbles:\s+([0-9]+)",

    "gas_produced_total_kg": r"Gas produced total:\s+([0-9eE+\-.]+)\s+kg",
    "gas_produced_as_bubbles_kg": r"Gas produced as bubbles:\s+([0-9eE+\-.]+)\s+kg",
    "gas_produced_into_continuum_kg": r"Gas produced into continuum:\s+([0-9eE+\-.]+)\s+kg",
    "bubble_gas_dissolved_internally_kg": r"Bubble gas dissolved internally:\s+([0-9eE+\-.]+)\s+kg",
    "bubble_gas_exited_top_kg": r"Bubble gas exited top:\s+([0-9eE+\-.]+)\s+kg",
    "continuum_gas_exited_top_kg": r"Continuum gas exited top:\s+([0-9eE+\-.]+)\s+kg",
    "continuum_water_exited_top_kg": r"Continuum water exited top:\s+([0-9eE+\-.]+)\s+kg",
    "total_gas_exited_top_kg": r"Total gas exited top:\s+([0-9eE+\-.]+)\s+kg",
    "gas_still_in_active_bubbles_kg": r"Gas still in active bubbles:\s+([0-9eE+\-.]+)\s+kg",
}


def parse_stdout(stdout_text: str) -> dict[str, Any]:
    parsed: dict[str, Any] = {}

    for name, pattern in STAT_PATTERNS.items():
        matches = re.findall(pattern, stdout_text)
        if not matches:
            parsed[name] = None
            continue

        raw = matches[-1]
        if re.fullmatch(r"[0-9]+", raw):
            parsed[name] = int(raw)
        else:
            parsed[name] = float(raw)

    return parsed


def parse_last_gas_exit_row(run_dir: Path) -> dict[str, Any]:
    """
    Optional: also read final row from gas_exit_timeseries.csv.
    """
    csv_path = run_dir / "gas_exit_timeseries.csv"
    if not csv_path.exists():
        return {}

    lines = [line.strip() for line in csv_path.read_text().splitlines() if line.strip()]
    if len(lines) < 2:
        return {}

    header = lines[0].split(",")
    values = lines[-1].split(",")

    result = {}
    for key, value in zip(header, values):
        try:
            result[f"gas_exit_final_{key}"] = float(value)
        except ValueError:
            result[f"gas_exit_final_{key}"] = value

    return result


# ---------------------------------------------------------------------
# Run one case
# ---------------------------------------------------------------------

def run_case(case: dict[str, Any]) -> dict[str, Any]:
    run_dir = Path(case["run_dir"])

    if run_dir.exists():
        if OVERWRITE_EXISTING_RUNS:
            shutil.rmtree(run_dir)
        else:
            return {
                **case,
                "status": "skipped_existing",
                "returncode": None,
                "runtime_s": 0.0,
            }

    run_dir.mkdir(parents=True, exist_ok=True)

    base_text = BASE_INPUT.read_text()
    modified_text = make_modified_input(base_text, case)

    input_path = run_dir / "showcase.input"
    input_path.write_text(modified_text)

    (run_dir / "case.json").write_text(json.dumps(case, indent=2))

    env = os.environ.copy()
    env.update(ENV_OVERRIDES)

    stdout_path = run_dir / "stdout.log"
    stderr_path = run_dir / "stderr.log"

    start = time.time()

    with stdout_path.open("w") as stdout_file, stderr_path.open("w") as stderr_file:
        completed = subprocess.run(
            [str(EXECUTABLE), str(input_path)],
            cwd=run_dir,
            stdout=stdout_file,
            stderr=stderr_file,
            env=env,
            text=True,
        )

    runtime_s = time.time() - start

    stdout_text = stdout_path.read_text(errors="replace")
    stderr_text = stderr_path.read_text(errors="replace")

    summary = {
        **case,
        "status": "ok" if completed.returncode == 0 else "failed",
        "returncode": completed.returncode,
        "runtime_s": runtime_s,
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
    }

    summary.update(parse_stdout(stdout_text))
    summary.update(parse_last_gas_exit_row(run_dir))

    if completed.returncode != 0:
        summary["error_tail"] = "\n".join((stdout_text + "\n" + stderr_text).splitlines()[-40:])

    return summary


# ---------------------------------------------------------------------
# Campaign setup
# ---------------------------------------------------------------------

def make_cases() -> list[dict[str, Any]]:
    cases = []

    for g_force, mean_r, std_r, del_prob, seed, max_dt in itertools.product(
        G_VALUES,
        MEAN_PORE_RADII,
        STD_PORE_RADII,
        DELETION_PROBABILITIES,
        RANDOM_SEEDS,
        MAX_DTS,
    ):
        run_name = (
            f"G{g_force:g}"
            f"_mean{mean_r:.0e}"
            f"_std{std_r:.0e}"
            f"_del{del_prob:g}"
            f"_seed{seed}"
            f"_maxDt{max_dt:.0e}"
        )

        cases.append({
            "run_name": run_name,
            "run_dir": str(CAMPAIGN_DIR / run_name),
            "g_force": g_force,
            "mean_pore_radius": mean_r,
            "std_pore_radius": std_r,
            "deletion_probability": del_prob,
            "random_seed": seed,
            "max_dt": max_dt,
        })

    return cases


def write_summary_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return

    keys = sorted({key for row in rows for key in row.keys()})

    with path.open("w") as f:
        f.write(",".join(keys) + "\n")
        for row in rows:
            values = []
            for key in keys:
                value = row.get(key, "")
                value_str = str(value).replace("\n", " ").replace(",", ";")
                values.append(value_str)
            f.write(",".join(values) + "\n")


def main() -> None:
    if not EXECUTABLE.exists():
        raise FileNotFoundError(f"Executable not found: {EXECUTABLE}")

    if not BASE_INPUT.exists():
        raise FileNotFoundError(f"Base input file not found: {BASE_INPUT}")

    CAMPAIGN_DIR.mkdir(parents=True, exist_ok=True)

    cases = sorted(make_cases(), key=lambda c: c["max_dt"])

    print(f"Executable: {EXECUTABLE}")
    print(f"Base input: {BASE_INPUT}")
    print(f"Campaign dir: {CAMPAIGN_DIR}")
    print(f"Number of cases: {len(cases)}")
    print(f"Parallel workers: {MAX_WORKERS}")

    all_results: list[dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(run_case, case) for case in cases]

        for future in as_completed(futures):
            result = future.result()
            all_results.append(result)

            print(
                f"[{len(all_results):4d}/{len(cases):4d}] "
                f"{result['status']:>16s} "
                f"{result['run_name']} "
                f"runtime={result.get('runtime_s', 0.0):.1f}s"
            )

            # Update summary continuously, so you keep partial results if interrupted.
            write_summary_csv(all_results, CAMPAIGN_DIR / "campaign_summary_partial.csv")

    write_summary_csv(all_results, CAMPAIGN_DIR / "campaign_summary.csv")

    print(f"\nDone. Summary written to:")
    print(CAMPAIGN_DIR / "campaign_summary.csv")


if __name__ == "__main__":
    main()