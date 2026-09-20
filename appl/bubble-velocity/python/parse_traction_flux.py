#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Extract final traction and inlet-flux diagnostics from bubble-velocity logs.

Examples:
    python parse_traction_flux.py runG19 runP19
    python parse_traction_flux.py --all
"""

import argparse
import csv
import re
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"

NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
TRACTION_RE = re.compile(
    rf"Traction X\s+({NUMBER}),\s*Y\s+({NUMBER}),\s*Z\s+({NUMBER})"
)
BUOYANCY_RE = re.compile(
    rf"Buoyancy:\s*({NUMBER}),\s*Drag:\s*({NUMBER}),\s*difference:\s*({NUMBER})"
)
VOLUME_RE = re.compile(rf"Bubble volume:\s*({NUMBER})")
FLUX_RE = re.compile(
    rf"Volumetric flux \(quarter\):\s*({NUMBER}).*?"
    rf"Volumetric flux \(full\):\s*({NUMBER}).*?"
    rf"Average inlet velocity:\s*({NUMBER}).*?"
    rf"Max inlet speed \|u\|:\s*({NUMBER})",
    re.DOTALL,
)
CONVERGED_RE = re.compile(r"Converged traction(?: and flux)?!")

FIELDNAMES = [
    "log",
    "run_directory",
    "convergence_status",
    "traction_x",
    "traction_y",
    "traction_z",
    "buoyancy",
    "drag",
    "traction_difference",
    "bubble_volume",
    "flux_quarter",
    "flux_full",
    "average_inlet_velocity",
    "max_inlet_speed",
]


def last_match(pattern: re.Pattern, text: str):
    """Return the final match for a diagnostic emitted every balancing iteration."""
    matches = list(pattern.finditer(text))
    return matches[-1] if matches else None


def parse_log(log_path: Path) -> dict[str, str]:
    """Extract the last reported diagnostics and their convergence state."""
    text = log_path.read_text(errors="replace")
    row = {field: "" for field in FIELDNAMES}
    row["log"] = log_path.name
    row["run_directory"] = log_path.parent.name

    converged = last_match(CONVERGED_RE, text)
    if converged is None:
        row["convergence_status"] = "not converged"
        return row

    row["convergence_status"] = converged.group(0).rstrip("!")
    completed_text = text[:converged.start()]

    traction = last_match(TRACTION_RE, completed_text)
    buoyancy = last_match(BUOYANCY_RE, completed_text)
    volume = last_match(VOLUME_RE, completed_text)
    flux = last_match(FLUX_RE, completed_text)

    if traction:
        row.update(zip(("traction_x", "traction_y", "traction_z"), traction.groups()))
    if buoyancy:
        row.update(zip(("buoyancy", "drag", "traction_difference"), buoyancy.groups()))
    if volume:
        row["bubble_volume"] = volume.group(1)
    if flux:
        row.update(
            zip(
                ("flux_quarter", "flux_full", "average_inlet_velocity", "max_inlet_speed"),
                flux.groups(),
            )
        )

    return row


def find_run_directories(run_names: list[str], include_all: bool) -> list[Path]:
    """Resolve run prefixes such as runG19 to their mesh-specific directories."""
    if include_all:
        directories = [path for path in DATA_DIR.iterdir() if path.is_dir()]
    else:
        directories = []
        for run_name in run_names:
            directories.extend(path for path in DATA_DIR.glob(f"{run_name}_*") if path.is_dir())

    return sorted(set(directories))


def write_summary(run_directories: list[Path]) -> tuple[list[dict[str, str]], Path]:
    """Write one CSV containing logs from all selected run directories."""
    rows = [
        parse_log(log_path)
        for run_dir in run_directories
        for log_path in sorted(run_dir.glob("*.log"))
    ]
    output_path = DATA_DIR / "bubble-velocity-traction-flux-summary.csv"

    with output_path.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    return rows, output_path


def print_maxima(rows: list[dict[str, str]]) -> None:
    """Print the converged records with the largest Z traction and full flux."""
    converged_rows = [row for row in rows if row["convergence_status"] != "not converged"]
    if not converged_rows:
        print("No converged logs contained traction or flux diagnostics.")
        return

    traction_rows = [
        row
        for row in converged_rows
        if row["traction_z"]
    ]
    if traction_rows:
        maximum_traction = max(
            traction_rows,
            key=lambda row: abs(float(row["traction_z"])),
        )
        print(
            "Maximum absolute Z traction: "
            f"{maximum_traction['traction_z']} N "
            f"in {maximum_traction['run_directory']}/{maximum_traction['log']}"
        )

    flux_rows = [row for row in converged_rows if row["flux_full"]]
    if flux_rows:
        maximum_flux = max(flux_rows, key=lambda row: abs(float(row["flux_full"])))
        print(
            "Maximum absolute full volumetric flux: "
            f"{maximum_flux['flux_full']} m^3/s "
            f"in {maximum_flux['run_directory']}/{maximum_flux['log']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs",
        nargs="*",
        help="Run prefixes to scan, for example runG19 and runP19.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Scan every run directory under the bubble-velocity data folder.",
    )
    arguments = parser.parse_args()

    if not arguments.runs and not arguments.all:
        parser.error("provide at least one run prefix or use --all")

    run_directories = find_run_directories(arguments.runs, arguments.all)
    if not run_directories:
        parser.error("no matching run directories found")

    rows, output_path = write_summary(run_directories)
    print(f"{len(rows)} logs from {len(run_directories)} run directories -> {output_path}")
    print_maxima(rows)


if __name__ == "__main__":
    main()
