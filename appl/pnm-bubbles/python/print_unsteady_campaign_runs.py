#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Print campaign runs that completed without reaching steady state."""

import argparse
import csv
import math
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
APP_DIR = SCRIPT_DIR.parent
DEFAULT_SUMMARY = (
    APP_DIR
    / "data"
    / "campaign_steady_runs_noslip"
    / "campaign_summary.csv"
)


def parse_steady_state_reached(value: str | None) -> bool | None:
    """Return the recorded steady-state result, or None when unavailable."""
    if value is None or not value.strip():
        return None

    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes"}:
        return True
    if normalized in {"0", "false", "no"}:
        return False

    try:
        return float(normalized) != 0.0
    except ValueError as error:
        raise ValueError(
            f"Invalid steady_state_reached value: {value!r}"
        ) from error


def read_unsteady_runs(
    path: Path,
    max_dt: float | None,
) -> tuple[
    list[dict[str, str]],
    list[dict[str, str]],
    list[dict[str, str]],
]:
    """Classify runs, optionally filtering by maximum timestep."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")

        required = {"run_name", "steady_state_reached"}
        if max_dt is not None:
            required.add("max_dt")
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(
                f"Missing required column(s) in {path}: "
                f"{', '.join(sorted(missing))}"
            )

        rows = []
        for row in reader:
            if max_dt is None:
                rows.append(row)
                continue

            raw_max_dt = (row.get("max_dt") or "").strip()
            if not raw_max_dt:
                continue
            try:
                row_max_dt = float(raw_max_dt)
            except ValueError as error:
                run_name = (row.get("run_name") or "<unnamed>").strip()
                raise ValueError(
                    f"Invalid max_dt value {raw_max_dt!r} for {run_name}"
                ) from error

            if math.isclose(row_max_dt, max_dt, rel_tol=1.0e-9, abs_tol=0.0):
                rows.append(row)

    steady_runs = []
    unsteady_runs = []
    unclassified_runs = []
    for row in rows:
        reached = parse_steady_state_reached(row.get("steady_state_reached"))
        if reached is None:
            unclassified_runs.append(row)
        elif reached:
            steady_runs.append(row)
        else:
            unsteady_runs.append(row)

    return steady_runs, unsteady_runs, unclassified_runs


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Print campaign runs whose summary records steady_state_reached=0. "
            "Rows without a steady-state result are counted but not classified."
        )
    )
    parser.add_argument(
        "summary",
        nargs="?",
        type=Path,
        default=DEFAULT_SUMMARY,
        help=f"campaign summary CSV (default: {DEFAULT_SUMMARY})",
    )
    parser.add_argument(
        "--max-dt",
        type=float,
        metavar="SECONDS",
        help="only inspect runs with this exact maximum timestep",
    )
    args = parser.parse_args()

    if args.max_dt is not None and (
        not math.isfinite(args.max_dt) or args.max_dt <= 0.0
    ):
        parser.error("--max-dt must be a positive, finite number")

    summary_path = args.summary.expanduser().resolve()
    if not summary_path.is_file():
        raise FileNotFoundError(f"Campaign summary not found: {summary_path}")

    steady_runs, unsteady_runs, unclassified_runs = read_unsteady_runs(
        summary_path,
        args.max_dt,
    )
    total_runs = len(steady_runs) + len(unsteady_runs) + len(unclassified_runs)

    print(f"Campaign summary: {summary_path}")
    if args.max_dt is None:
        print("Maximum timestep filter: none")
        print(f"Runs considered: {total_runs}")
    else:
        print(f"Maximum timestep: {args.max_dt:g} s")
        print(f"Runs at this timestep: {total_runs}")
    print(f"  Reached steady state: {len(steady_runs)}")
    print(f"  Did not reach steady state: {len(unsteady_runs)}")
    print(f"  No steady-state result: {len(unclassified_runs)}")

    if not unsteady_runs:
        print("\nNo runs without steady state found.")
    else:
        print("\nRuns that did not reach steady state:")
        for row in unsteady_runs:
            run_name = (row.get("run_name") or "<unnamed>").strip()
            status = (row.get("status") or "<missing>").strip()
            final_time = (row.get("final_simulation_time_s") or "<missing>").strip()
            print(f"{run_name}  [status={status}, final_time_s={final_time}]")

    if unclassified_runs:
        print("\nRuns without a steady-state result:")
        for row in unclassified_runs:
            run_name = (row.get("run_name") or "<unnamed>").strip()
            status = (row.get("status") or "<missing>").strip()
            returncode = (row.get("returncode") or "<missing>").strip()
            print(f"{run_name}  [status={status}, returncode={returncode}]")


if __name__ == "__main__":
    main()
