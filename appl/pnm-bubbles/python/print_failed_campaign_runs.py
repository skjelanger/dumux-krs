#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Print failed runs recorded in a campaign_summary.csv file."""

import argparse
import csv
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
APP_DIR = SCRIPT_DIR.parent
DEFAULT_SUMMARY = (
    APP_DIR
    / "data"
    / "campaign_steady_runs_noslip"
    / "campaign_summary.csv"
)

FAILED_STATUSES = {
    "aborted",
    "error",
    "failed",
    "timeout",
    "timed_out",
}


def nonzero_returncode(value: str | None) -> bool:
    """Return whether a populated return-code field represents failure."""
    if value is None or not value.strip():
        return False

    try:
        return float(value) != 0.0
    except ValueError:
        # A populated but malformed return code should not silently pass.
        return True


def failed(row: dict[str, str]) -> bool:
    status = (row.get("status") or "").strip().lower()
    return status in FAILED_STATUSES or nonzero_returncode(row.get("returncode"))


def read_failed_runs(path: Path) -> tuple[list[dict[str, str]], int]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")

        required = {"run_name"}
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(
                f"Missing required column(s) in {path}: {', '.join(sorted(missing))}"
            )
        if not ({"status", "returncode"} & set(reader.fieldnames)):
            raise ValueError(
                f"CSV must contain a 'status' or 'returncode' column: {path}"
            )

        rows = list(reader)

    return [row for row in rows if failed(row)], len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Print runs whose status indicates failure or whose return code is nonzero."
        )
    )
    parser.add_argument(
        "summary",
        nargs="?",
        type=Path,
        default=DEFAULT_SUMMARY,
        help=f"campaign summary CSV (default: {DEFAULT_SUMMARY})",
    )
    args = parser.parse_args()

    summary_path = args.summary.expanduser().resolve()
    if not summary_path.is_file():
        raise FileNotFoundError(f"Campaign summary not found: {summary_path}")

    failed_runs, total_runs = read_failed_runs(summary_path)

    print(f"Campaign summary: {summary_path}")
    print(f"Failed runs: {len(failed_runs)} of {total_runs}")

    if not failed_runs:
        print("No failed runs found.")
        return

    print()
    for row in failed_runs:
        run_name = (row.get("run_name") or "<unnamed>").strip()
        status = (row.get("status") or "<missing>").strip()
        returncode = (row.get("returncode") or "<missing>").strip()
        print(f"{run_name}  [status={status}, returncode={returncode}]")


if __name__ == "__main__":
    main()
