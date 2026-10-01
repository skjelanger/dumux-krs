#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Report failed and rejected runs within the parameter scope used by the plots."""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path


# ============================================================
# Paths
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
APP_DIR = SCRIPT_DIR.parent
DEFAULT_SUMMARY = APP_DIR / "data" / "campaign_steady_runs_noslip" / "campaign_summary.csv"


# ============================================================
# Plot scope
# ============================================================

PLOT_MAX_DT = 5e-5
PLOT_STD_PORE_RADIUS = 20e-6
PLOT_DELETION_PROBABILITY = 0.60

BASE_G_FORCE = 100.0
BASE_MEAN_PORE_RADIUS = 70e-6
FIXED_DETACHMENT_RADIUS = 50e-6

PLOT_G_VALUES = [1, 5, 10, 20, 40, 60, 80, 100, 150, 200, 300]
PLOT_PORE_RADII = [10e-6, 20e-6, 30e-6, 40e-6, 50e-6, 60e-6, 70e-6, 80e-6, 90e-6, 100e-6]

FLOAT_RTOL = 1e-9
FLOAT_ATOL = 1e-15


# ============================================================
# Failure statuses
# ============================================================

FAILED_STATUSES = {
    "aborted",
    "error",
    "failed",
    "timeout",
    "timed_out",
    "existing_incomplete_or_failed",
}


# ============================================================
# General helpers
# ============================================================

def as_float(value: str | None) -> float | None:
    if value is None:
        return None

    text = value.strip()
    if not text or text.lower() in {"none", "nan", "null"}:
        return None

    try:
        parsed = float(text)
    except ValueError:
        return None

    return parsed if math.isfinite(parsed) else None


def same_float(value: str | None, target: float) -> bool:
    parsed = as_float(value)
    return parsed is not None and math.isclose(parsed, target, rel_tol=FLOAT_RTOL, abs_tol=FLOAT_ATOL)


def in_float_values(value: str | None, targets: list[float]) -> bool:
    parsed = as_float(value)
    if parsed is None:
        return False
    return any(math.isclose(parsed, target, rel_tol=FLOAT_RTOL, abs_tol=FLOAT_ATOL) for target in targets)


def missing_value(value: str | None) -> bool:
    return value is None or value.strip().lower() in {"", "none", "nan", "null"}


def flag_is_one(value: str | None) -> bool:
    parsed = as_float(value)
    return parsed is not None and math.isclose(parsed, 1.0, rel_tol=0.0, abs_tol=1e-12)


# ============================================================
# Failure detection and classification
# ============================================================

def nonzero_returncode(value: str | None) -> bool:
    """Return whether a populated return-code field represents failure."""
    if value is None or not value.strip():
        return False

    try:
        return float(value) != 0.0
    except ValueError:
        return True


def failed(row: dict[str, str]) -> bool:
    status = (row.get("status") or "").strip().lower()
    return status in FAILED_STATUSES or nonzero_returncode(row.get("returncode"))


def read_run_log(row: dict[str, str], column: str, filename: str, campaign_dir: Path) -> str:
    """Read a run log using the CSV path, with a campaign-relative fallback."""
    candidates: list[Path] = []

    csv_path = (row.get(column) or "").strip()
    if csv_path:
        candidates.append(Path(csv_path).expanduser())

    run_name = (row.get("run_name") or "").strip()
    if run_name:
        candidates.append(campaign_dir / run_name / filename)

    for path in candidates:
        if path.is_file():
            try:
                return path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                pass

    return ""


def classify_failure(row: dict[str, str], campaign_dir: Path) -> tuple[str, str]:
    """Return a concise failure category and supporting detail."""
    stderr = read_run_log(row, "stderr_log", "stderr.log", campaign_dir)
    stdout = read_run_log(row, "stdout_log", "stdout.log", campaign_dir)
    error_tail = row.get("error_tail") or ""

    # stderr normally contains the thrown exception. error_tail is only a fallback.
    evidence = "\n".join((stderr, error_tail, stdout))

    # Specific solver causes must be tested before generic abort signals.
    newton_match = re.search(
        r"Newton solver didn't converge after\s+(\d+)\s+time-step divisions;\s*dt\s*=\s*([0-9.eE+-]+)",
        evidence,
        flags=re.IGNORECASE,
    )
    if newton_match:
        divisions, dt = newton_match.groups()
        return (
            "Newton solver failure",
            f"no convergence after {divisions} timestep divisions; dt={dt}",
        )

    if re.search(r"Particle coupling did not converge", evidence, flags=re.IGNORECASE):
        outer_match = re.search(
            r"did not converge after\s+(\d+)\s+outer iterations",
            evidence,
            flags=re.IGNORECASE,
        )

        if outer_match:
            detail = f"fixed-point coupling failed after {outer_match.group(1)} outer iterations"
        else:
            detail = "fixed-point/outer coupling failed and timestep reduction could not continue"

        return "outer fixed-point coupling failure", detail

    if re.search(r"Destructive event mismatch", evidence, flags=re.IGNORECASE):
        return (
            "coupling event mismatch",
            "the selected destructive events changed during coupling",
        )

    if re.search(r"out of memory|oom-kill|killed process|std::bad_alloc", evidence, flags=re.IGNORECASE):
        return "out of memory", "memory exhaustion reported in the logs"

    if re.search(r"time limit|timed out|timeout|cancelled", evidence, flags=re.IGNORECASE):
        return "timeout/cancellation", "external timeout or cancellation reported"

    if re.search(r"segmentation fault|signal:\s*segmentation", evidence, flags=re.IGNORECASE):
        return "segmentation fault", "invalid-memory-access signal reported"

    # Do not infer a solver failure when no exception was recorded.
    if not stderr.strip():
        return (
            "incomplete/interrupted",
            "stderr is empty and no recognized exception was recorded",
        )

    if re.search(r"signal:\s*aborted", evidence, flags=re.IGNORECASE):
        return (
            "aborted without classified exception",
            "SIGABRT was recorded, but no recognized solver cause was found",
        )

    return (
        "unknown failure",
        "logs exist, but no recognized failure message was found",
    )


# ============================================================
# Plot-scope filters
# ============================================================

def common_plot_scope(row: dict[str, str]) -> bool:
    """Conditions shared by byG, byP, and byRd."""
    return (
        same_float(row.get("max_dt"), PLOT_MAX_DT)
        and same_float(row.get("std_pore_radius"), PLOT_STD_PORE_RADIUS)
        and same_float(row.get("deletion_probability"), PLOT_DELETION_PROBABILITY)
    )


def in_by_g_scope(row: dict[str, str]) -> bool:
    """Gravity sweep with gravity-derived detachment radius."""
    return (
        common_plot_scope(row)
        and same_float(row.get("mean_pore_radius"), BASE_MEAN_PORE_RADIUS)
        and missing_value(row.get("detachment_radius"))
        and in_float_values(row.get("g_force"), PLOT_G_VALUES)
    )


def in_by_p_scope(row: dict[str, str]) -> bool:
    """Mean-pore-radius sweep at G=100 with gravity-derived detachment radius."""
    return (
        common_plot_scope(row)
        and same_float(row.get("g_force"), BASE_G_FORCE)
        and missing_value(row.get("detachment_radius"))
        and in_float_values(row.get("mean_pore_radius"), PLOT_PORE_RADII)
    )


def in_by_rd_scope(row: dict[str, str]) -> bool:
    """Gravity sweep with fixed detachment radius Rd=50 um."""
    return (
        common_plot_scope(row)
        and same_float(row.get("mean_pore_radius"), BASE_MEAN_PORE_RADIUS)
        and same_float(row.get("detachment_radius"), FIXED_DETACHMENT_RADIUS)
        and in_float_values(row.get("g_force"), PLOT_G_VALUES)
    )


def in_plot_scope(row: dict[str, str]) -> bool:
    """Union of all runs used by the three parameter-study plots."""
    return in_by_g_scope(row) or in_by_p_scope(row) or in_by_rd_scope(row)


# ============================================================
# Plot acceptance
# ============================================================

def plot_rejection_reasons(row: dict[str, str]) -> list[str]:
    """Return reasons why an in-scope run is not retained by the plots."""
    if failed(row):
        return ["execution failure"]

    reasons = []

    if not flag_is_one(row.get("steady_state_reached")):
        reasons.append("steady state not reached")

    if not flag_is_one(row.get("steady_measurement_valid")):
        reasons.append("steady measurement invalid")

    return reasons


def accepted_by_plots(row: dict[str, str]) -> bool:
    return in_plot_scope(row) and not plot_rejection_reasons(row)


# ============================================================
# CSV loading
# ============================================================

def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)

        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")

        required = {
            "run_name",
            "g_force",
            "detachment_radius",
            "mean_pore_radius",
            "std_pore_radius",
            "deletion_probability",
            "max_dt",
        }

        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing required column(s) in {path}: {', '.join(sorted(missing))}")

        if not ({"status", "returncode"} & set(reader.fieldnames)):
            raise ValueError(f"CSV must contain a 'status' or 'returncode' column: {path}")

        return list(reader)


def unique_by_run_name(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Keep the last CSV row for each run_name."""
    rows_by_name: dict[str, dict[str, str]] = {}
    order: list[str] = []

    for row in rows:
        run_name = (row.get("run_name") or "<unnamed>").strip()

        if run_name not in rows_by_name:
            order.append(run_name)

        rows_by_name[run_name] = row

    return [rows_by_name[name] for name in order]


# ============================================================
# Printing
# ============================================================

def print_run(row: dict[str, str], reason: str | None = None) -> None:
    run_name = (row.get("run_name") or "<unnamed>").strip()
    status = (row.get("status") or "<missing>").strip()
    returncode = (row.get("returncode") or "<missing>").strip()

    text = f"{run_name}  [status={status}, returncode={returncode}]"
    if reason:
        text += f"  [{reason}]"

    print(text)


# ============================================================
# Main
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Report failed and rejected runs within the byG/byP/byRd plotting scope."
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

    campaign_dir = summary_path.parent

    raw_rows = read_rows(summary_path)
    rows = unique_by_run_name(raw_rows)

    by_g_rows = [row for row in rows if in_by_g_scope(row)]
    by_p_rows = [row for row in rows if in_by_p_scope(row)]
    by_rd_rows = [row for row in rows if in_by_rd_scope(row)]

    # Do not add byG + byP + byRd: byG and byP share the G=100,
    # mean-pore-radius=70 um baseline for every realization.
    scoped_rows = [row for row in rows if in_plot_scope(row)]

    failed_runs = [row for row in scoped_rows if failed(row)]
    completed_runs = [row for row in scoped_rows if not failed(row)]
    accepted_runs = [row for row in scoped_rows if accepted_by_plots(row)]
    rejected_completed_runs = [row for row in completed_runs if not accepted_by_plots(row)]

    print(f"Campaign summary: {summary_path}")
    print()
    print("========== CAMPAIGN COUNTS ==========")
    print(f"CSV rows:                  {len(raw_rows)}")
    print(f"Unique runs:               {len(rows)}")
    print()
    print("Plot scope:")
    print(f"  byG:                     {len(by_g_rows)}")
    print(f"  byP:                     {len(by_p_rows)}")
    print(f"  byRd:                    {len(by_rd_rows)}")
    print(f"  Combined union:          {len(scoped_rows)}")
    print()
    print(f"Completed in-scope runs:   {len(completed_runs)}")
    print(f"Failed in-scope runs:      {len(failed_runs)}")
    print(f"Accepted by plots:         {len(accepted_runs)}")
    print(f"Completed but rejected:    {len(rejected_completed_runs)}")
    print("=====================================")

    print()
    print("========== FAILED IN-SCOPE RUNS ==========")
    if failed_runs:
        for row in failed_runs:
            cause, detail = classify_failure(row, campaign_dir)
            print_run(row, reason=f"cause={cause}; {detail}")
    else:
        print("No failed runs found in the plotting scope.")
    print("==========================================")

    print()
    print("===== COMPLETED BUT REJECTED BY PLOTS =====")
    if rejected_completed_runs:
        for row in rejected_completed_runs:
            print_run(row, ", ".join(plot_rejection_reasons(row)))
    else:
        print("No completed runs were rejected.")
    print("===========================================")


if __name__ == "__main__":
    main()