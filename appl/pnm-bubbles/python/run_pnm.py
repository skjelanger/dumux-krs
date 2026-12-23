#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Generate, run, and summarize parameterized PNM bubble campaigns.

The configured parameter arrays are expanded into independent run folders,
executed in parallel, and parsed into resumable campaign summary files.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

# ---------------------------------------------------------------------
# User settings
# ---------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
APP_DIR = SCRIPT_DIR.parent
REPO_ROOT = SCRIPT_DIR.parents[2]
DATA_DIR = (APP_DIR / "data").resolve()

SHOWCASE = "showcase"

# Path to your compiled DuMux executable.
# Change this to the actual executable name/path.
EXECUTABLE = (REPO_ROOT / "build-cmake/appl/pnm-bubbles/pnm_bubbles").resolve()

# Base input file to modify for each run.
BASE_INPUT = (APP_DIR / f"{SHOWCASE}.input").resolve()

STEADY_RUN = True

# A candidate steady state requires this full clean window without a primary
# invasion of a previously fully wetting, non-outlet pore. Over the same
# window, produced and exited gas mass must balance and retained gas volume
# must remain stable. That same qualifying window supplies the statistics.
# The window starts only at/after STEADY_MIN_TIME.
STEADY_MIN_TIME = 0.5
STEADY_BALANCE_WINDOW_TIME = 1.0
STEADY_FLUX_TOLERANCE = 0.05
STEADY_GAS_VOLUME_TOLERANCE = 0.05
STEADY_FULLY_WETTING_SN_TOLERANCE = 1e-8
STEADY_T_END = 10.0

# Use the same Newton settings for every base showcase.
NEWTON_OPTIONS = {
    "UseLineSearch": "true",
    "EnableSaturationClipping": "true",
    "PlausibilityCheck": "true",
    "SaturationTolerance": "1e-9",
    "MinSteps": 1,
    "MaxSteps": 40,
    "TargetSteps": 4,
    "MaxRelativeShift": "1e-9",
    "Verbosity": 0,
    "EnableDynamicOutput": "false",
}

SLIP_CONDITION = "NoSlip"

# Where all batch runs are written.
if STEADY_RUN:
    if SHOWCASE == "showcase":
        CAMPAIGN_DIR = DATA_DIR / f"campaign_steady_runs_{SLIP_CONDITION.lower()}"
    else:
        CAMPAIGN_DIR = DATA_DIR / f"campaign_steady_runs_{SHOWCASE}_{SLIP_CONDITION.lower()}"
else:
    if SHOWCASE == "showcase":
        CAMPAIGN_DIR = DATA_DIR / f"campaign_runs_{SLIP_CONDITION.lower()}"
    else:
        CAMPAIGN_DIR = DATA_DIR / f"campaign_runs_{SHOWCASE}_{SLIP_CONDITION.lower()}"

# Ryzen 7 7700 has 8 physical cores / 16 threads.
MAX_WORKERS = 6

# Keep a bounded number of futures queued to reduce scheduler/memory overhead.
IN_FLIGHT_FACTOR = 2

# Write partial summary periodically instead of every completed run.
PARTIAL_WRITE_EVERY_N_RESULTS = 1

# Force each DuMux simulation to use at most one computational thread.
ENV_OVERRIDES = {
    # DuMux thread control
    "DUMUX_NUM_THREADS": "1",

    # OpenMP thread control
    "OMP_NUM_THREADS": "1",
    "OMP_THREAD_LIMIT": "1",
    "OMP_DYNAMIC": "FALSE",

    # Common threaded linear-algebra backends
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
}

# ---------------------------------------------------------------------
# # G RUNS adjust G (used for PNM illustrations AND plots)
G_VALUES = [100, 150, 200, 300] # [1, 5, 10, 20, 40, 60, 80, 100, 150, 200, 300]
DETACHMENT_RADII = []
MEAN_PORE_RADII = [70e-6]
STD_PORE_RADII = [20e-6]
DELETION_PROBABILITIES = [0.60]
RANDOM_SEEDS = [30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40]
MAX_DTS = [5e-5] 

# # ---------------------------------------------------------------------
# T RUNS - adjust max dt (used for PNM illustartions)
# G_VALUES = [110]
# DETACHMENT_RADII = []
# MEAN_PORE_RADII = [70e-6]
# STD_PORE_RADII = [20e-6]
# DELETION_PROBABILITIES = [0.60]
# RANDOM_SEEDS = [31] 
# MAX_DTS = [1e-5, 2e-5, 3e-5, 4e-5, 7e-5, 1e-4, 2e-4, 3e-4, 4e-4, 5e-4, 8e-4] 
# MAX_DTS = [5e-4]

# # ---------------------------------------------------------------------
# # P RUNS - adjust pore sizes (used for plot)
# G_VALUES = [100] 
# DETACHMENT_RADII = []
# MEAN_PORE_RADII = [10e-6, 20e-6, 30e-6, 40e-6, 50e-6, 60e-6, 70e-6, 80e-6, 90e-6, 100e-6]
# STD_PORE_RADII = [20e-6]
# DELETION_PROBABILITIES = [0.60]
# RANDOM_SEEDS = [30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40] 
# MAX_DTS = [5e-5] 

# # ---------------------------------------------------------------------
# # D RUNS - adjust gravity, fixed detachment (used for plot)
# G_VALUES = [1, 5, 10, 20, 40, 60, 80, 100, 150, 200, 300]
# DETACHMENT_RADII = [50e-6]
# MEAN_PORE_RADII = [70e-6]
# STD_PORE_RADII = [20e-6]
# DELETION_PROBABILITIES = [0.60]
# RANDOM_SEEDS = [30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40] 
# MAX_DTS = [5e-5] 

# # ---------------------------------------------------------------------
# # S RUNS - adjust seed number (used for PNM illustartions)
# G_VALUES = [100] 
# DETACHMENT_RADII = []
# MEAN_PORE_RADII = [70e-6]
# STD_PORE_RADII = [20e-6]
# DELETION_PROBABILITIES = [0.60]
# RANDOM_SEEDS = [30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40]
# MAX_DTS = [5e-5]

# # ---------------------------------------------------------------------
# # Large RUNS
# G_VALUES = [10, 20, 40, 60, 80]#, 80, 100, 150, 200, 300] 
# DETACHMENT_RADII = []
# MEAN_PORE_RADII = [70e-6]
# STD_PORE_RADII = [20e-6]
# DELETION_PROBABILITIES = [0.60]
# RANDOM_SEEDS = [31, 32, 33, 35]
# MAX_DTS = [5e-5]

# Set this true if you want to overwrite previous run directories.
OVERWRITE_EXISTING_RUNS = False
RERUN_INCOMPLETE_EXISTING_RUNS = True

# Per-worker cache for the base input text.
_BASE_INPUT_TEXT_CACHE: str | None = None

def init_worker(base_input_path: str) -> None:
    global _BASE_INPUT_TEXT_CACHE
    _BASE_INPUT_TEXT_CACHE = Path(base_input_path).read_text()


# ---------------------------------------------------------------------
# Input-file editing helpers
# ---------------------------------------------------------------------
def remove_param(text: str, section: str, key: str) -> str:
    """
    Remove key from [section] if it exists.
    If the key is absent, leave the text unchanged.
    """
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
        rf"^\s*{re.escape(key)}\s*=.*(?:\n|$)",
        re.MULTILINE,
    )

    new_body = key_pattern.sub("", body, count=1)

    return text[:match.start()] + header + new_body + text[match.end():]

def set_param(
    text: str,
    section: str,
    key: str,
    value: Any,
    add_if_missing: bool = False,
) -> str:
    """
    Replace key inside [section], preserving trailing comments when possible.
    Optionally insert the key at the start of an existing section.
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
        if add_if_missing:
            leading_newline = "" if body.startswith("\n") else "\n"
            new_body = f"\n{key} = {value_str}{leading_newline}{body}"
            return text[:match.start()] + header + new_body + text[match.end():]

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
    # Remove obsolete options even when using an older base input.
    text = remove_param(text, "SteadyState", "MeasurementTime")
    text = remove_param(text, "SteadyState", "StopAfterMeasurement")

    text = set_param(text, "BubbleModel", "SlipCondition", SLIP_CONDITION)
    text = set_param(text, "Problem", "gForce", case["g_force"])
    text = set_param(text, "TimeLoop", "MaxTimeStepSize", case["max_dt"])

    # Keep initial dt no larger than max dt
    dt_initial = min(float(get_current_value(base_text, "TimeLoop", "DtInitial")), case["max_dt"])
    text = set_param(text, "TimeLoop", "DtInitial", f"{dt_initial:g}")

    text = set_param(text, "Grid", "MeanPoreInscribedRadius", case["mean_pore_radius"])
    text = set_param(text, "Grid", "StandardDeviationPoreInscribedRadius", case["std_pore_radius"])

    deletion_string = deletion_probability_string(base_text, case["deletion_probability"])
    text = set_param(text, "Grid", "DeletionProbability", deletion_string)
    text = set_param(text, "Grid", "DeletionRandomNumberSeed", case["random_seed"])
    text = set_param(text, "Grid", "ParameterRandomNumberSeed", case["random_seed"])

    for key, value in NEWTON_OPTIONS.items():
        text = set_param(text, "Newton", key, value, add_if_missing=True)

    for key in (
        "ParticleLogging",
        "DebugFluxOutput",
        "DebugParticles",
        "DebugCoupling",
        "DebugDissolution",
        "DebugDissolutionNewton",
        "DebugNewtonFailure",
        "DebugParticlesInjection",
    ):
        text = set_param(text, "Output", key, "false", add_if_missing=True)
    text = set_param(text, "Particles", "DebugOutput", "false", add_if_missing=True)
    text = set_param(text, "InvasionState", "Verbosity", "false")

    text = set_param(text, "Output", "VtkTimeInterval", "1e-1")
    text = set_param(text, "Output", "LoggingTimeInterval", "1e-1")

    if case["detachment_radius"] is None:
        # Leave FixedDetachmentRadius unspecified so the C++ model
        # calculates the detachment radius from gForce.
        text = remove_param(text, "Component", "FixedDetachmentRadius", )
    else:
        text = set_param(
            text,
            "Component",
            "FixedDetachmentRadius",
            case["detachment_radius"],
            add_if_missing=True,
        )

    if STEADY_RUN:
        text = set_param(text, "SteadyState", "Enable", "true")
        text = set_param(text, "SteadyState", "MinTime", STEADY_MIN_TIME)
        text = set_param(text, "SteadyState", "BalanceWindowTime", STEADY_BALANCE_WINDOW_TIME)
        text = set_param(text, "SteadyState", "StopWhenReached", "true", add_if_missing=True)
        text = set_param(text, "SteadyState", "FluxTolerance", STEADY_FLUX_TOLERANCE)
        text = set_param(text, "SteadyState", "GasVolumeTolerance", STEADY_GAS_VOLUME_TOLERANCE)
        text = set_param(text, "SteadyState", "FullyWettingSnTolerance", STEADY_FULLY_WETTING_SN_TOLERANCE)
        text = set_param(text, "TimeLoop", "TEnd", STEADY_T_END)
    else:
        text = set_param(text, "SteadyState", "Enable", "false")
        text = set_param(text, "TimeLoop", "TEnd", "2.0")

    return text


# ---------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------

# Exclude these obsolete columns when rewriting older campaign summaries too.
REMOVED_STAT_FIELDS = {
    "destination_pore_fit_failures",
    "steady_destination_pore_fit_failures",
}

STAT_PATTERNS = {
    "exact_fixed_point_acceptances": r"Exact fixed-point acceptances:\s+([0-9]+)",
    "two_back_acceptances": r"Two-back/two-cycle acceptances:\s+([0-9]+)",
    "coupling_timestep_reductions": r"Coupling timestep reductions:\s+([0-9]+)",

    "bubbles_created": r"Bubbles created:\s+([0-9]+)",
    "bubbles_merged": r"Bubbles merged:\s+([0-9]+)",
    "bubbles_dissolved_invaded": r"Bubbles dissolvedInvaded:\s+([0-9]+)",
    "bubbles_dissolved_stuck": r"Bubbles dissolvedStuck:\s+([0-9]+)",
    "bubbles_stuck": r"Bubbles stuck:\s+([0-9]+)",
    "bubbles_dissolved_too_big": r"Bubbles dissolvedTooBig:\s+([0-9]+)",
    "bubbles_predicted_too_long": r"Bubbles predictedTooLong:\s+([0-9]+)",
    "pore_volume_exceedances": r"Pore-volume exceedances:\s+([0-9]+)",
    "bubbles_stuck_inlet": r"Bubbles stuckInlet:\s+([0-9]+)",
    "bubbles_exited": r"Bubbles exited:\s+([0-9]+)",
    "bubbles_active_final": r"Bubbles active final:\s+([0-9]+)",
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
    "continuum_gas_volume_final_m3": r"Continuum gas volume final:\s+([0-9eE+\-.]+)\s+m\^3",
    "discrete_bubble_volume_final_m3": r"Discrete bubble volume final:\s+([0-9eE+\-.]+)\s+m\^3",
    "total_gas_volume_final_m3": r"Total gas volume final:\s+([0-9eE+\-.]+)\s+m\^3",

    "steady_state_reached": r"Steady state reached:\s+([0-9]+)",
    "steady_state_time_s": r"Steady state time:\s+([0-9eE+\-.]+)\s+s",
    "steady_measurement_duration_s": r"Steady measurement duration:\s+([0-9eE+\-.]+)\s+s",
    "last_invasion_time_s": r"Last invasion time:\s+([0-9eE+\-.]+)\s+s",
    "invasion_state_changes": r"Invasion state changes:\s+([0-9]+)",
    "last_primary_pore_invasion_time_s": r"Last primary pore invasion time:\s+([0-9eE+\-.]+)\s+s",
    "primary_pore_invasions": r"Primary pore invasions:\s+([0-9]+)",
    "steady_measurement_valid": r"Steady measurement valid:\s+([0-9]+)",
    "final_simulation_time_s": r"Final simulation time:\s+([0-9eE+\-.]+)\s+s",
    "first_steady_state_time_s": r"First steady state time:\s+([0-9eE+\-.]+)\s+s",
    "steady_stop_triggered": r"Steady stop triggered:\s+([0-9]+)",
    "steady_stop_time_s": r"Steady stop time:\s+([0-9eE+\-.]+)\s+s",
    "reported_runtime_s": (r"Simulation took\s+([0-9eE+\-.]+)\s+seconds"),

    "steady_exact_fixed_point_acceptances": r"Steady exact fixed-point acceptances:\s+([0-9]+)",
    "steady_two_back_acceptances": r"Steady two-back/two-cycle acceptances:\s+([0-9]+)",
    "steady_coupling_timestep_reductions": r"Steady coupling timestep reductions:\s+([0-9]+)",

    "steady_bubbles_created": r"Steady bubbles created:\s+([0-9]+)",
    "steady_bubbles_merged": r"Steady bubbles merged:\s+([0-9]+)",
    "steady_bubbles_dissolved_invaded": r"Steady bubbles dissolvedInvaded:\s+([0-9]+)",
    "steady_bubbles_dissolved_stuck": r"Steady bubbles dissolvedStuck:\s+([0-9]+)",
    "steady_bubbles_dissolved_too_big": r"Steady bubbles dissolvedTooBig:\s+([0-9]+)",
    "steady_bubbles_predicted_too_long": r"Steady bubbles predictedTooLong:\s+([0-9]+)",
    "steady_bubbles_dissolved_total": r"Steady bubbles dissolved total:\s+([0-9]+)",
    "steady_bubbles_stuck": r"Steady bubbles stuck:\s+([0-9]+)",
    "steady_bubbles_stuck_inlet": r"Steady bubbles stuckInlet:\s+([0-9]+)",
    "steady_bubbles_exited": r"Steady bubbles exited:\s+([0-9]+)",
    "steady_bubbles_active_final": r"Steady bubbles active final:\s+([0-9]+)",
    "steady_bubbles_active_at_start": r"Steady bubbles active at start:\s+([0-9]+)",
    "steady_multi_throat_jumping_bubbles": r"Steady multi-throat jumping bubbles:\s+([0-9]+)",

    "steady_bubbles_created_rate": r"Steady bubbles created rate:\s+([0-9eE+\-.]+)\s+1/s",
    "steady_bubbles_exited_rate": r"Steady bubbles exited rate:\s+([0-9eE+\-.]+)\s+1/s",
    "steady_bubbles_dissolved_rate": r"Steady bubbles dissolved rate:\s+([0-9eE+\-.]+)\s+1/s",

    "steady_gas_produced_total_kg": r"Steady gas produced total:\s+([0-9eE+\-.]+)\s+kg",
    "steady_gas_produced_as_bubbles_kg": r"Steady gas produced as bubbles:\s+([0-9eE+\-.]+)\s+kg",
    "steady_gas_produced_into_continuum_kg": r"Steady gas produced into continuum:\s+([0-9eE+\-.]+)\s+kg",
    "steady_bubble_gas_dissolved_internally_kg": r"Steady bubble gas dissolved internally:\s+([0-9eE+\-.]+)\s+kg",
    "steady_bubble_gas_exited_top_kg": r"Steady bubble gas exited top:\s+([0-9eE+\-.]+)\s+kg",
    "steady_continuum_gas_exited_top_kg": r"Steady continuum gas exited top:\s+([0-9eE+\-.]+)\s+kg",
    "steady_continuum_water_exited_top_kg": r"Steady continuum water exited top:\s+([0-9eE+\-.]+)\s+kg",
    "steady_total_gas_exited_top_kg": r"Steady total gas exited top:\s+([0-9eE+\-.]+)\s+kg",

    "steady_gas_produced_rate_kg_s": r"Steady gas produced rate:\s+([0-9eE+\-.]+)\s+kg/s",
    "steady_total_gas_exited_top_rate_kg_s": r"Steady total gas exited top rate:\s+([0-9eE+\-.]+)\s+kg/s",
    "steady_bubble_gas_exited_top_rate_kg_s": r"Steady bubble gas exited top rate:\s+([0-9eE+\-.]+)\s+kg/s",
    "steady_continuum_gas_exited_top_rate_kg_s": r"Steady continuum gas exited top rate:\s+([0-9eE+\-.]+)\s+kg/s",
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

def existing_run_is_complete(
    parsed: dict[str, Any],
) -> bool:
    """
    Return True when stdout contains the final statistics expected from
    a completed simulation.

    This checks that the run finished, not whether the steady-state
    measurement is scientifically valid.
    """
    required_final_values = [
        "gas_produced_total_kg",
        "final_simulation_time_s",
        "reported_runtime_s",
    ]

    return all(
        parsed.get(name) is not None
        for name in required_final_values
    )

def run_case(case: dict[str, Any]) -> dict[str, Any]:
    run_dir = Path(case["run_dir"])

    rerunning_incomplete = False

    if run_dir.exists():

        # -------------------------------------------------------------
        # Overwrite every existing run when explicitly requested.
        # -------------------------------------------------------------

        if OVERWRITE_EXISTING_RUNS:
            shutil.rmtree(run_dir)

        # -------------------------------------------------------------
        # Otherwise inspect the existing output.
        # -------------------------------------------------------------

        else:
            stdout_path = run_dir / "stdout.log"
            stderr_path = run_dir / "stderr.log"

            stdout_text = ""

            if stdout_path.exists():
                stdout_text = stdout_path.read_text(
                    errors="replace"
                )

                parsed = parse_stdout(stdout_text)

                if existing_run_is_complete(parsed):
                    summary = {
                        **case,
                        "status": "existing_parsed",
                        "returncode": None,

                        # Keep the original simulation runtime in the CSV.
                        "runtime_s": parsed.get(
                            "reported_runtime_s"
                        ),

                        "stdout_log": str(stdout_path),
                        "stderr_log": str(stderr_path),
                        "error_tail": "",
                    }

                    summary.update(parsed)

                    # Ensure runtime_s remains the historical runtime used by the plotting script.
                    summary["runtime_s"] = parsed.get("reported_runtime_s")

                    summary.update(parse_last_gas_exit_row(run_dir))

                    return summary

            # ---------------------------------------------------------
            # Existing directory is incomplete or failed.
            # ---------------------------------------------------------

            if RERUN_INCOMPLETE_EXISTING_RUNS:
                print("Removing incomplete existing run: ", f"{case['run_name']}")

                shutil.rmtree(run_dir)

                rerunning_incomplete = True

            else:
                stderr_text = ""

                if stderr_path.exists():
                    stderr_text = stderr_path.read_text(
                        errors="replace"
                    )

                summary = {
                    **case,
                    "status": (
                        "existing_incomplete_or_failed"
                    ),
                    "returncode": None,
                    "runtime_s": None,
                    "stdout_log": str(stdout_path),
                    "stderr_log": str(stderr_path),
                    "error_tail": "\n".join(
                        (
                            stdout_text
                            + "\n"
                            + stderr_text
                        ).splitlines()[-40:]
                    ),
                }

                if stdout_text:
                    summary.update(
                        parse_stdout(stdout_text)
                    )

                    # Do not allow a missing parsed runtime to replace
                    # runtime_s with an invalid value.
                    summary["runtime_s"] = (
                        summary.get(
                            "reported_runtime_s"
                        )
                    )

                return summary

    # -----------------------------------------------------------------
    # Run a new case, or rerun an incomplete existing case.
    # -----------------------------------------------------------------

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    global _BASE_INPUT_TEXT_CACHE
    if _BASE_INPUT_TEXT_CACHE is None:
        _BASE_INPUT_TEXT_CACHE = BASE_INPUT.read_text()
    base_text = _BASE_INPUT_TEXT_CACHE
    modified_text = make_modified_input(base_text, case)

    input_path = run_dir / f"{SHOWCASE}.input"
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

    wall_runtime_s = time.time() - start

    stdout_text = stdout_path.read_text(errors="replace")
    stderr_text = stderr_path.read_text(errors="replace")

    summary = {
        **case,
        "status": "ok" if completed.returncode == 0 else "failed",
        "returncode": completed.returncode,
        "wall_runtime_s": wall_runtime_s,
        "runtime_s": None,
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
        "error_tail": "",
    }

    summary.update(parse_stdout(stdout_text))
    summary.update(parse_last_gas_exit_row(run_dir))

    # Prefer the executable-reported runtime so runtime_s has the same
    # meaning for both new and previously existing runs.
    if summary.get("reported_runtime_s") is not None:
        summary["runtime_s"] = summary["reported_runtime_s"]
    else:
        # Fall back to Python wall-clock timing if the executable did not
        # print its runtime.
        summary["runtime_s"] = wall_runtime_s

    if completed.returncode != 0:
        summary["error_tail"] = "\n".join((stdout_text + "\n" + stderr_text).splitlines()[-40:])

    return summary


# ---------------------------------------------------------------------
# Campaign setup
# ---------------------------------------------------------------------

def make_cases() -> list[dict[str, Any]]:
    cases = []

    detachment_radii = DETACHMENT_RADII if DETACHMENT_RADII else [None]

    for (g_force,
        detachment_radius,
        mean_r,
        std_r,
        del_prob,
        seed,
        max_dt,
    ) in itertools.product(
        G_VALUES,
        detachment_radii,
        MEAN_PORE_RADII,
        STD_PORE_RADII,
        DELETION_PROBABILITIES,
        RANDOM_SEEDS,
        MAX_DTS,
    ):

        if detachment_radius is None:
            rd_name = ""
        else:
            rd_name = f"_rd{detachment_radius:.0e}"
        run_name = (
            f"{SLIP_CONDITION}_"
            f"G{g_force:g}"
            f"{rd_name}"        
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
            "detachment_radius": detachment_radius,
            "mean_pore_radius": mean_r,
            "std_pore_radius": std_r,
            "deletion_probability": del_prob,
            "random_seed": seed,
            "max_dt": max_dt,
        })

    return cases


def read_summary_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []

    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def row_key(row: dict[str, Any]) -> str:
    """
    Unique identity of a run.

    run_name is best because it contains:
    g, detachment radius, mean radius, std radius, deletion probability, seed, max_dt.
    """
    key = row.get("run_name", "")

    if key is None or str(key).strip() == "":
        key = row.get("run_dir", "")

    return str(key)


def merge_summary_rows(
    old_rows: list[dict[str, Any]],
    new_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Keep old rows, append new rows, and replace rows with the same run_name.
    """
    rows_by_key: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    def insert_or_replace(row: dict[str, Any]) -> None:
        key = row_key(row)

        if key not in rows_by_key:
            order.append(key)

        rows_by_key[key] = row

    for row in old_rows:
        insert_or_replace(row)

    for row in new_rows:
        insert_or_replace(row)

    return [rows_by_key[key] for key in order]


def write_summary_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return

    # Always include these columns even if no current row uses them.
    forced_keys = {
        "error_tail",
        "bubbles_active_final",
    }

    keys = sorted(({key for row in rows for key in row.keys()} | forced_keys) - REMOVED_STAT_FIELDS)

    with TemporaryDirectory(dir=path.parent) as tmp_dir:
        tmp_path = Path(tmp_dir) / path.name
        with tmp_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()

            for row in rows:
                cleaned_row = {}

                for key in keys:
                    value = row.get(key, "")

                    if value is None:
                        value = ""

                    value_str = str(value)
                    value_str = value_str.replace("\r", " ").replace("\n", " ")

                    cleaned_row[key] = value_str

                writer.writerow(cleaned_row)

        tmp_path.replace(path)


def summarize_saved_run(case: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
    run_dir = Path(case["run_dir"])
    stdout_path = run_dir / "stdout.log"
    stderr_path = run_dir / "stderr.log"
    stdout_text = stdout_path.read_text(errors="replace") if stdout_path.is_file() else ""
    parsed = parse_stdout(stdout_text)

    error_tail = ""
    if existing_run_is_complete(parsed):
        status = "existing_parsed"
        same_run = previous.get("status") == "ok" and all(
            previous.get(field) == str(parsed[field])
            for field in ("reported_runtime_s", "final_simulation_time_s", "gas_produced_total_kg")
        )
    else:
        status = "existing_incomplete_or_failed"
        stderr_text = stderr_path.read_text(errors="replace") if stderr_path.is_file() else ""
        error_tail = "\n".join((stdout_text + "\n" + stderr_text).splitlines()[-40:])
        same_run = (
            previous.get("status") == "failed"
            and bool(error_tail.strip())
            and previous.get("error_tail") == error_tail.replace("\n", " ")
        )

    # Only the original runner recorded the process return code and wall time.
    if same_run:
        status = previous["status"]
    wall_runtime_s = previous.get("wall_runtime_s") if same_run else None
    runtime_s = parsed["reported_runtime_s"]
    if runtime_s is None:
        runtime_s = wall_runtime_s

    return {
        **case,
        **parsed,
        **parse_last_gas_exit_row(run_dir),
        "status": status,
        "returncode": previous.get("returncode") if same_run else None,
        "wall_runtime_s": wall_runtime_s,
        "runtime_s": runtime_s,
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
        "error_tail": error_tail,
    }


def refresh_campaign_summary(campaign_dir: str | Path = CAMPAIGN_DIR) -> Path:
    """Refresh the campaign CSVs from saved cases and return the main summary path."""
    campaign_dir = Path(campaign_dir).resolve()
    case_paths = sorted(campaign_dir.glob("*/case.json"))
    if not case_paths:
        raise FileNotFoundError(f"No saved cases with case.json in {campaign_dir}")

    summary_path = campaign_dir / "campaign_summary.csv"
    partial_summary_path = campaign_dir / "campaign_summary_partial.csv"
    previous_rows = merge_summary_rows(
        read_summary_csv(summary_path),
        read_summary_csv(partial_summary_path),
    )
    previous_by_name = {row_key(row): row for row in previous_rows}

    refreshed_rows = []
    for case_path in case_paths:
        case = json.loads(case_path.read_text())
        case["run_name"] = case.get("run_name") or case_path.parent.name
        case["run_dir"] = str(case_path.parent)
        refreshed_rows.append(summarize_saved_run(case, previous_by_name.get(case["run_name"], {})))

    rows = merge_summary_rows(previous_rows, refreshed_rows)
    write_summary_csv(rows, partial_summary_path)
    write_summary_csv(rows, summary_path)
    return summary_path


def main() -> None:
    print(f"Steady run: {STEADY_RUN}")
    print(f"Slip condition: {SLIP_CONDITION}")
    print(f"Parallel simulations: {MAX_WORKERS}")
    print(f"Threads per simulation: {ENV_OVERRIDES['DUMUX_NUM_THREADS']}")
    print(f"Overwrite all existing runs: {OVERWRITE_EXISTING_RUNS}")
    print(f"Rerun incomplete existing runs: {RERUN_INCOMPLETE_EXISTING_RUNS}")
    print(f"Showcase: {SHOWCASE}")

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

    summary_path = CAMPAIGN_DIR / "campaign_summary.csv"
    partial_summary_path = CAMPAIGN_DIR / "campaign_summary_partial.csv"

    completed_results = read_summary_csv(summary_path)
    partial_results = read_summary_csv(partial_summary_path)

    # Rows from the partial summary are inserted last. Therefore, newer
    # partial results replace older completed-summary rows with the same run_name.
    old_results = merge_summary_rows(
        completed_results,
        partial_results,
    )

    print(
        f"Loaded {len(completed_results)} completed-summary rows, "
        f"{len(partial_results)} partial-summary rows, "
        f"and {len(old_results)} unique merged rows."
    )

    print(f"Loaded {len(old_results)} existing summary rows.")

    all_results: list[dict[str, Any]] = []
    pending_cases = iter(cases)
    in_flight_limit = max(1, MAX_WORKERS * IN_FLIGHT_FACTOR)
    in_flight: dict[Any, dict[str, Any]] = {}
    last_partial_write_time = time.time()

    with ProcessPoolExecutor(
        max_workers=MAX_WORKERS,
        initializer=init_worker,
        initargs=(str(BASE_INPUT),),
    ) as executor:
        for _ in range(min(in_flight_limit, len(cases))):
            try:
                case = next(pending_cases)
            except StopIteration:
                break
            future = executor.submit(run_case, case)
            in_flight[future] = case

        while in_flight:
            future = next(as_completed(in_flight))
            result = future.result()
            del in_flight[future]
            all_results.append(result)

            status = str(result.get("status", "unknown"))

            # Existing directories are only parsed during this invocation,
            # so their current runner cost is displayed as zero.
            if status.startswith("existing_") or status.startswith("skipped_existing_"):
                runtime_text = "0.0s"
            else:
                runtime_value = result.get("runtime_s")

                if runtime_value is None:
                    runtime_text = "n/a"
                else:
                    runtime_text = f"{float(runtime_value):.1f}s"

            print(
                f"[{len(all_results):4d}/{len(cases):4d}] "
                f"{str(result.get('status', 'unknown')):>16s} "
                f"{result.get('run_name', '<unknown run>')} "
                f"runtime={runtime_text}"
            )

            try:
                next_case = next(pending_cases)
                next_future = executor.submit(run_case, next_case)
                in_flight[next_future] = next_case
            except StopIteration:
                pass

            # Update summary periodically, so you keep partial results if interrupted
            # without writing every single completion.
            now = time.time()
            if (len(all_results) % PARTIAL_WRITE_EVERY_N_RESULTS == 0):
                merged_partial = merge_summary_rows(old_results, all_results)
                write_summary_csv(merged_partial, partial_summary_path)
                last_partial_write_time = now

    if all_results:
        merged_partial = merge_summary_rows(old_results, all_results)
        write_summary_csv(merged_partial, partial_summary_path)

    merged_final = merge_summary_rows(old_results, all_results)
    write_summary_csv(merged_final, summary_path)

    print(f"\nDone. Summary written to:")
    print(CAMPAIGN_DIR / "campaign_summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary-only",
        metavar="CAMPAIGN_DIR",
        nargs="?",
        const=CAMPAIGN_DIR,
        type=Path,
        help="refresh summary CSVs from saved runs in CAMPAIGN_DIR (default: configured campaign)",
    )
    args = parser.parse_args()
    if args.summary_only is None:
        main()
    else:
        try:
            summary_path = refresh_campaign_summary(args.summary_only)
        except OSError as error:
            parser.exit(1, f"{error}\n")
        print(f"Summary updated: {summary_path}")
