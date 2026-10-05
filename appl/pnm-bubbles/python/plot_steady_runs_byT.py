#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Analyze campaign sensitivity to the maximum simulation time step."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.ticker import FuncFormatter, NullFormatter

SCRIPT_DIR = Path(__file__).resolve().parent
APP_DIR = SCRIPT_DIR.parent
DATA_DIR = APP_DIR / "data"


# =====================================================================
# Matplotlib settings
# =====================================================================

plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
})

FIGURE_SIZE = (6, 4.8)
FIGURE_DPI = 300
FIGURE_MARGINS = {
    "left": 0.18,
    "right": 0.96,
    "bottom": 0.18,
    "top": 0.96,
}


def apply_fixed_figure_layout(fig) -> None:
    """Give every exported plot the same canvas and axes placement."""
    fig.subplots_adjust(**FIGURE_MARGINS)


# =====================================================================
# User settings
# =====================================================================


SUMMARY_CSV_CANDIDATES = [
    DATA_DIR / "campaign_steady_runs_noslip/campaign_summary.csv",
]

VALID_STATUSES = {
    "ok",
    "existing_parsed",
}

# ---------------------------------------------------------------------
# Physical case to keep fixed
# ---------------------------------------------------------------------

PLOT_G_FORCE = 100.0

PLOT_RANDOM_SEED = 31
PLOT_DETACHMENT_RADIUS_M = None

PLOT_MEAN_PORE_RADIUS_M = 70e-6
PLOT_STD_PORE_RADIUS_M = 20e-6
PLOT_DELETION_PROBABILITY = 0.60

OUT_DIR = DATA_DIR / "campaign_steady_runs_noslip" / (
    "plots_timestep_independence_"
    f"G{PLOT_G_FORCE:g}_seed{PLOT_RANDOM_SEED}"
)

# ---------------------------------------------------------------------
# Statistics window
# ---------------------------------------------------------------------

# "steady" uses only the validated steady-state measurement window.
# "full_run" uses the complete simulated interval for every accepted
# run.  Full-run mode is useful when all timestep cases reach the same
# final simulation time but never satisfy the steady-state detector.
STATISTICS_WINDOW = "full_run"

REQUIRE_VALID_STEADY_MEASUREMENT = True

EXPECTED_STEADY_DURATION_S = 1.0
STEADY_DURATION_TOLERANCE_S = 1e-3

# ---------------------------------------------------------------------
# Optional phantom-invasion filtering
#
# For a timestep-independence study I would initially leave this False.
# Otherwise you can accidentally remove precisely the large-dt behaviour
# that you want to diagnose.
# ---------------------------------------------------------------------

FILTER_PHANTOM_INVASIONS = False
MAX_PHANTOM_INVASION_FRACTION = 0.10

# ---------------------------------------------------------------------
# Error bars
#
# With your current campaign there is one seed, so every max_dt normally
# has one observation and there will therefore be no meaningful STD/SEM.
#
# If you later repeat each max_dt with several seeds, the same script
# automatically gives error bars.
# ---------------------------------------------------------------------

USE_SEM_ERROR_BARS = False

MIN_OBSERVATIONS_PER_TIMESTEP = 1

# ---------------------------------------------------------------------
# Plot range
#
# Set to None to determine automatically.
# Example:
#
# X_LIM = (1e-5, 1e-3)
# ---------------------------------------------------------------------

X_LIM = None

# Retain these major ticks and their grid lines, but omit their text to
# keep the densely sampled logarithmic timestep axis readable.
UNLABELED_TIMESTEP_TICKS = {
    4e-5,
    4e-4,
}


# =====================================================================
# Metrics
# =====================================================================

METRIC_COLUMNS = [
    # -------------------------------------------------------------
    # Gas exit
    # -------------------------------------------------------------
    "bubble_gas_exit_rate",
    "continuum_gas_exit_rate",
    "total_gas_exit_rate",
    "bubble_exit_ratio",

    # -------------------------------------------------------------
    # Gas production
    # -------------------------------------------------------------
    "bubble_gas_production_rate",
    "continuum_gas_production_rate",
    "total_gas_production_rate",
    "bubble_production_ratio",

    # -------------------------------------------------------------
    # Gas balance
    # -------------------------------------------------------------
    "gas_balance_relative_mismatch",

    # -------------------------------------------------------------
    # Bubble fate ratios
    # -------------------------------------------------------------
    "bubble_exited_per_created",
    "bubble_transferred_per_created",
    "bubble_merged_per_created",

    # -------------------------------------------------------------
    # Bubble rates
    # -------------------------------------------------------------
    "steady_bubbles_created_rate_for_plot",
    "steady_bubbles_merged_rate_for_plot",
    "steady_bubbles_exited_rate_for_plot",
    "steady_bubbles_dissolved_rate_for_plot",

    # -------------------------------------------------------------
    # Bubble population
    # -------------------------------------------------------------
    "steady_bubbles_active_for_plot",

    # -------------------------------------------------------------
    # Coupling behaviour
    # -------------------------------------------------------------
    "two_back_acceptance_ratio",
    "coupling_acceptances_total",
    "coupling_timestep_reduction_ratio",
    "steady_coupling_timestep_reductions_rate",
    "steady_coupling_timestep_reductions_for_plot",

    # -------------------------------------------------------------
    # Steady-state / runtime
    # -------------------------------------------------------------
    "analysis_duration_s",
    "steady_state_time_s",
    "steady_measurement_duration_s",
    "runtime_s",

    # -------------------------------------------------------------
    # Optional phantom-invasion diagnostics
    # -------------------------------------------------------------
    "phantom_invasions",
    "phantom_invasion_fraction",
]


# =====================================================================
# General helpers
# =====================================================================

def normalize_text_column(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.replace("−", "-", regex=False)
        .str.replace("–", "-", regex=False)
        .str.replace("—", "-", regex=False)
        .str.strip()
    )


def to_numeric_column(series: pd.Series) -> pd.Series:
    cleaned = (
        normalize_text_column(series)
        .str.replace(",", ".", regex=False)
    )

    return pd.to_numeric(
        cleaned,
        errors="coerce",
    )


def safe_divide(
    numerator: pd.Series,
    denominator: pd.Series,
) -> pd.Series:
    return numerator / denominator.where(
        denominator != 0
    )


def column_or_zero(
    df: pd.DataFrame,
    column: str,
) -> pd.Series:
    if column in df.columns:
        return df[column].fillna(0.0)

    return pd.Series(
        0.0,
        index=df.index,
        dtype=float,
    )


def require_columns(
    df: pd.DataFrame,
    columns: list[str],
    context: str,
) -> None:
    missing = [
        column
        for column in columns
        if column not in df.columns
    ]

    if missing:
        raise RuntimeError(
            f"Missing required columns for {context}: {missing}\n"
            "Update the runner parser and regenerate the campaign summary."
        )


def format_number(
    value,
    digits: int = 4,
) -> str:
    if value is None or pd.isna(value):
        return "nan"

    value = float(value)

    if value == 0.0:
        return "0"

    if abs(value) < 1e-3 or abs(value) >= 1e4:
        return f"{value:.{digits}e}"

    return f"{value:.{digits}g}"


def error_statistic_suffix() -> str:
    return (
        "sem"
        if USE_SEM_ERROR_BARS
        else "std"
    )


def error_statistic_label() -> str:
    return (
        "SEM"
        if USE_SEM_ERROR_BARS
        else "STD"
    )


def error_column(
    metric: str,
) -> str:
    return (
        f"{metric}_"
        f"{error_statistic_suffix()}"
    )


def find_summary_csv() -> Path:
    for candidate in SUMMARY_CSV_CANDIDATES:
        if candidate.is_file():
            return candidate

    candidate_text = "\n".join(
        f"  {candidate.resolve()}"
        for candidate in SUMMARY_CSV_CANDIDATES
    )

    raise FileNotFoundError(
        "Could not find a campaign summary.\n"
        "Tried:\n"
        f"{candidate_text}"
    )


# =====================================================================
# Plotting helpers
# =====================================================================

def style_axes(ax) -> None:
    ax.tick_params(
        top=False,
        right=False,
    )

    ax.grid(
        True,
        which="both",
        alpha=0.25,
    )


def timestep_tick_formatter(
    value,
    _position,
) -> str:
    if value <= 0.0:
        return ""

    if any(
        np.isclose(
            value,
            unlabeled_value,
            rtol=1e-12,
            atol=0.0,
        )
        for unlabeled_value in UNLABELED_TIMESTEP_TICKS
    ):
        return ""

    return f"{value:.0e}"


def configure_timestep_axis(
    ax,
    timestep_values,
) -> None:
    timestep_values = np.asarray(
        timestep_values,
        dtype=float,
    )

    timestep_values = timestep_values[
        np.isfinite(timestep_values)
        & (timestep_values > 0.0)
    ]

    if timestep_values.size == 0:
        return

    unique_timesteps = np.sort(
        np.unique(timestep_values)
    )

    ax.set_xscale("log")

    # Explicitly put major ticks on the simulated timestep values.
    ax.set_xticks(
        unique_timesteps.tolist()
    )

    ax.xaxis.set_major_formatter(
        FuncFormatter(
            timestep_tick_formatter
        )
    )

    ax.xaxis.set_minor_formatter(
        NullFormatter()
    )

    for label in ax.get_xticklabels():
        label.set_rotation(30)
        label.set_horizontalalignment("right")

    if X_LIM is not None:
        ax.set_xlim(*X_LIM)


# =====================================================================
# Load campaign
# =====================================================================

def load_raw_campaign() -> pd.DataFrame:
    summary_csv = find_summary_csv()

    print(
        f"Reading campaign summary:\n"
        f"  {summary_csv.resolve()}"
    )

    df = pd.read_csv(
        summary_csv,
        dtype=str,
        na_values=[
            "None",
            "nan",
            "NaN",
            "",
        ],
        keep_default_na=True,
    )

    require_columns(
        df,
        ["status"],
        "campaign status",
    )

    for column in df.columns:
        df[column] = normalize_text_column(
            df[column]
        )

    text_columns = {
        "status",
        "run_dir",
        "run_name",
        "stderr_log",
        "stdout_log",
        "error_tail",
    }

    for column in df.columns:
        if column not in text_columns:
            df[column] = to_numeric_column(
                df[column]
            )

    return df


# =====================================================================
# Fixed-case filtering
# =====================================================================

def filter_fixed_case(
    df: pd.DataFrame,
) -> pd.DataFrame:
    required = [
        "g_force",
        "max_dt",
        "random_seed",
        "detachment_radius",
        "mean_pore_radius",
        "std_pore_radius",
        "deletion_probability",
    ]

    require_columns(
        df,
        required,
        "fixed timestep-independence case",
    )

    mask = np.isclose(
        df["g_force"],
        PLOT_G_FORCE,
        rtol=0.0,
        atol=1e-12,
    )

    mask &= np.isclose(
        df["random_seed"],
        PLOT_RANDOM_SEED,
        rtol=0.0,
        atol=1e-12,
    )

    if PLOT_DETACHMENT_RADIUS_M is None:
        mask &= df["detachment_radius"].isna()
    else:
        mask &= np.isclose(
            df["detachment_radius"],
            PLOT_DETACHMENT_RADIUS_M,
            rtol=1e-12,
            atol=1e-15,
        )

    mask &= np.isclose(
        df["mean_pore_radius"],
        PLOT_MEAN_PORE_RADIUS_M,
        rtol=1e-12,
        atol=1e-15,
    )

    mask &= np.isclose(
        df["std_pore_radius"],
        PLOT_STD_PORE_RADIUS_M,
        rtol=1e-12,
        atol=1e-15,
    )

    mask &= np.isclose(
        df["deletion_probability"],
        PLOT_DELETION_PROBABILITY,
        rtol=0.0,
        atol=1e-12,
    )

    filtered = (
        df.loc[mask]
        .copy()
        .sort_values("max_dt")
        .reset_index(drop=True)
    )

    if filtered.empty:
        raise RuntimeError(
            "No rows match the requested timestep-independence case."
        )

    print(
        "\nFixed timestep-independence case:"
    )
    print(
        f"  G:                    {PLOT_G_FORCE:g}"
    )
    print(
        f"  Random seed:          {PLOT_RANDOM_SEED}"
    )
    print(
        "  Detachment radius:    "
        + (
            "none"
            if PLOT_DETACHMENT_RADIUS_M is None
            else f"{PLOT_DETACHMENT_RADIUS_M:.6e} m"
        )
    )
    print(
        f"  Mean pore radius:     "
        f"{PLOT_MEAN_PORE_RADIUS_M:.6e} m"
    )
    print(
        f"  Pore-radius STD:      "
        f"{PLOT_STD_PORE_RADIUS_M:.6e} m"
    )
    print(
        f"  Deletion probability: "
        f"{PLOT_DELETION_PROBABILITY:g}"
    )
    print(
        f"  Campaign rows:        {len(filtered)}"
    )

    return filtered


# =====================================================================
# Campaign status report
# =====================================================================

def print_case_status(
    df: pd.DataFrame,
) -> None:
    columns = [
        column
        for column in [
            "run_name",
            "max_dt",
            "status",
            "runtime_s",
        ]
        if column in df.columns
    ]

    print(
        "\nSimulation status by maximum timestep:"
    )

    print(
        df[columns]
        .sort_values("max_dt")
        .to_string(
            index=False,
            formatters={
                "max_dt": (
                    lambda value:
                    f"{value:.6e}"
                    if pd.notna(value)
                    else "nan"
                )
            },
        )
    )


# =====================================================================
# Status plot
# =====================================================================

def save_status_vs_timestep(
    df: pd.DataFrame,
) -> None:
    require_columns(
        df,
        [
            "max_dt",
            "status",
        ],
        "status versus timestep plot",
    )

    plot_df = (
        df.dropna(
            subset=[
                "max_dt",
                "status",
            ]
        )
        .loc[
            lambda frame:
            frame["max_dt"] > 0.0
        ]
        .copy()
    )

    if plot_df.empty:
        print(
            "Skipping status-vs-timestep plot: "
            "no valid rows."
        )
        return

    def status_y_value(status: str) -> float:
        if status in VALID_STATUSES:
            return 1.0

        if status == "failed":
            return 0.0

        return 0.5

    plot_df["status_y"] = (
        plot_df["status"]
        .map(status_y_value)
    )

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE
    )

    for status, sub in plot_df.groupby(
        "status"
    ):
        ax.scatter(
            sub["max_dt"],
            sub["status_y"],
            marker="o",
            s=60,
            label=status,
        )

    configure_timestep_axis(
        ax,
        plot_df["max_dt"],
    )

    ax.set_xlabel(
        r"Maximum timestep $\Delta t_{\max}$ [s]"
    )

    ax.set_ylabel(
        "Run status"
    )

    ax.set_yticks(
        [
            0.0,
            0.5,
            1.0,
        ]
    )

    ax.set_yticklabels(
        [
            "Failed",
            "Other",
            "Accepted",
        ]
    )

    ax.set_ylim(
        -0.2,
        1.2,
    )

    style_axes(ax)

    ax.legend(
        loc="best",
    )

    apply_fixed_figure_layout(fig)

    output_path = (
        OUT_DIR
        / "00_run_status_vs_max_timestep.png"
    )

    fig.savefig(
        output_path,
        dpi=FIGURE_DPI,
    )

    plt.close(fig)

    print(
        f"Wrote {output_path}"
    )


# =====================================================================
# Steady-state validation
# =====================================================================

def validate_steady_rows(
    df: pd.DataFrame,
) -> pd.DataFrame:
    require_columns(
        df,
        [
            "steady_state_reached",
            "steady_measurement_duration_s",
        ],
        "steady-state validation",
    )

    valid = (
        df["steady_state_reached"] == 1
    )

    if REQUIRE_VALID_STEADY_MEASUREMENT:
        require_columns(
            df,
            ["steady_measurement_valid"],
            "steady measurement validity",
        )

        valid &= (
            df["steady_measurement_valid"] == 1
        )

    valid &= (
        df["steady_measurement_duration_s"]
        .between(
            EXPECTED_STEADY_DURATION_S
            - STEADY_DURATION_TOLERANCE_S,
            EXPECTED_STEADY_DURATION_S
            + STEADY_DURATION_TOLERANCE_S,
        )
    )

    rejected = df.loc[
        ~valid
    ]

    if not rejected.empty:
        columns = [
            column
            for column in [
                "run_name",
                "max_dt",
                "steady_state_reached",
                "steady_measurement_valid",
                "steady_measurement_duration_s",
            ]
            if column in rejected.columns
        ]

        print(
            "\nAccepted-status runs rejected by "
            "steady-state validation:"
        )

        print(
            rejected[columns]
            .sort_values("max_dt")
            .to_string(index=False)
        )

    before = len(df)

    df = (
        df.loc[valid]
        .copy()
    )

    print(
        "\nSteady-state validation:"
    )
    print(
        f"  Retained: {len(df)}/{before}"
    )

    if df.empty:
        raise RuntimeError(
            "No valid steady-state measurements remain."
        )

    return df


def use_full_run_statistics(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Use the totals printed for the complete simulation interval."""
    source_columns = {
        "steady_measurement_duration_s": "final_simulation_time_s",
        "steady_gas_produced_total_kg": "gas_produced_total_kg",
        "steady_gas_produced_as_bubbles_kg": "gas_produced_as_bubbles_kg",
        "steady_bubble_gas_exited_top_kg": "bubble_gas_exited_top_kg",
        "steady_total_gas_exited_top_kg": "total_gas_exited_top_kg",
        "steady_exact_fixed_point_acceptances": "exact_fixed_point_acceptances",
        "steady_two_back_acceptances": "two_back_acceptances",
        "steady_coupling_timestep_reductions": "coupling_timestep_reductions",
        "steady_bubbles_created": "bubbles_created",
        "steady_bubbles_merged": "bubbles_merged",
        "steady_bubbles_exited": "bubbles_exited",
        "steady_bubbles_active_final": "bubbles_active_final",
        "steady_bubbles_dissolved_invaded": "bubbles_dissolved_invaded",
        "steady_bubbles_dissolved_too_big": "bubbles_dissolved_too_big",
    }

    require_columns(
        df,
        list(source_columns.values()),
        "full-run statistics",
    )

    df = df.copy()

    for target, source in source_columns.items():
        df[target] = df[source]

    df["steady_bubbles_dissolved_total"] = (
        column_or_zero(
            df,
            "bubbles_dissolved_invaded",
        )
        + column_or_zero(
            df,
            "bubbles_dissolved_too_big",
        )
    )

    duration = df["final_simulation_time_s"]
    valid_duration = duration.notna() & (duration > 0.0)

    if not valid_duration.all():
        rejected = df.loc[
            ~valid_duration,
            ["run_name", "max_dt", "final_simulation_time_s"],
        ]
        print(
            "\nAccepted-status runs rejected because their full-run "
            "duration is unavailable:"
        )
        print(
            rejected.sort_values("max_dt").to_string(index=False)
        )
        df = df.loc[valid_duration].copy()

    if df.empty:
        raise RuntimeError(
            "No runs have a positive full simulation duration."
        )

    df["statistics_window"] = "full_run"
    df["analysis_duration_s"] = df["final_simulation_time_s"]

    minimum_duration = df["analysis_duration_s"].min()
    maximum_duration = df["analysis_duration_s"].max()

    print("\nStatistics window:")
    print("  Using complete-run totals (steady state not required).")
    print(
        "  Simulation duration range: "
        f"{minimum_duration:.9g}--{maximum_duration:.9g} s"
    )

    if not np.isclose(
        minimum_duration,
        maximum_duration,
        rtol=1e-9,
        atol=1e-12,
    ):
        print(
            "  WARNING: Runs have different durations; rates remain "
            "comparable, but total event counts do not."
        )

    return df


# =====================================================================
# Phantom invasion calculation / filtering
# =====================================================================

def add_phantom_invasion_fraction(
    df: pd.DataFrame,
) -> pd.DataFrame:
    if (
        "phantom_invasions" not in df.columns
        or "invasion_state_changes" not in df.columns
    ):
        return df

    df = df.copy()

    denominator = (
        df["phantom_invasions"]
        + df["invasion_state_changes"]
    )

    df["phantom_invasion_fraction"] = (
        safe_divide(
            df["phantom_invasions"],
            denominator,
        )
    )

    no_events = (
        denominator == 0
    )

    df.loc[
        no_events,
        "phantom_invasion_fraction",
    ] = 0.0

    return df


def filter_by_phantom_invasion_fraction(
    df: pd.DataFrame,
) -> pd.DataFrame:
    require_columns(
        df,
        [
            "phantom_invasions",
            "invasion_state_changes",
            "phantom_invasion_fraction",
        ],
        "phantom invasion filtering",
    )

    missing = (
        df["phantom_invasion_fraction"]
        .isna()
    )

    too_large = (
        df["phantom_invasion_fraction"]
        > MAX_PHANTOM_INVASION_FRACTION
    )

    reject = (
        missing
        | too_large
    )

    if too_large.any():
        columns = [
            column
            for column in [
                "run_name",
                "max_dt",
                "invasion_state_changes",
                "phantom_invasions",
                "phantom_invasion_fraction",
            ]
            if column in df.columns
        ]

        print(
            "\nRuns rejected because of excessive "
            "phantom-invasion fraction:"
        )

        print(
            df.loc[
                too_large,
                columns,
            ]
            .sort_values("max_dt")
            .to_string(index=False)
        )

    before = len(df)

    df = (
        df.loc[~reject]
        .copy()
    )

    print(
        "\nPhantom-invasion filter:"
    )
    print(
        f"  Maximum fraction: "
        f"{100.0 * MAX_PHANTOM_INVASION_FRACTION:.2f}%"
    )
    print(
        f"  Retained: {len(df)}/{before}"
    )

    if df.empty:
        raise RuntimeError(
            "No rows remain after phantom-invasion filtering."
        )

    return df


# =====================================================================
# Derived timestep-independence quantities
# =====================================================================

def calculate_derived_metrics(
    df: pd.DataFrame,
) -> pd.DataFrame:
    required = [
        "max_dt",
        "steady_measurement_duration_s",

        "steady_gas_produced_total_kg",
        "steady_gas_produced_as_bubbles_kg",

        "steady_bubble_gas_exited_top_kg",
        "steady_total_gas_exited_top_kg",

        "steady_exact_fixed_point_acceptances",
        "steady_two_back_acceptances",
        "steady_coupling_timestep_reductions",

        "steady_bubbles_created",
        "steady_bubbles_merged",
        "steady_bubbles_exited",
        "steady_bubbles_active_final",

        "runtime_s",
    ]

    if STATISTICS_WINDOW == "steady":
        required.append(
            "steady_state_time_s"
        )

    require_columns(
        df,
        required,
        "derived timestep-independence quantities",
    )

    if (
        "steady_bubbles_dissolved_total"
        not in df.columns
    ):
        require_columns(
            df,
            [
                "steady_bubbles_dissolved_invaded",
                "steady_bubbles_dissolved_too_big",
            ],
            "steady dissolved bubble count",
        )

    df = (
        df.loc[
            df["steady_measurement_duration_s"] > 0.0
        ]
        .copy()
    )

    if df.empty:
        raise RuntimeError(
            "No positive steady-state measurement durations."
        )

    duration = (
        df["steady_measurement_duration_s"]
    )

    # -------------------------------------------------------------
    # Gas exit fractions
    # -------------------------------------------------------------

    df["bubble_exit_ratio"] = safe_divide(
        df["steady_bubble_gas_exited_top_kg"],
        df["steady_total_gas_exited_top_kg"],
    )

    # -------------------------------------------------------------
    # Gas production fractions
    # -------------------------------------------------------------

    df["bubble_production_ratio"] = safe_divide(
        df["steady_gas_produced_as_bubbles_kg"],
        df["steady_gas_produced_total_kg"],
    )

    # -------------------------------------------------------------
    # Gas exit rates
    # -------------------------------------------------------------

    df["bubble_gas_exit_rate"] = safe_divide(
        df["steady_bubble_gas_exited_top_kg"],
        duration,
    )

    df["total_gas_exit_rate"] = safe_divide(
        df["steady_total_gas_exited_top_kg"],
        duration,
    )

    df["continuum_gas_exit_rate"] = safe_divide(
        (
            df["steady_total_gas_exited_top_kg"]
            - df["steady_bubble_gas_exited_top_kg"]
        ),
        duration,
    )

    # -------------------------------------------------------------
    # Gas production rates
    # -------------------------------------------------------------

    df["bubble_gas_production_rate"] = safe_divide(
        df["steady_gas_produced_as_bubbles_kg"],
        duration,
    )

    df["total_gas_production_rate"] = safe_divide(
        df["steady_gas_produced_total_kg"],
        duration,
    )

    df["continuum_gas_production_rate"] = safe_divide(
        (
            df["steady_gas_produced_total_kg"]
            - df["steady_gas_produced_as_bubbles_kg"]
        ),
        duration,
    )

    # -------------------------------------------------------------
    # Steady gas balance mismatch
    # -------------------------------------------------------------

    gas_balance_scale = pd.concat(
        [
            df["total_gas_production_rate"].abs(),
            df["total_gas_exit_rate"].abs(),
        ],
        axis=1,
    ).max(axis=1)

    df["gas_balance_relative_mismatch"] = (
        (
            df["total_gas_exit_rate"]
            - df["total_gas_production_rate"]
        )
        .abs()
        / gas_balance_scale.where(
            gas_balance_scale > 1e-30
        )
    )

    # -------------------------------------------------------------
    # Coupling quantities
    # -------------------------------------------------------------

    df["coupling_acceptances_total"] = (
        column_or_zero(
            df,
            "steady_exact_fixed_point_acceptances",
        )
        + column_or_zero(
            df,
            "steady_two_back_acceptances",
        )
    )

    df["two_back_acceptance_ratio"] = safe_divide(
        column_or_zero(
            df,
            "steady_two_back_acceptances",
        ),
        df["coupling_acceptances_total"],
    )

    # Number of reduction events per accepted coupling timestep.
    # This is not the fraction of unique timesteps that were reduced:
    # one timestep may be reduced more than once before acceptance.
    df["coupling_timestep_reduction_ratio"] = safe_divide(
        column_or_zero(
            df,
            "steady_coupling_timestep_reductions",
        ),
        df["coupling_acceptances_total"],
    )

    df[
        "steady_coupling_timestep_reductions_rate"
    ] = safe_divide(
        column_or_zero(
            df,
            "steady_coupling_timestep_reductions",
        ),
        duration,
    )

    df["steady_coupling_timestep_reductions_for_plot"] = column_or_zero(
        df,
        "steady_coupling_timestep_reductions",
    )

    # -------------------------------------------------------------
    # Dissolved / transferred bubbles
    # -------------------------------------------------------------

    dissolved_from_components = (
        column_or_zero(
            df,
            "steady_bubbles_dissolved_invaded",
        )
        + column_or_zero(
            df,
            "steady_bubbles_dissolved_too_big",
        )
    )

    if (
        "steady_bubbles_dissolved_total"
        in df.columns
    ):
        df[
            "steady_bubbles_dissolved_total_for_plot"
        ] = (
            df[
                "steady_bubbles_dissolved_total"
            ]
            .combine_first(
                dissolved_from_components
            )
        )
    else:
        df[
            "steady_bubbles_dissolved_total_for_plot"
        ] = dissolved_from_components

    # -------------------------------------------------------------
    # Fate ratios
    # -------------------------------------------------------------

    created = (
        df["steady_bubbles_created"]
    )

    df[
        "bubble_exited_per_created"
    ] = safe_divide(
        df["steady_bubbles_exited"],
        created,
    )

    df[
        "bubble_transferred_per_created"
    ] = safe_divide(
        df[
            "steady_bubbles_dissolved_total_for_plot"
        ],
        created,
    )

    df[
        "bubble_merged_per_created"
    ] = safe_divide(
        df["steady_bubbles_merged"],
        created,
    )

    # -------------------------------------------------------------
    # Bubble event rates
    # -------------------------------------------------------------

    df[
        "steady_bubbles_created_rate_for_plot"
    ] = safe_divide(
        df["steady_bubbles_created"],
        duration,
    )

    df[
        "steady_bubbles_merged_rate_for_plot"
    ] = safe_divide(
        df["steady_bubbles_merged"],
        duration,
    )

    df[
        "steady_bubbles_exited_rate_for_plot"
    ] = safe_divide(
        df["steady_bubbles_exited"],
        duration,
    )

    df[
        "steady_bubbles_dissolved_rate_for_plot"
    ] = safe_divide(
        df[
            "steady_bubbles_dissolved_total_for_plot"
        ],
        duration,
    )

    # -------------------------------------------------------------
    # Active bubbles
    # -------------------------------------------------------------

    df[
        "steady_bubbles_active_for_plot"
    ] = (
        df["steady_bubbles_active_final"]
    )

    return (
        df.sort_values("max_dt")
        .reset_index(drop=True)
    )


# =====================================================================
# Complete loading / filtering pipeline
# =====================================================================

def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_df = load_raw_campaign()

    case_df = filter_fixed_case(
        raw_df
    )

    print_case_status(
        case_df
    )

    # Keep failed runs in case_df for the status plot, but do not use
    # them as physical/numerical datapoints.
    accepted_df = (
        case_df.loc[
            case_df["status"].isin(
                VALID_STATUSES
            )
        ]
        .copy()
    )

    if accepted_df.empty:
        raise RuntimeError(
            "No accepted runs remain."
        )

    if STATISTICS_WINDOW == "steady":
        accepted_df = validate_steady_rows(
            accepted_df
        )
        accepted_df["statistics_window"] = "steady"
        accepted_df["analysis_duration_s"] = (
            accepted_df["steady_measurement_duration_s"]
        )
    elif STATISTICS_WINDOW == "full_run":
        accepted_df = use_full_run_statistics(
            accepted_df
        )
    else:
        raise ValueError(
            "STATISTICS_WINDOW must be 'steady' or 'full_run', "
            f"not {STATISTICS_WINDOW!r}."
        )

    accepted_df = (
        add_phantom_invasion_fraction(
            accepted_df
        )
    )

    if FILTER_PHANTOM_INVASIONS:
        accepted_df = (
            filter_by_phantom_invasion_fraction(
                accepted_df
            )
        )
    else:
        print(
            "\nPhantom-invasion filtering is disabled."
        )

    accepted_df = calculate_derived_metrics(
        accepted_df
    )

    return case_df, accepted_df


# =====================================================================
# Aggregate by maximum timestep
# =====================================================================

def aggregate_by_timestep(
    df: pd.DataFrame,
) -> pd.DataFrame:
    excluded_metrics = set()

    if STATISTICS_WINDOW == "full_run":
        excluded_metrics.update({
            "steady_state_time_s",
            "steady_measurement_duration_s",
        })

    metric_columns = [
        column
        for column in METRIC_COLUMNS
        if (
            column in df.columns
            and column not in excluded_metrics
        )
    ]

    if not metric_columns:
        raise RuntimeError(
            "No metric columns are available."
        )

    grouped = (
        df.groupby(
            "max_dt",
            dropna=False,
        )
    )

    statistics = (
        grouped[metric_columns]
        .agg(
            [
                "mean",
                "std",
                "count",
            ]
        )
    )

    statistics.columns = [
        f"{metric}_{statistic}"
        for metric, statistic
        in statistics.columns
    ]

    statistics = (
        statistics.reset_index()
    )

    for metric in metric_columns:
        statistics[
            f"{metric}_sem"
        ] = (
            statistics[
                f"{metric}_std"
            ]
            / np.sqrt(
                statistics[
                    f"{metric}_count"
                ]
            )
        )

    metadata = (
        df.groupby(
            "max_dt",
            dropna=False,
        )
        .agg(
            run_count=(
                "run_name",
                "size",
            ),
            unique_seed_count=(
                "random_seed",
                "nunique",
            ),
        )
        .reset_index()
    )

    result = (
        statistics
        .merge(
            metadata,
            on="max_dt",
            how="left",
        )
        .sort_values("max_dt")
        .reset_index(drop=True)
    )

    before = len(result)

    result = (
        result.loc[
            result["run_count"]
            >= MIN_OBSERVATIONS_PER_TIMESTEP
        ]
        .copy()
    )

    print(
        "\nTimestep aggregation:"
    )
    print(
        f"  Retained timestep values: {len(result)}"
    )
    print(
        f"  Dropped timestep values:  "
        f"{before - len(result)}"
    )

    if result.empty:
        raise RuntimeError(
            "No timestep values have enough observations."
        )

    return result


# =====================================================================
# Printed timestep summary
# =====================================================================

def mean_error_text(
    row: pd.Series,
    metric: str,
) -> str:
    mean_value = row.get(
        f"{metric}_mean"
    )

    uncertainty = row.get(
        error_column(metric)
    )

    if pd.isna(mean_value):
        return ""

    if pd.isna(uncertainty):
        return format_number(
            mean_value
        )

    return (
        f"{format_number(mean_value)}"
        f" ± "
        f"{format_number(uncertainty)}"
    )


def print_timestep_summary(
    df: pd.DataFrame,
) -> None:
    rows = []

    reference_row = df.loc[
        df["max_dt"].idxmin()
    ]
    reference_exit_ratio = reference_row.get(
        "bubble_exit_ratio_mean"
    )

    window_time_heading = (
        "duration [s]"
        if STATISTICS_WINDOW == "full_run"
        else "steady time [s]"
    )
    window_time_metric = (
        "analysis_duration_s"
        if STATISTICS_WINDOW == "full_run"
        else "steady_state_time_s"
    )

    for _, row in df.iterrows():
        rows.append({
            "max dt [s]": (
                f"{row['max_dt']:.6e}"
            ),
            "runs": int(
                row["run_count"]
            ),
            "exit ratio": mean_error_text(
                row,
                "bubble_exit_ratio",
            ),
            "exit ratio deviation [%]": (
                format_number(
                    100.0
                    * (
                        row["bubble_exit_ratio_mean"]
                        - reference_exit_ratio
                    )
                    / reference_exit_ratio
                )
                if (
                    pd.notna(reference_exit_ratio)
                    and abs(reference_exit_ratio) > 1e-30
                    and pd.notna(row["bubble_exit_ratio_mean"])
                )
                else ""
            ),
            "production ratio": mean_error_text(
                row,
                "bubble_production_ratio",
            ),
            "two-cycle ratio": mean_error_text(
                row,
                "two_back_acceptance_ratio",
            ),
            "time steps": mean_error_text(
                row,
                "coupling_acceptances_total",
            ),
            "time-step reductions": mean_error_text(
                row,
                "steady_coupling_timestep_reductions_for_plot",
            ),
            "time-step reductionRatio": str(  
                        float(mean_error_text(row, "steady_coupling_timestep_reductions_for_plot"))
                        / float(mean_error_text(row, "coupling_acceptances_total"))
                        ),
            window_time_heading: mean_error_text(
                row,
                window_time_metric,
            ),
            "runtime [s]": mean_error_text(
                row,
                "runtime_s",
            ),
        })

    print(
        f"\nTimestep-independence results "
        f"(mean ± {error_statistic_label()}):"
    )

    print(
        pd.DataFrame(rows)
        .to_string(index=False)
    )


# =====================================================================
# Generic single-metric plot
# =====================================================================

def save_metric_vs_timestep(
    df: pd.DataFrame,
    metric: str,
    ylabel: str,
    filename: str,
    ylim: tuple[
        float | None,
        float | None,
    ] | None = None,
    yscale: str = "linear",
) -> None:
    mean_column = (
        f"{metric}_mean"
    )

    uncertainty_column = (
        error_column(metric)
    )

    count_column = (
        f"{metric}_count"
    )

    required = [
        "max_dt",
        mean_column,
        uncertainty_column,
        count_column,
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        print(
            f"Skipping {filename}: "
            f"missing columns {missing}"
        )
        return

    plot_df = (
        df.loc[
            df[count_column]
            >= MIN_OBSERVATIONS_PER_TIMESTEP
        ]
        .dropna(
            subset=[
                "max_dt",
                mean_column,
            ]
        )
        .sort_values("max_dt")
        .copy()
    )

    if plot_df.empty:
        print(
            f"Skipping {filename}: "
            "no valid datapoints."
        )
        return

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE
    )

    ax.errorbar(
        plot_df["max_dt"],
        plot_df[mean_column],
        yerr=plot_df[
            uncertainty_column
        ].fillna(0.0),
        marker="o",
        linestyle="-",
        markersize=6,
        linewidth=1.4,
        capsize=4,
        label=(
            f"Mean ± "
            f"{error_statistic_label()}"
        ),
    )

    configure_timestep_axis(
        ax,
        plot_df["max_dt"],
    )

    ax.set_xlabel(
        r"Maximum timestep $\Delta t_{\max}$ [s]"
    )

    ax.set_ylabel(
        ylabel
    )

    ax.set_yscale(
        yscale
    )

    if ylim is not None:
        ax.set_ylim(
            *ylim
        )

    style_axes(ax)

    # Only show uncertainty legend if at least one timestep contains
    # more than one observation.
    if (
        plot_df[count_column] > 1
    ).any():
        ax.legend(
            loc="best"
        )

    apply_fixed_figure_layout(fig)

    output_path = (
        OUT_DIR / filename
    )

    fig.savefig(
        output_path,
        dpi=FIGURE_DPI,
    )

    plt.close(fig)

    print(
        f"Wrote {output_path}"
    )


# =====================================================================
# Generic combined-metric timestep plot
# =====================================================================

def save_combined_metrics_vs_timestep(
    df: pd.DataFrame,
    metrics: list[
        tuple[str, str, str]
    ],
    ylabel: str,
    filename: str,
    ylim: tuple[
        float | None,
        float | None,
    ] | None = None,
    legend_location: str = "best",
) -> None:
    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE
    )

    plotted = False

    timestep_values = []

    for metric, label, marker in metrics:
        mean_column = (
            f"{metric}_mean"
        )

        uncertainty_column = (
            error_column(metric)
        )

        count_column = (
            f"{metric}_count"
        )

        required = [
            "max_dt",
            mean_column,
            uncertainty_column,
            count_column,
        ]

        if any(
            column not in df.columns
            for column in required
        ):
            print(
                f"Skipping {label} in {filename}: "
                "missing aggregated columns."
            )
            continue

        sub = (
            df.loc[
                df[count_column]
                >= MIN_OBSERVATIONS_PER_TIMESTEP
            ]
            .dropna(
                subset=[
                    "max_dt",
                    mean_column,
                ]
            )
            .sort_values("max_dt")
            .copy()
        )

        if sub.empty:
            continue

        ax.errorbar(
            sub["max_dt"],
            sub[mean_column],
            yerr=sub[
                uncertainty_column
            ].fillna(0.0),
            marker=marker,
            linestyle="-",
            markersize=6,
            linewidth=1.4,
            capsize=3,
            label=label,
        )

        timestep_values.extend(
            sub["max_dt"].tolist()
        )

        plotted = True

    if not plotted:
        plt.close(fig)

        print(
            f"Skipping {filename}: "
            "no valid quantities."
        )

        return

    configure_timestep_axis(
        ax,
        timestep_values,
    )

    ax.set_xlabel(
        r"Maximum timestep $\Delta t_{\max}$ [s]"
    )

    ax.set_ylabel(
        ylabel
    )

    if ylim is not None:
        ax.set_ylim(
            *ylim
        )

    style_axes(ax)

    ax.legend(
        loc=legend_location
    )

    apply_fixed_figure_layout(fig)

    output_path = (
        OUT_DIR / filename
    )

    fig.savefig(
        output_path,
        dpi=FIGURE_DPI,
    )

    plt.close(fig)

    print(
        f"Wrote {output_path}"
    )


# =====================================================================
# Relative difference to smallest timestep
# =====================================================================

def save_relative_deviation_vs_timestep(
    df: pd.DataFrame,
    metrics: list[
        tuple[str, str, str]
    ],
    filename: str,
    ylabel: str = (
        "Relative deviation from "
        "smallest timestep [%]"
    ),
) -> None:
    if df.empty:
        return

    reference_dt = (
        df["max_dt"].min()
    )

    reference_row = (
        df.loc[
            np.isclose(
                df["max_dt"],
                reference_dt,
                rtol=0.0,
                atol=0.0,
            )
        ]
        .iloc[0]
    )

    print(
        f"\nReference timestep for {filename}: "
        f"{reference_dt:.6e} s"
    )

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE
    )

    plotted = False

    for metric, label, marker in metrics:
        mean_column = (
            f"{metric}_mean"
        )

        if mean_column not in df.columns:
            continue

        reference_value = (
            reference_row[
                mean_column
            ]
        )

        if (
            pd.isna(reference_value)
            or abs(reference_value) <= 1e-30
        ):
            print(
                f"Skipping relative deviation "
                f"for {metric}: invalid reference value."
            )
            continue

        sub = (
            df.dropna(
                subset=[
                    "max_dt",
                    mean_column,
                ]
            )
            .sort_values("max_dt")
            .copy()
        )

        if sub.empty:
            continue

        sub["relative_deviation_percent"] = (
            100.0
            * (
                sub[mean_column]
                - reference_value
            )
            / reference_value
        )

        ax.plot(
            sub["max_dt"],
            sub[
                "relative_deviation_percent"
            ],
            marker=marker,
            linestyle="-",
            linewidth=1.4,
            markersize=6,
            label=label,
        )

        plotted = True

    if not plotted:
        plt.close(fig)

        print(
            f"Skipping {filename}: "
            "no relative deviations could be calculated."
        )

        return

    ax.axhline(
        0.0,
        linewidth=1.0,
    )

    ax.set_ylim(-4, 4)

    configure_timestep_axis(
        ax,
        df["max_dt"],
    )

    ax.set_xlabel(
        r"Maximum timestep $\Delta t_{\max}$ [s]"
    )

    ax.set_ylabel(
        ylabel
    )

    style_axes(ax)

    ax.legend(
        loc="best"
    )

    apply_fixed_figure_layout(fig)

    output_path = (
        OUT_DIR / filename
    )

    fig.savefig(
        output_path,
        dpi=FIGURE_DPI,
    )

    plt.close(fig)

    print(
        f"Wrote {output_path}"
    )


# =====================================================================
# Main
# =====================================================================

def main() -> None:
    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "=================================================="
    )
    print(
        "TIMESTEP-INDEPENDENCE ANALYSIS"
    )
    print(
        "=================================================="
    )

    print(
        f"Error bars: "
        f"{error_statistic_label()}"
    )
    print(
        "Statistics window: "
        + (
            "complete simulation"
            if STATISTICS_WINDOW == "full_run"
            else "validated steady-state measurement"
        )
    )

    # -------------------------------------------------------------
    # Read campaign
    # -------------------------------------------------------------

    case_df, accepted_df = (
        load_data()
    )

    # -------------------------------------------------------------
    # Status plot includes failed runs.
    # -------------------------------------------------------------

    save_status_vs_timestep(
        case_df
    )

    # -------------------------------------------------------------
    # Save accepted raw datapoints.
    # -------------------------------------------------------------

    accepted_path = (
        OUT_DIR
        / "accepted_timestep_datapoints.csv"
    )

    accepted_df.to_csv(
        accepted_path,
        index=False,
    )

    print(
        f"\nWrote {accepted_path}"
    )

    # -------------------------------------------------------------
    # Aggregate by max_dt.
    # -------------------------------------------------------------

    timestep_df = (
        aggregate_by_timestep(
            accepted_df
        )
    )

    summary_filename = (
        "full_run_statistics_by_max_timestep.csv"
        if STATISTICS_WINDOW == "full_run"
        else "steady_statistics_by_max_timestep.csv"
    )

    summary_path = OUT_DIR / summary_filename

    timestep_df.to_csv(
        summary_path,
        index=False,
    )

    print(
        f"Wrote {summary_path}"
    )

    print_timestep_summary(
        timestep_df
    )

    # =============================================================
    # 1. Bubble gas exit ratio
    # =============================================================

    save_metric_vs_timestep(
        df=timestep_df,
        metric="bubble_exit_ratio",
        ylabel="Bubble gas exit ratio [-]",
        filename=(
            "01a_bubble_exit_ratio"
            "_vs_max_timestep.png"
        ),
        ylim=(0.0, 1.0),
    )

    # =============================================================
    # 1b. Gas exit rates
    # =============================================================

    save_combined_metrics_vs_timestep(
        df=timestep_df,
        metrics=[
            (
                "bubble_gas_exit_rate",
                "Bubble",
                "o",
            ),
            (
                "continuum_gas_exit_rate",
                "Continuum",
                "s",
            ),
            (
                "total_gas_exit_rate",
                "Total",
                "^",
            ),
        ],
        ylabel=r"Gas exit rate [$\mathrm{kg/s}$]",
        filename=(
            "01b_gas_exit_rates"
            "_vs_max_timestep.png"
        ),
        ylim=(0.0, None),
        legend_location="best",
    )

    # =============================================================
    # 2. Bubble gas production ratio
    # =============================================================

    save_metric_vs_timestep(
        df=timestep_df,
        metric="bubble_production_ratio",
        ylabel="Bubble gas production ratio [-]",
        filename=(
            "02a_bubble_production_ratio"
            "_vs_max_timestep.png"
        ),
        ylim=(0.0, 1.0),
    )

    # =============================================================
    # 2b. Gas production rates
    # =============================================================

    save_combined_metrics_vs_timestep(
        df=timestep_df,
        metrics=[
            (
                "bubble_gas_production_rate",
                "Bubble",
                "o",
            ),
            (
                "continuum_gas_production_rate",
                "Continuum",
                "s",
            ),
            (
                "total_gas_production_rate",
                "Total",
                "^",
            ),
        ],
        ylabel=r"Gas production rate [$\mathrm{kg/s}$]",
        filename=(
            "02b_gas_production_rates"
            "_vs_max_timestep.png"
        ),
        ylim=(0.0, None),
        legend_location="best",
    )

    # =============================================================
    # 3. Bubble event rates
    # =============================================================

    save_combined_metrics_vs_timestep(
        df=timestep_df,
        metrics=[
            (
                "steady_bubbles_created_rate_for_plot",
                "Created",
                "o",
            ),
            (
                "steady_bubbles_merged_rate_for_plot",
                "Merged",
                "s",
            ),
            (
                "steady_bubbles_exited_rate_for_plot",
                "Exited",
                "^",
            ),
            (
                "steady_bubbles_dissolved_rate_for_plot",
                "Transferred",
                "D",
            ),
        ],
        ylabel="Bubble event rate [1/s]",
        filename=(
            "03a_bubble_event_rates"
            "_vs_max_timestep.png"
        ),
        ylim=(0.0, None),
        legend_location="best",
    )

    # =============================================================
    # 3b. Bubble fate ratios
    # =============================================================

    save_combined_metrics_vs_timestep(
        df=timestep_df,
        metrics=[
            (
                "bubble_exited_per_created",
                "Exited",
                "o",
            ),
            (
                "bubble_transferred_per_created",
                "Transferred",
                "s",
            ),
            (
                "bubble_merged_per_created",
                "Merged",
                "^",
            ),
        ],
        ylabel="Bubble fate ratio [-]",
        filename=(
            "03b_bubble_fate_ratios"
            "_vs_max_timestep.png"
        ),
        ylim=(0.0, 1.0),
        legend_location="best",
    )

    # =============================================================
    # 4. Active bubbles
    # =============================================================

    save_metric_vs_timestep(
        df=timestep_df,
        metric="steady_bubbles_active_for_plot",
        ylabel="Active bubbles [-]",
        filename=(
            "04_active_bubbles"
            "_vs_max_timestep.png"
        ),
        ylim=(0.0, None),
    )

    # =============================================================
    # 5a. Two-cycle acceptance ratio
    # =============================================================

    save_metric_vs_timestep(
        df=timestep_df,
        metric="two_back_acceptance_ratio",
        ylabel="Two-cycle acceptance ratio [-]",
        filename=(
            "05a_two_cycle_acceptance_ratio"
            "_vs_max_timestep.png"
        ),
        ylim=(0.0, 1.0),
    )

    # =============================================================
    # 5b. Coupling timestep reductions
    # =============================================================

    save_metric_vs_timestep(
        df=timestep_df,
        metric=(
            "steady_coupling_timestep_reductions_rate"
        ),
        ylabel=(
            "Coupling timestep reduction rate [1/s]"
        ),
        filename=(
            "05b_coupling_timestep_reduction_rate"
            "_vs_max_timestep.png"
        ),
        ylim=(0.0, None),
    )

    save_metric_vs_timestep(
        df=timestep_df,
        metric="steady_coupling_timestep_reductions_for_plot",
        ylabel="Coupling timestep reductions [-]",
        filename=(
            "05c_coupling_timestep_reductions"
            "_vs_max_timestep.png"
        ),
        ylim=(0.0, None),
    )

    # =============================================================
    # 5d. Coupling outcomes per accepted timestep
    # =============================================================

    save_combined_metrics_vs_timestep(
        df=timestep_df,
        metrics=[
            (
                "two_back_acceptance_ratio",
                "two-cycle acceptance ratio",
                "o",
            ),
            (
                "coupling_timestep_reduction_ratio",
                "timestep reduction ratio",
                "s",
            ),
        ],
        ylabel="Coupling events per accepted timestep [-]",
        filename=(
            "05d_coupling_event_ratios"
            "_vs_max_timestep.png"
        ),
        ylim=(0.0, None),
        legend_location="best",
    )

    # =============================================================
    # 6. Analysis-window diagnostic
    # =============================================================

    if STATISTICS_WINDOW == "full_run":
        save_metric_vs_timestep(
            df=timestep_df,
            metric="analysis_duration_s",
            ylabel="Simulation duration [s]",
            filename=(
                "06_simulation_duration"
                "_vs_max_timestep.png"
            ),
            ylim=(0.0, None),
        )
    else:
        save_metric_vs_timestep(
            df=timestep_df,
            metric="steady_state_time_s",
            ylabel="Steady-state detection time [s]",
            filename=(
                "06_steady_state_time"
                "_vs_max_timestep.png"
            ),
            ylim=(0.0, None),
        )

    # =============================================================
    # 7. Runtime
    # =============================================================

    save_metric_vs_timestep(
        df=timestep_df,
        metric="runtime_s",
        ylabel="Runtime [s]",
        filename=(
            "07_runtime"
            "_vs_max_timestep.png"
        ),
        ylim=(0.0, None),
    )

    # =============================================================
    # 8. Gas-balance mismatch
    # =============================================================

    save_metric_vs_timestep(
        df=timestep_df,
        metric="gas_balance_relative_mismatch",
        ylabel=(
            "Full-run gas-balance mismatch [-]"
            if STATISTICS_WINDOW == "full_run"
            else "Steady gas-balance mismatch [-]"
        ),
        filename=(
            "08_gas_balance_mismatch"
            "_vs_max_timestep.png"
        ),
        ylim=(0.0, None),
    )

    # =============================================================
    # 9. Phantom invasions, if available
    # =============================================================

    if (
        "phantom_invasion_fraction_mean"
        in timestep_df.columns
    ):
        save_metric_vs_timestep(
            df=timestep_df,
            metric="phantom_invasion_fraction",
            ylabel="Phantom invasion fraction [-]",
            filename=(
                "09a_phantom_invasion_fraction"
                "_vs_max_timestep.png"
            ),
            ylim=(0.0, None),
        )

    if (
        "phantom_invasions_mean"
        in timestep_df.columns
    ):
        save_metric_vs_timestep(
            df=timestep_df,
            metric="phantom_invasions",
            ylabel="Phantom invasions [-]",
            filename=(
                "09b_phantom_invasions"
                "_vs_max_timestep.png"
            ),
            ylim=(0.0, None),
        )

    # =============================================================
    # 10. Relative timestep convergence of the important ratios
    #
    # Reference = smallest successful max_dt available in the
    # campaign.
    # =============================================================

    save_relative_deviation_vs_timestep(
        df=timestep_df,
        metrics=[
            (
                "bubble_exit_ratio",
                "Bubble exit ratio",
                "o",
            ),
            (
                "bubble_production_ratio",
                "Bubble production ratio",
                "s",
            ),
            (
                "bubble_exited_per_created",
                "Exited / created",
                "^",
            ),
            (
                "bubble_transferred_per_created",
                "Transferred / created",
                "D",
            ),
            (
                "bubble_merged_per_created",
                "Merged / created",
                "v",
            ),
        ],
        filename=(
            "10_relative_deviation_ratios"
            "_vs_max_timestep.png"
        ),
    )

    # =============================================================
    # 11. Relative timestep convergence of gas exit rates
    # =============================================================

    save_relative_deviation_vs_timestep(
        df=timestep_df,
        metrics=[
            (
                "bubble_gas_exit_rate",
                "Bubble",
                "o",
            ),
            (
                "continuum_gas_exit_rate",
                "Continuum",
                "s",
            ),
            (
                "total_gas_exit_rate",
                "Total",
                "^",
            ),
        ],
        filename=(
            "11_relative_deviation_gas_exit_rates"
            "_vs_max_timestep.png"
        ),
    )

    # =============================================================
    # 12. Relative timestep convergence of bubble event rates
    # =============================================================

    save_relative_deviation_vs_timestep(
        df=timestep_df,
        metrics=[
            (
                "steady_bubbles_created_rate_for_plot",
                "Created",
                "o",
            ),
            (
                "steady_bubbles_merged_rate_for_plot",
                "Merged",
                "s",
            ),
            (
                "steady_bubbles_exited_rate_for_plot",
                "Exited",
                "^",
            ),
            (
                "steady_bubbles_dissolved_rate_for_plot",
                "Transferred",
                "D",
            ),
        ],
        filename=(
            "12_relative_deviation_bubble_rates"
            "_vs_max_timestep.png"
        ),
    )

    # -------------------------------------------------------------
    # Done
    # -------------------------------------------------------------

    print(
        "\n=================================================="
    )
    print(
        "TIMESTEP-INDEPENDENCE ANALYSIS COMPLETE"
    )
    print(
        "=================================================="
    )

    print(
        f"Plots written to:\n"
        f"  {OUT_DIR.resolve()}"
    )


if __name__ == "__main__":
    main()
