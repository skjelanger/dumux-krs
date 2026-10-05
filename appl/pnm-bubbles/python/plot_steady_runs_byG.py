#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Analyze and plot steady campaign results versus effective gravity."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from matplotlib.ticker import (
    AutoMinorLocator,
    LogLocator,
    ScalarFormatter,
    FuncFormatter,
    NullFormatter,
)

from PIL import Image
from matplotlib.offsetbox import (
    OffsetImage,
    AnnotationBbox,
    TextArea,
)

SCRIPT_DIR = Path(__file__).resolve().parent
APP_DIR = SCRIPT_DIR.parent
DATA_DIR = APP_DIR / "data"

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
    "left": 0.1,
    "right": 0.96,
    "bottom": 0.12,
    "top": 0.96,
}


def apply_fixed_figure_layout(fig) -> None:
    """Give every exported plot the same canvas and axes placement."""
    fig.subplots_adjust(**FIGURE_MARGINS)

# ---------------------------------------------------------------------
# User settings
# ---------------------------------------------------------------------

CAMPAIGN_DIR = DATA_DIR / "campaign_steady_runs_noslip"
SUMMARY_CSV = CAMPAIGN_DIR / "campaign_summary.csv"
OUT_DIR = CAMPAIGN_DIR / "plots_steady_collapsed_vs_g"

VALID_STATUSES = {"ok", "existing_parsed"}
PLOT_G_VALUES = [1, 5, 10, 20, 40, 60, 80, 100, 150, 200, 300]
UNLABELED_G_TICKS = {5, 10}
PLOT_MAX_DTS = [5e-5]
PLOT_DELETION_PROBABILITY = 0.60
MEAN_PORE_RADIUS_M = 70e-6

# "gravity_derived" keeps runs where Component.FixedDetachmentRadius was not set.
# Set to "all" in wrappers that apply their own detachment-radius selection.
DETACHMENT_RADIUS_SELECTION = "gravity_derived"
COMBINED_GAS_RATES_LEGEND_LOC = "lower right"

# Wrappers for fixed-radius campaigns can set this to add companion gas-rate
# plots with the mismatch from the gravity-derived detachment radius below.
DETACHMENT_DEVIATION_REFERENCE_RADIUS_M = None

REQUIRE_VALID_STEADY_MEASUREMENT = True
EXPECTED_STEADY_DURATION_S = 1.0
STEADY_DURATION_TOLERANCE_S = 1e-3

FILTER_ESTIMATED_MAX_DT = True
DT_FILTER_RELATIVE_TOLERANCE = 1e-12
USE_STOKES_VELOCITY_FOR_DT = True

# True: error bars show the standard error of the mean.
# False: error bars show the standard deviation.
USE_SEM_ERROR_BARS = False

# show every accepted simulation as an individual point
PLOT_INDIVIDUAL_POINTS = False

# Keep large, overlapping uncertainty ranges visible without letting them
# dominate the mean markers or individual observations.
ERROR_BAR_ALPHA = 0.6
ERROR_BAR_LINEWIDTH = 1.5
ERROR_BAR_CAPSIZE = 2.5

# "all_points":
# Every accepted (seed, max_dt) simulation is one statistical datapoint.
#
# "seed_balanced":
# First average accepted timestep values within each seed,
# then calculate the mean, STD, and SEM across the per-seed means.
AGGREGATION_MODE = "all_points"

MIN_OBSERVATIONS_PER_GRAVITY = 2

MIN_THROAT_LENGTH_BY_SEED_M = {
    30: 6.62583e-05,
    31: 5.31126e-05,
    32: 6.39472e-05,
    33: 9.02027e-05,
    34: 5.83451e-05,
    35: 6.65447e-05,
    36: 6.30107e-05,
    37: 4.4285e-05,
    38: 9.52261e-05,
    39: 7.44521e-05,
    40: 7.33852e-05,
}


ILLUSTRATION_DIR = APP_DIR / "illustrations"
PNM_INLET_IMAGE = ILLUSTRATION_DIR / "PNM_inlet.png"
PNM_OUTLET_IMAGE = ILLUSTRATION_DIR / "PNM_outlet.png"

# ---------------------------------------------------------------------
# Metrics to average over all accepted timestep datapoints
# ---------------------------------------------------------------------

METRIC_COLUMNS = [
    # Gas exit rates
    "bubble_gas_exit_rate",
    "continuum_gas_exit_rate",
    "total_gas_exit_rate",

    # Gas production rates
    "bubble_gas_production_rate",
    "continuum_gas_production_rate",
    "total_gas_production_rate",

    # Bubble fate/event ratios
    "bubble_exited_per_created",
    "bubble_transferred_per_created",
    "bubble_merged_per_created",

    # Existing quantities
    "bubble_exit_ratio",
    "bubble_production_ratio",
    "steady_bubbles_created_rate_for_plot",
    "steady_bubbles_merged_rate_for_plot",
    "steady_bubbles_exited_rate_for_plot",
    "steady_bubbles_dissolved_rate_for_plot",
    "steady_bubbles_active_for_plot",
    "two_back_acceptance_ratio",
    "steady_coupling_timestep_reductions_rate",
    "steady_state_time_s",
    "final_simulation_time_s",
    "steady_measurement_duration_s",
    "runtime_s",
]


# ---------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------

def normalize_text_column(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.replace("−", "-", regex=False)
        .str.replace("–", "-", regex=False)
        .str.replace("—", "-", regex=False)
        .str.strip()
    )


def to_numeric_column(series: pd.Series) -> pd.Series:
    cleaned = normalize_text_column(series).str.replace(",", ".", regex=False)
    return pd.to_numeric(cleaned, errors="coerce")


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.where(denominator != 0)


def column_or_zero(df: pd.DataFrame, column: str) -> pd.Series:
    if column in df.columns:
        return df[column].fillna(0.0)

    return pd.Series(0.0, index=df.index, dtype=float)


def require_columns(df: pd.DataFrame, columns: list[str], context: str) -> None:
    missing = [column for column in columns if column not in df.columns]

    if missing:
        raise RuntimeError(f"Missing required columns for {context}: {missing}\n Update the runner parser and refresh campaign_summary.csv.")


def format_number(value, digits: int = 4) -> str:
    if value is None or pd.isna(value):
        return "nan"

    value = float(value)

    if value == 0.0:
        return "0"

    if abs(value) < 1e-3 or abs(value) >= 1e4:
        return f"{value:.{digits}e}"

    return f"{value:.{digits}g}"

def error_statistic_suffix() -> str:
    return "sem" if USE_SEM_ERROR_BARS else "std"


def error_statistic_label() -> str:
    return "SEM" if USE_SEM_ERROR_BARS else "STD"


def error_column(metric: str) -> str:
    return f"{metric}_{error_statistic_suffix()}"


def gravity_tick_values(values) -> list[float]:
    """Return gravity ticks while retaining unlabeled values in the data."""
    return sorted(
        value
        for value in pd.Series(values).dropna().unique()
        if value not in UNLABELED_G_TICKS
    )

def detachment_radius_from_g(g_force):
    """
    Return the gravity-derived detachment radius in metres.

    R_det = [3 r_c sigma / (2 g Delta rho)]^(1/3), where g = G * 9.81.
    """
    rho_l = 983.19
    rho_g = 1.156
    surface_tension = 0.0662
    contact_radius = 100e-9

    delta_rho = rho_l - rho_g
    gravity_acceleration = 9.81 * np.asarray(g_force, dtype=float)

    detachment_radius = (
        3.0
        * contact_radius
        * surface_tension
        / (
            2.0
            * gravity_acceleration
            * delta_rho
        )
    ) ** (1.0 / 3.0)

    return detachment_radius


def detachment_radius_ratio_from_g(g_force):
    """Return the gravity-derived detachment radius / mean pore radius."""
    return detachment_radius_from_g(g_force) / MEAN_PORE_RADIUS_M

# ---------------------------------------------------------------------
# Campaign consistency checks
# ---------------------------------------------------------------------

def check_unique_simulations(df: pd.DataFrame) -> None:
    identity_columns = [
        "g_force",
        "max_dt",
        "mean_pore_radius",
        "std_pore_radius",
        "deletion_probability",
        "random_seed",
    ]

    require_columns(df, identity_columns, "simulation identity")

    duplicate_mask = df.duplicated(
        subset=identity_columns,
        keep=False,
    )

    if duplicate_mask.any():
        columns_to_print = [
            column
            for column in ["run_name", *identity_columns, "status"]
            if column in df.columns
        ]

        print("\nDuplicate simulation identities:")
        print(
            df.loc[duplicate_mask, columns_to_print]
            .sort_values(identity_columns)
            .to_string(index=False)
        )

        raise RuntimeError("Duplicate simulation identities were found.")

    if "run_name" in df.columns:
        duplicate_name_mask = df.duplicated(
            subset=["run_name"],
            keep=False,
        )

        if duplicate_name_mask.any():
            print("\nDuplicate run_name values:")
            print(
                df.loc[
                    duplicate_name_mask,
                    ["run_name", *identity_columns],
                ].to_string(index=False)
            )

            raise RuntimeError("Duplicate run_name values were found.")

    print("Duplicate check passed: every simulation is unique.")


def check_fixed_campaign_parameters(df: pd.DataFrame) -> None:
    fixed_columns = [
        "mean_pore_radius",
        "std_pore_radius",
        "deletion_probability",
    ]

    varying = {}

    for column in fixed_columns:
        if column not in df.columns:
            continue

        values = sorted(df[column].dropna().unique())

        if len(values) > 1:
            varying[column] = values

    if varying:
        details = "\n".join(
            f"  {column}: {values}"
            for column, values in varying.items()
        )

        raise RuntimeError(
            "The following campaign parameters vary:\n"
            f"{details}\n"
            "Separate these configurations before collapsing by gravity."
        )


# ---------------------------------------------------------------------
# Estimated maximum timestep filter
# ---------------------------------------------------------------------

def filter_by_estimated_max_dt(df: pd.DataFrame) -> pd.DataFrame:
    mu_l = 4.656e-4
    mu_g = 2.253e-5

    rho_l = 983.19
    rho_g = 1.156

    surface_tension = 0.0662
    contact_radius = 100e-9

    delta_rho = rho_l - rho_g

    require_columns(df, ["g_force", "max_dt", "random_seed"], "estimated maximum timestep calculation",)

    if df["random_seed"].isna().any():
        raise RuntimeError("One or more rows have no random seed. The seed-specific timestep limit cannot be calculated.")

    non_integer_seed = (df["random_seed"] != df["random_seed"].round())

    if non_integer_seed.any():
        print("\nRows with non-integer random seeds:")
        print(df.loc[non_integer_seed, ["run_name", "random_seed"]].to_string(index=False))
        raise RuntimeError("Random-seed values must be integers.")

    df = df.copy()
    df["random_seed_int"] = (df["random_seed"].round().astype(int))
    df["min_throat_length_m"] = (df["random_seed_int"].map(MIN_THROAT_LENGTH_BY_SEED_M))

    unknown_seed_mask = df["min_throat_length_m"].isna()

    if unknown_seed_mask.any():
        unknown_seeds = sorted(
            df.loc[
                unknown_seed_mask,
                "random_seed_int",
            ].unique()
        )

        raise RuntimeError(f"No minimum throat length is defined for seeds: {unknown_seeds}")

    gravity_acceleration = (9.81 * df["g_force"])

    # Detachment radius
    detachment_radius = (
        3.0
        * contact_radius
        * surface_tension
        / (
            2.0
            * gravity_acceleration
            * delta_rho
        )
    ) ** (1.0 / 3.0)

    # Reference velocity used for timestep estimate
    if USE_STOKES_VELOCITY_FOR_DT:
        # Stokes terminal velocity
        reference_velocity = (
            (2.0 / 9.0)
            * detachment_radius**2
            * gravity_acceleration
            * delta_rho
            / mu_l
        )

        velocity_model = "Stokes"

    else:
        # Hadamard-Rybczynski terminal velocity:
        viscosity_ratio = (
            (mu_l + mu_g)
            / (2.0 * mu_l + 3.0 * mu_g)
        )

        reference_velocity = (
            (2.0 / 3.0)
            * detachment_radius**2
            * gravity_acceleration
            * delta_rho
            / mu_l
            * viscosity_ratio
        )

        velocity_model = "Hadamard-Rybczynski"

    # Store these diagnostic quantities in the filtered CSV.
    df["estimated_detachment_radius_m"] = (detachment_radius)
    df["estimated_reference_velocity_m_s"] = (reference_velocity)

    # Maximum timestep
    df["estimated_max_dt"] = (df["min_throat_length_m"]/ (2.0 * reference_velocity))

    allowed_limit = (
        df["estimated_max_dt"]
        * (1.0 + DT_FILTER_RELATIVE_TOLERANCE)
    )

    # Ratio > 1 means the chosen timestep is larger than the
    # estimated maximum timestep.
    df["dt_to_estimated_limit_ratio"] = (
        df["max_dt"]
        / df["estimated_max_dt"]
    )

    # Determine which simulations violate the timestep criterion.
    too_large_mask = (
        df["max_dt"] > allowed_limit
    )

    excluded_df = (
        df.loc[
            too_large_mask,
            [
                "run_name",
                "g_force",
                "random_seed_int",
                "max_dt",
                "estimated_max_dt",
                "dt_to_estimated_limit_ratio",
                "min_throat_length_m",
                "estimated_reference_velocity_m_s",
            ],
        ]
        .sort_values(
            [
                "g_force",
                "random_seed_int",
                "max_dt",
            ]
        )
        .copy()
    )

    before = len(df)

    print(
        f"\nEstimated maximum timestep filter "
        f"({velocity_model} velocity):"
    )

    if not excluded_df.empty:
        print("\nExcluded simulations:")
        print(
            excluded_df.to_string(
                index=False,
                formatters={
                    "g_force":
                        lambda x: f"{x:g}",

                    "random_seed_int":
                        lambda x: f"{int(x)}",

                    "max_dt":
                        lambda x: f"{x:.6e}",

                    "estimated_max_dt":
                        lambda x: f"{x:.6e}",

                    "dt_to_estimated_limit_ratio":
                        lambda x: f"{x:.3f}",

                    "min_throat_length_m":
                        lambda x: f"{x:.6e}",

                    "estimated_reference_velocity_m_s":
                        lambda x: f"{x:.6e}",
                },
            )
        )
    else:
        print(
            "\nNo simulations were excluded "
            "by the timestep criterion."
        )

    # Only filter AFTER the excluded simulations have been recorded.
    df = df.loc[~too_large_mask].copy()

    print(f"\n  Retained: {len(df)} rows")
    print(f"  Dropped:  {before - len(df)} rows")

    if df.empty:
        raise RuntimeError(
            "No rows remain after applying the "
            "estimated maximum timestep filter."
        )

    return df

# ---------------------------------------------------------------------
# Load and process the campaign data
# ---------------------------------------------------------------------

def load_data() -> pd.DataFrame:
    if not SUMMARY_CSV.exists():
        raise FileNotFoundError(f"Could not find {SUMMARY_CSV.resolve()}")

    df = pd.read_csv(
        SUMMARY_CSV,
        dtype=str,
        na_values=["None", "nan", "NaN", ""],
        keep_default_na=True,
    )

    require_columns(
        df,
        ["status"],
        "status filtering",
    )

    for column in df.columns:
        df[column] = normalize_text_column(df[column])

    df = df.loc[df["status"].isin(VALID_STATUSES)].copy()

    if df.empty:
        raise RuntimeError("No rows have an accepted campaign status.")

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
            df[column] = to_numeric_column(df[column])

    if DETACHMENT_RADIUS_SELECTION == "gravity_derived":
        require_columns(
            df,
            ["detachment_radius"],
            "gravity-derived detachment-radius filtering",
        )
        before = len(df)
        df = df.loc[df["detachment_radius"].isna()].copy()
        print("\nDetachment-radius selection:")
        print("  Retained gravity-derived radii:", len(df))
        print("  Excluded fixed radii:", before - len(df))
    elif DETACHMENT_RADIUS_SELECTION != "all":
        raise RuntimeError(
            "DETACHMENT_RADIUS_SELECTION must be 'gravity_derived' or 'all'."
        )

    if df.empty:
        raise RuntimeError("No rows remain after detachment-radius filtering.")

    required_filter_columns = [
        "run_name",
        "g_force",
        "max_dt",
        "random_seed",
        "steady_state_reached",
        "steady_measurement_duration_s",
    ]

    require_columns(
        df,
        required_filter_columns,
        ["steady-state filtering",
        "invasion_state_changes"]
    )

    if REQUIRE_VALID_STEADY_MEASUREMENT:
        require_columns(
            df,
            ["steady_measurement_valid"],
            "steady-state measurement validation",
        )

    df = df.dropna(
        subset=[
            "g_force",
            "max_dt",
            "random_seed",
            "steady_state_reached",
            "steady_measurement_duration_s",
        ]
    ).copy()

    require_columns(df, ["mean_pore_radius"], "mean-pore-radius filtering")
    mean_radius_mask = np.isclose(
        df["mean_pore_radius"],
        MEAN_PORE_RADIUS_M,
        rtol=1e-12,
        atol=0.0,
    )
    df = df.loc[mean_radius_mask].copy()

    if df.empty:
        raise RuntimeError(
            "No rows remain after mean-pore-radius filtering for "
            f"MEAN_PORE_RADIUS_M = {MEAN_PORE_RADIUS_M:.6g}."
        )

    if PLOT_G_VALUES is not None:
        df = df.loc[
            df["g_force"].isin(PLOT_G_VALUES)
        ].copy()

    if df.empty:
        raise RuntimeError(
            "No rows remain after gravity filtering."
        )

    # -------------------------------------------------------------
    # Maximum timestep filtering
    # -------------------------------------------------------------

    if PLOT_MAX_DTS is not None:
        dt_mask = np.zeros(len(df), dtype=bool)

        for max_dt in PLOT_MAX_DTS:
            dt_mask |= np.isclose(
                df["max_dt"],
                max_dt,
                rtol=1e-12,
                atol=0.0,
            )

        df = df.loc[dt_mask].copy()

        if df.empty:
            raise RuntimeError(
                "No rows remain after maximum-timestep filtering "
                f"for PLOT_MAX_DTS = {PLOT_MAX_DTS}."
            )

    print("\nMaximum timestep selection:")
    print(
        "  Requested:",
        ", ".join(f"{dt:.4e}" for dt in PLOT_MAX_DTS)
    )
    print(
        "  Retained:",
        ", ".join(
            f"{dt:.4e}"
            for dt in sorted(df["max_dt"].unique())
        )
    )
    print(f"  Rows: {len(df)}")

    if PLOT_DELETION_PROBABILITY is not None:
        require_columns(df, ["deletion_probability"], "deletion-probability filtering")

        deletion_mask = np.isclose(
            df["deletion_probability"],
            PLOT_DELETION_PROBABILITY,
            rtol=0.0,
            atol=1e-12,
        )

        df = df.loc[deletion_mask].copy()

        if df.empty:
            raise RuntimeError(f"No rows remain after deletion-probability filtering for {PLOT_DELETION_PROBABILITY:g}.")

    check_unique_simulations(df)
    check_fixed_campaign_parameters(df)

    valid_steady_mask = (df["steady_state_reached"]== 1)

    if REQUIRE_VALID_STEADY_MEASUREMENT:
        valid_steady_mask &= (df["steady_measurement_valid"]== 1)

    valid_steady_mask &= (
        df["steady_measurement_duration_s"]
        .between(
            EXPECTED_STEADY_DURATION_S
            - STEADY_DURATION_TOLERANCE_S,
            EXPECTED_STEADY_DURATION_S
            + STEADY_DURATION_TOLERANCE_S,
        )
    )

    invalid_rows = df.loc[~valid_steady_mask]

    if not invalid_rows.empty:
        columns_to_print = [
            column
            for column in [
                "run_name",
                "steady_state_reached",
                "steady_measurement_valid",
                "steady_measurement_duration_s",
            ]
            if column in invalid_rows.columns
        ]

        print("\nRows rejected by steady-state validation:")
        print(invalid_rows[columns_to_print].to_string(index=False))

    before = len(df)
    df = df.loc[valid_steady_mask].copy()

    print("\nSteady-state validation:")
    print(f"  Retained: {len(df)}/{before} rows")

    if df.empty:
        raise RuntimeError("No valid steady-state measurements remain.")

    if FILTER_ESTIMATED_MAX_DT:
        df = filter_by_estimated_max_dt(df)
    else:
        print("\nEstimated maximum timestep filtering is disabled.")

    required_metric_columns = [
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
        "steady_state_time_s",
        "final_simulation_time_s",
    ]

    require_columns(
        df,
        required_metric_columns,
        "steady-state derived quantities",
    )

    if "steady_bubbles_dissolved_total" not in df.columns:
        require_columns(
            df,
            ["steady_bubbles_dissolved_invaded", "steady_bubbles_dissolved_too_big"],
            "steady dissolved bubble count",
        )

    df = df.loc[df["steady_measurement_duration_s"] > 0].copy()

    if df.empty:
        raise RuntimeError("No rows have a positive steady-state duration.")

    # Gas ratios
    df["bubble_exit_ratio"] = safe_divide(
        df["steady_bubble_gas_exited_top_kg"],
        df["steady_total_gas_exited_top_kg"],
    )

    df["bubble_production_ratio"] = safe_divide(
        df["steady_gas_produced_as_bubbles_kg"],
        df["steady_gas_produced_total_kg"],
    )

    # Coupling quantities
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

    df[
        "steady_coupling_timestep_reductions_rate"
    ] = safe_divide(
        column_or_zero(
            df,
            "steady_coupling_timestep_reductions",
        ),
        df["steady_measurement_duration_s"],
    )

    # Dissolved bubbles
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

    if "steady_bubbles_dissolved_total" in df.columns:
        df["steady_bubbles_dissolved_total_for_plot"] = (df["steady_bubbles_dissolved_total"].combine_first(dissolved_from_components))
    else:
        df["steady_bubbles_dissolved_total_for_plot"] = dissolved_from_components

    created = df["steady_bubbles_created"]

    df["bubble_exited_per_created"] = safe_divide(df["steady_bubbles_exited"], created)
    df["bubble_transferred_per_created"] = safe_divide(df["steady_bubbles_dissolved_total_for_plot"], created)
    df["bubble_merged_per_created"] = safe_divide(df["steady_bubbles_merged"], created)

    # Recalculate all bubble-event rates directly
    duration = df["steady_measurement_duration_s"]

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

    df["steady_bubbles_dissolved_rate_for_plot"] = safe_divide(df["steady_bubbles_dissolved_total_for_plot"],duration)

    df["steady_bubbles_active_for_plot"] = df["steady_bubbles_active_final"]

    return (
        df.sort_values(
            [
                "g_force",
                "random_seed",
                "max_dt",
            ]
        )
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------
# Average all acceptable timestep datapoints by gravity
# ---------------------------------------------------------------------

def aggregate_by_gravity(
    df: pd.DataFrame,
) -> pd.DataFrame:
    metric_columns = [
        column
        for column in METRIC_COLUMNS
        if column in df.columns
    ]

    if not metric_columns:
        raise RuntimeError("No metric columns are available.")

    if AGGREGATION_MODE == "all_points":
        analysis_df = df[["g_force", *metric_columns]].copy()
        observation_name = ("accepted simulation rows")

    elif AGGREGATION_MODE == "seed_balanced":
        analysis_df = (df.groupby(["g_force", "random_seed"],dropna=False)[metric_columns].mean().reset_index())
        observation_name = "per-seed means"

    else:
        raise ValueError(f"Unknown AGGREGATION_MODE: {AGGREGATION_MODE}")

    grouped = analysis_df.groupby("g_force", dropna=False)
    statistics = grouped[metric_columns].agg(["mean", "std","count"])

    statistics.columns = [f"{metric}_{statistic}" for metric, statistic in statistics.columns]
    statistics = (statistics.reset_index())

    for metric in metric_columns:
        statistics[
            f"{metric}_sem"
        ] = (
            statistics[
                f"{metric}_std"
            ]
            / statistics[
                f"{metric}_count"
            ].pow(0.5)
        )

    metadata = (
        df.groupby(
            "g_force",
            dropna=False,
        )
        .agg(
            raw_datapoint_count=(
                "run_name",
                "size",
            ),
            unique_seed_count=(
                "random_seed",
                "nunique",
            ),
            unique_max_dt_count=(
                "max_dt",
                "nunique",
            ),
            minimum_max_dt_used=(
                "max_dt",
                "min",
            ),
            maximum_max_dt_used=(
                "max_dt",
                "max",
            ),
        )
        .reset_index()
    )

    observation_count = (
        analysis_df.groupby(
            "g_force",
            dropna=False,
        )
        .size()
        .rename(
            "statistical_observation_count"
        )
        .reset_index()
    )

    result = (
        statistics
        .merge(
            observation_count,
            on="g_force",
            how="left",
        )
        .merge(
            metadata,
            on="g_force",
            how="left",
        )
        .sort_values("g_force")
        .reset_index(drop=True)
    )

    before = len(result)

    result = result.loc[
        result[
            "statistical_observation_count"
        ] >= MIN_OBSERVATIONS_PER_GRAVITY
    ].copy()

    print("\nGravity aggregation:")
    print(f"  Mode: {AGGREGATION_MODE}")
    print(f"  Observations: {observation_name}")
    print(f"  Retained gravity values: {len(result)}")
    print(f"  Dropped gravity values: {before - len(result)}")

    if result.empty:
        raise RuntimeError("No gravity values have enough observations.")

    return result


# ---------------------------------------------------------------------
# Printed summary
# ---------------------------------------------------------------------

def mean_error_text(
    row: pd.Series,
    metric: str,
) -> str:
    mean_value = row.get(f"{metric}_mean")
    uncertainty_value = row.get(error_column(metric))

    if pd.isna(mean_value):
        return ""

    if pd.isna(uncertainty_value):
        return format_number(mean_value)

    return (
        f"{format_number(mean_value)} ± "
        f"{format_number(uncertainty_value)}"
    )


def print_gravity_summary(
    df: pd.DataFrame,
) -> None:
    rows = []

    for _, row in df.iterrows():
        rows.append(
            {
                "G": format_number(
                    row["g_force"]
                ),
                "raw points": int(
                    row["raw_datapoint_count"]
                ),
                "observations": int(
                    row["statistical_observation_count"]
                ),
                "seeds": int(
                    row["unique_seed_count"]
                ),
                "dt values": int(
                    row["unique_max_dt_count"]
                ),
                "minimum dt": format_number(
                    row["minimum_max_dt_used"]
                ),
                "maximum dt": format_number(
                    row["maximum_max_dt_used"]
                ),
                "exit ratio": mean_error_text(
                    row,
                    "bubble_exit_ratio",
                ),
                "production ratio": mean_error_text(
                    row,
                    "bubble_production_ratio",
                ),
                "creation rate [1/s]": mean_error_text(
                    row,
                    "steady_bubbles_created_rate_for_plot",
                ),
                "exit rate [1/s]": mean_error_text(
                    row,
                    "steady_bubbles_exited_rate_for_plot",
                ),
                "dissolution rate [1/s]": mean_error_text(
                    row,
                    "steady_bubbles_dissolved_rate_for_plot",
                ),
            }
        )

    print(
        f"\nMean ± {error_statistic_label()} "
        "after acceptable-timestep filtering:"
    )
    print(pd.DataFrame(rows).to_string(index=False))


def add_image_overlay(
    ax,
    image_path: Path,
    caption: str | None = None,
    xy: tuple[float, float] = (0.22, 0.75),
    zoom: float = 0.22,
    crop: tuple[int, int, int, int] | None = None,
    border_width: float = 1.0,
    padding: float = 0.10,
    caption_fontsize: float = 11,
    caption_offset_y: float = 0.12,
    flatten_transparency: bool = True,
) -> None:
    """
    Add a framed image inset with an optional unframed caption above it.

    Parameters
    ----------
    xy
        Centre of the image box in axes coordinates.

    caption_offset_y
        Vertical distance between the centre of the image box and the
        caption, measured in axes coordinates.
    """
    image_path = Path(image_path)

    try:
        if not image_path.is_file():
            raise FileNotFoundError(
                f"Overlay image not found: {image_path}"
            )
    except OSError as error:
        raise RuntimeError(
            f"Could not access overlay image:\n{image_path}\n"
            f"Original error: {error}"
        ) from error

    with Image.open(image_path) as source_image:
        image = source_image.convert("RGBA")

        if crop is not None:
            image = image.crop(crop)

        if flatten_transparency:
            background = Image.new(
                "RGBA",
                image.size,
                (255, 255, 255, 255),
            )
            image = Image.alpha_composite(
                background,
                image,
            )

        image_array = np.asarray(image)

    # -------------------------------------------------------------
    # Framed image
    # -------------------------------------------------------------

    image_box = OffsetImage(
        image_array,
        zoom=zoom,
        interpolation="lanczos",
        resample=True,
    )

    image_annotation = AnnotationBbox(
        image_box,
        xy,
        xycoords="axes fraction",
        frameon=True,
        box_alignment=(0.5, 0.5),
        pad=padding,
        bboxprops={
            "boxstyle": "square,pad=0.0",
            "facecolor": "white",
            "edgecolor": "black",
            "linewidth": border_width,
        },
        zorder=20,
    )

    ax.add_artist(image_annotation)

    # -------------------------------------------------------------
    # Floating caption above the image
    # -------------------------------------------------------------

    if caption:
        caption_box = TextArea(
            caption,
            textprops={
                "fontsize": caption_fontsize,
                "horizontalalignment": "center",
                "verticalalignment": "bottom",
            },
        )

        caption_xy = (
            xy[0],
            xy[1] + caption_offset_y,
        )

        caption_annotation = AnnotationBbox(
            caption_box,
            caption_xy,
            xycoords="axes fraction",
            frameon=False,
            box_alignment=(0.5, 0.0),
            pad=0.0,
            zorder=21,
        )

        ax.add_artist(caption_annotation)

# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------

def style_axes(ax) -> None:
    # ax.spines["top"].set_visible(False)
    # ax.spines["right"].set_visible(False)

    ax.tick_params(
        top=False,
        right=False,
    )

    ax.grid(
        True,
        which="both",
        alpha=0.25,
    )


def soften_error_bars(errorbar) -> None:
    """Fade only the uncertainty artists, leaving mean markers opaque."""
    _, cap_lines, bar_collections = errorbar.lines

    for artist in (*cap_lines, *bar_collections):
        artist.set_alpha(ERROR_BAR_ALPHA)

def add_individual_seed_points(
    ax,
    raw_df: pd.DataFrame,
    y_column: str,
    color,
    marker: str = "o",
    alpha: float = 0.45,
    marker_size: float = 28,
    jitter: bool = True,
    jitter_seed: int = 12345,
    label: str | None = "Individual seeds",
) -> None:
    required = ["g_force", y_column]
    missing = [col for col in required if col not in raw_df.columns]

    if missing:
        print(
            f"Skipping raw seed points for {y_column}: "
            f"missing columns {missing}"
        )
        return

    points = raw_df.dropna(
        subset=["g_force", y_column]
    ).copy()

    if points.empty:
        return

    x = points["g_force"].to_numpy(dtype=float)

    if jitter:
        rng = np.random.default_rng(jitter_seed)

        jitter_scale = np.maximum(
            0.25,
            0.015 * x,
        )

        x = (
            x
            + rng.uniform(
                -1.0,
                1.0,
                size=len(x),
            )
            * jitter_scale
        )

        x = np.maximum(x, 0.05)

    ax.scatter(
        x,
        points[y_column].to_numpy(dtype=float),
        s=marker_size,
        marker=marker,
        facecolors="none",
        edgecolors=color,
        linewidths=1.0,
        alpha=alpha,
        zorder=1,
        label=label,
    )


def save_metric_vs_gravity(
    df: pd.DataFrame,
    raw_df: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    filename: str,
    ylim: tuple[float | None, float | None] | None = None,
    yscale: str = "linear",
) -> None:
    mean_column = f"{metric}_mean"
    error_column_name = error_column(metric)
    count_column = f"{metric}_count"

    required = [
        "g_force",
        mean_column,
        error_column_name,
        count_column,
    ]

    missing = [column for column in required if column not in df.columns]
    if missing:
        print(f"Skipping {filename}: missing columns {missing}")
        return

    plot_df = (
        df.loc[df[count_column] >= MIN_OBSERVATIONS_PER_GRAVITY]
        .dropna(subset=["g_force",mean_column,]).sort_values("g_force").copy()
    )

    if plot_df.empty:
        print(f"Skipping {filename}: no valid datapoints.")
        return

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)

    mean_plot = ax.errorbar(
        plot_df["g_force"],
        plot_df[mean_column],
        yerr=plot_df[error_column_name].fillna(0.0),
        linestyle="none",
        marker="o",
        markersize=7,
        linewidth=1.8,
        elinewidth=ERROR_BAR_LINEWIDTH,
        capsize=ERROR_BAR_CAPSIZE,
        capthick=ERROR_BAR_LINEWIDTH,
        label=f"Mean ± {error_statistic_label()}",
        zorder=3,
    )
    soften_error_bars(mean_plot)

    mean_color = mean_plot.lines[0].get_color()

    if PLOT_INDIVIDUAL_POINTS:
        add_individual_seed_points(
            ax=ax,
            raw_df=raw_df,
            y_column=metric,
            color=mean_color,
            marker="o",
            alpha=0.45,
            marker_size=28,
            jitter=False,
            label="Individual seeds",
        )

    ax.set_xlabel(r"Gravity multiplier $\mathrm{\Gamma}$ [-]")
    ax.set_ylabel(ylabel)
    #ax.set_title(title)
    ax.set_xticks(gravity_tick_values(plot_df["g_force"]))
    ax.set_yscale(yscale)

    # if X_LIM is not None:
    #     ax.set_xlim(*X_LIM)

    if ylim is not None:
        ax.set_ylim(*ylim)

    style_axes(ax)
    ax.legend(frameon=True, loc="upper left")

    apply_fixed_figure_layout(fig)

    output_path = (OUT_DIR / filename)

    fig.savefig(
        output_path,
        dpi=FIGURE_DPI,
    )

    plt.close(fig)
    print(f"Wrote {output_path}")

def save_runtime_vs_timestep(
    df: pd.DataFrame,
) -> None:

    require_columns(
        df,
        [
            "g_force",
            "max_dt",
            "runtime_s",
        ],
        "runtime versus timestep plot",
    )

    plot_df = (
        df.dropna(
            subset=[
                "g_force",
                "max_dt",
                "runtime_s",
            ]
        )
        .loc[
            lambda frame:
            (frame["max_dt"] > 0.0)
            & (frame["runtime_s"] > 0.0)
        ]
        .copy()
    )

    if plot_df.empty:
        print(
            "Skipping runtime-vs-timestep plot: "
            "no valid datapoints."
        )
        return

    # -------------------------------------------------------------
    # Aggregate runtime across available simulations at each
    # (G, max_dt).
    # -------------------------------------------------------------

    runtime_stats = (
        plot_df.groupby(
            [
                "g_force",
                "max_dt",
            ],
            dropna=False,
        )
        .agg(
            runtime_mean=(
                "runtime_s",
                "mean",
            ),
            runtime_std=(
                "runtime_s",
                "std",
            ),
            runtime_count=(
                "runtime_s",
                "count",
            ),
        )
        .reset_index()
        .sort_values(
            [
                "g_force",
                "max_dt",
            ]
        )
    )

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE
    )

    plotted = False

    for g_force, sub in runtime_stats.groupby(
        "g_force"
    ):
        sub = sub.sort_values(
            "max_dt"
        )

        if sub.empty:
            continue

        runtime_plot = ax.errorbar(
            sub["max_dt"],
            sub["runtime_mean"],
            yerr=sub["runtime_std"].fillna(0.0),
            marker="o",
            linestyle="-",
            markersize=5,
            linewidth=1.2,
            elinewidth=ERROR_BAR_LINEWIDTH,
            capsize=ERROR_BAR_CAPSIZE,
            capthick=ERROR_BAR_LINEWIDTH,
            label=rf"${g_force:g}\,\mathrm{{G}}$",
        )
        soften_error_bars(runtime_plot)

        plotted = True

    if not plotted:
        plt.close(fig)
        print(
            "Skipping runtime-vs-timestep plot: "
            "nothing could be plotted."
        )
        return

    # -------------------------------------------------------------
    # Axes
    # -------------------------------------------------------------

    ax.set_xscale("log")

    ax.set_xlabel(
        r"Maximum timestep $\Delta t_{\max}$ [s]"
    )

    ax.set_ylabel(
        "Runtime [s]"
    )

    ax.set_ylim(
        bottom=0.0
    )

    style_axes(ax)

    ax.legend(
        loc="best",
        ncol=2,
    )

    apply_fixed_figure_layout(fig)

    output_path = (
        OUT_DIR
        / "07b_runtime_vs_max_timestep.png"
    )

    fig.savefig(
        output_path,
        dpi=FIGURE_DPI,
    )

    plt.close(fig)

    print(f"Wrote {output_path}")

def save_combined_gas_rates_vs_detachment_ratio(
    df: pd.DataFrame,
    metrics: list[tuple[str, str]],
    ylabel: str,
    filename: str,
    raw_df: pd.DataFrame | None = None,
    overlay_path: Path | None = None,
    overlay_caption: str | None = None,
    overlay_xy: tuple[float, float] = (0.22, 0.75),
    overlay_zoom: float = 0.22,
    overlay_crop: tuple[int, int, int, int] | None = None,
    overlay_caption_offset_y: float = 0.12,
) -> None:

    styles = {
        "Bubble": {
            "marker": "o",
            "linestyle": "none",
        },
        "Continuum": {
            "marker": "s",
            "linestyle": "none",
        },
        "Total": {
            "marker": "^",
            "linestyle": "none",
        },
    }

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    plotted = False

    for metric, label in metrics:
        mean_column = f"{metric}_mean"
        error_column_name = error_column(metric)
        count_column = f"{metric}_count"

        required_columns = [
            "g_force",
            mean_column,
            error_column_name,
            count_column,
        ]

        if any(column not in df.columns for column in required_columns):
            print(
                f"Skipping {label}: "
                "missing aggregated columns."
            )
            continue

        plot_df = (df.loc[df[count_column] >= MIN_OBSERVATIONS_PER_GRAVITY].dropna(subset=["g_force",mean_column]).copy())

        if plot_df.empty:
            continue

        plot_df["detachment_radius_ratio"] = (detachment_radius_ratio_from_g(plot_df["g_force"]))

        # G increases as R_det / R_p decreases, so explicitly sort by the plotted x-coordinate.
        plot_df = plot_df.sort_values( "detachment_radius_ratio")

        mean_plot = ax.errorbar(
            plot_df["detachment_radius_ratio"],
            plot_df[mean_column],
            yerr=plot_df[error_column_name].fillna(0.0),
            label=label,
            linestyle=styles[label]["linestyle"],
            marker=styles[label]["marker"],
            markersize=6,
            linewidth=1.8,
            elinewidth=ERROR_BAR_LINEWIDTH,
            capsize=ERROR_BAR_CAPSIZE,
            capthick=ERROR_BAR_LINEWIDTH,
            markeredgewidth=1.5,
            zorder=3,
        )
        soften_error_bars(mean_plot)

        series_color = mean_plot.lines[0].get_color()

        if PLOT_INDIVIDUAL_POINTS and raw_df is not None:
            raw_points = (
                raw_df.dropna(
                    subset=[
                        "g_force",
                        metric,
                    ]
                )
                .copy()
            )

            if not raw_points.empty:
                raw_points["detachment_radius_ratio"] = (
                    detachment_radius_ratio_from_g(
                        raw_points["g_force"]
                    )
                )

                ax.scatter(
                    raw_points["detachment_radius_ratio"],
                    raw_points[metric],
                    s=24,
                    marker=styles[label]["marker"],
                    facecolors="none",
                    edgecolors=series_color,
                    linewidths=1.0,
                    alpha=0.35,
                    zorder=1,
                )

        plotted = True
        ax.set_xscale("log")
        ax.set_xlim(0.2, 1.8)

        ax.set_xticks([
            0.2,
            0.4,
            0.8,
            1.6,
        ])

        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1f}")) 
        ax.xaxis.set_minor_formatter(NullFormatter())       
        ax.set_yscale("linear")

    if not plotted:
        plt.close(fig)
        print(f"Skipping {filename}: no valid gas-rate data.")
        return

    ax.set_xlabel(r"Relative detachment radius $r_{d}/\overline{r}_{p}$ [-]")

    ax.set_ylabel(ylabel)
    ax.set_ylim(0.0, 5.5e-11)
    style_axes(ax)

    handles, labels = ax.get_legend_handles_labels()

    ax.legend(
        handles[::-1],
        labels[::-1],
        loc="lower right",
        bbox_to_anchor=(0.98, 0.05),
    )

    if overlay_path is not None:
        add_image_overlay(
            ax=ax,
            image_path=overlay_path,
            caption=overlay_caption,
            xy=overlay_xy,
            zoom=overlay_zoom,
            crop=overlay_crop,
            caption_offset_y=overlay_caption_offset_y,
        )

    apply_fixed_figure_layout(fig)

    output_path = OUT_DIR / filename

    fig.savefig(
        output_path,
        dpi=FIGURE_DPI,
    )

    plt.close(fig)

    print(f"Wrote {output_path}")

def save_combined_gas_rates(
    df: pd.DataFrame,
    metrics: list[tuple[str, str]],
    ylabel: str,
    filename: str,
    raw_df: pd.DataFrame | None = None,
    overlay_path: Path | None = None,
    overlay_caption: str | None = None,
    overlay_xy: tuple[float, float] = (0.22, 0.75),
    overlay_zoom: float = 0.22,
    overlay_crop: tuple[int, int, int, int] | None = None,
    overlay_caption_offset_y: float = 0.12,
    fixed_detachment_radius_m: float | None = None,
) -> None:

    styles = {
        "Bubble": {
            "marker": "o",
            "linestyle": "none",
        },
        "Continuum": {
            "marker": "s",
            "linestyle": "none",
        },
        "Total": {
            "marker": "^",
            "linestyle": "none",
        },
    }

    deviation_ax = None

    if fixed_detachment_radius_m is None:
        fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    else:
        fig, (ax, deviation_ax) = plt.subplots(2, 1, figsize=FIGURE_SIZE,
            sharex=True,
            gridspec_kw={"height_ratios": [3, 1.1], "hspace": 0.08},
        )

    plotted = False

    for metric, label in metrics:
        mean_column = f"{metric}_mean"
        error_column_name = error_column(metric)
        count_column = f"{metric}_count"

        required_columns = [
            mean_column,
            error_column_name,
            count_column,
        ]

        if any(column not in df.columns for column in required_columns):
            print(f"Skipping {label}: missing aggregated columns.")
            continue

        plot_df = (
            df.loc[
                df[count_column] >= MIN_OBSERVATIONS_PER_GRAVITY
            ]
            .dropna(
                subset=[
                    "g_force",
                    mean_column,
                ]
            )
            .sort_values("g_force")
            .copy()
        )

        if plot_df.empty:
            continue

        mean_plot = ax.errorbar(
            plot_df["g_force"],
            plot_df[mean_column],
            yerr=plot_df[error_column_name].fillna(0.0),
            label=label,
            linestyle=styles[label]["linestyle"],
            marker=styles[label]["marker"],
            markersize=6,
            linewidth=1.8,
            elinewidth=ERROR_BAR_LINEWIDTH,
            capsize=ERROR_BAR_CAPSIZE,
            capthick=ERROR_BAR_LINEWIDTH,
            markeredgewidth=1.5,
            zorder=3,
        )
        soften_error_bars(mean_plot)

        series_color = mean_plot.lines[0].get_color()

        if PLOT_INDIVIDUAL_POINTS and raw_df is not None:
            add_individual_seed_points(
                ax=ax,
                raw_df=raw_df,
                y_column=metric,
                color=series_color,
                marker=styles[label]["marker"],
                alpha=0.35,
                marker_size=24,
                jitter=False,
                label=None,
            )

        plotted = True

    if not plotted:
        plt.close(fig)
        print(f"Skipping {filename}: no valid gas-rate data.")
        return

    if deviation_ax is None:
        ax.set_xlabel(r"Gravity multiplier $\mathrm{\Gamma}$ [-]")
    else:
        gravity_values = np.sort(
            pd.to_numeric(
                df["g_force"],
                errors="coerce",
            )
            .dropna()
            .unique()
        )
        gravity_values = gravity_values[gravity_values > 0.0]
        actual_radius = detachment_radius_from_g(gravity_values)
        deviation_percent = (fixed_detachment_radius_m/actual_radius)

        deviation_ax.plot(
            gravity_values,
            deviation_percent,
            color="black",
            marker="o",
            markersize=4.5,
            linestyle="none",
            linewidth=1.3,
        )
        deviation_ax.axhline(
            0.0,
            color="0.6", linewidth=1.0,
            linestyle="-",
        )
        deviation_ax.set_xlabel(
            r"Gravity multiplier $\mathrm{\Gamma}$ [-]"
        )
        deviation_ax.set_ylabel(
            r"$r_d$ scaling [-]",
            fontsize=14,
        )
        deviation_ax.set_xticks(
            gravity_tick_values(df["g_force"])
        )
        deviation_ax.set_yticks([0.0, 1, 2, 3])
        deviation_ax.set_ylim(0,3.5)
        deviation_ax.tick_params(
            axis="y",
            labelsize=12,
        )
        style_axes(deviation_ax)
        ax.tick_params(
            axis="x",
            labelbottom=False,
        )

    ax.set_ylabel(ylabel)

    ax.set_xticks(gravity_tick_values(df["g_force"]))

    ax.set_ylim(0.0, 5.5e-11)
    style_axes(ax)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles[::-1],
        labels[::-1],
        loc=COMBINED_GAS_RATES_LEGEND_LOC,
    )

    if overlay_path is not None:
        add_image_overlay(
            ax=ax,
            image_path=overlay_path,
            caption=overlay_caption,
            xy=overlay_xy,
            zoom=overlay_zoom,
            crop=overlay_crop,
            caption_offset_y=overlay_caption_offset_y,
        )

    apply_fixed_figure_layout(fig)

    if deviation_ax is not None:
        fig.subplots_adjust(
            left=0.127,
            hspace=0.08,
        )

    output_path = (OUT_DIR / filename)

    fig.savefig(
        output_path,
        dpi=FIGURE_DPI,
    )

    plt.close(fig)
    print(f"Wrote {output_path}")

def save_bubble_fate_ratios_vs_detachment_ratio(df: pd.DataFrame,) -> None:
    metrics = [
        ("bubble_exited_per_created", "Exited"),
        ("bubble_transferred_per_created", "Transferred"),
        ("bubble_merged_per_created", "Merged"),
    ]

    styles = {
        "Exited": {"marker": "o"},
        "Transferred": {"marker": "s"},
        "Merged": {"marker": "^"},
    }

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    plotted = False

    for metric, label in metrics:
        mean_column = f"{metric}_mean"
        error_column_name = error_column(metric)
        count_column = f"{metric}_count"

        required = [
            "g_force",
            mean_column,
            error_column_name,
            count_column,
        ]

        if any(column not in df.columns for column in required):
            continue

        sub = (df.loc[df[count_column] >= MIN_OBSERVATIONS_PER_GRAVITY]
                .dropna(subset=["g_force",mean_column])
                .copy()
        )

        if sub.empty:
            continue

        sub["detachment_radius_ratio"] = (detachment_radius_ratio_from_g(sub["g_force"]))
        sub = sub.sort_values("detachment_radius_ratio")

        mean_plot = ax.errorbar(
            sub["detachment_radius_ratio"],
            sub[mean_column],
            yerr=sub[
                error_column_name
            ].fillna(0.0),
            linestyle="none",
            marker=styles[label]["marker"],
            markersize=6,
            linewidth=1.8,
            elinewidth=ERROR_BAR_LINEWIDTH,
            capsize=ERROR_BAR_CAPSIZE,
            capthick=ERROR_BAR_LINEWIDTH,
            markeredgewidth=1.5,
            label=label,
        )
        soften_error_bars(mean_plot)

        plotted = True

    if not plotted:
        plt.close(fig)
        print(
            "Skipping bubble fate ratio plot: "
            "no valid quantities."
        )
        return

    # -------------------------------------------------------------
    # X axis
    # -------------------------------------------------------------

    ax.set_xscale("log")
    ax.set_xlim(0.2, 1.8)

    ax.set_xticks([
        0.2,
        0.4,
        0.8,
        1.6,
    ])

    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1f}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Relative detachment radius $r_d/\overline{r}_p$ [-]")
    ax.set_ylabel("Bubble fate ratios [-]")
    ax.set_ylim(bottom=0.0)
    style_axes(ax)
    ax.legend(loc="lower right", bbox_to_anchor=(0.98, 0.05))

    apply_fixed_figure_layout(fig)
    output_path = (OUT_DIR / "03c_steady_bubble_fate_ratios_vs_detachment_radius_ratio.png")

    fig.savefig(
        output_path,
        dpi=FIGURE_DPI,
    )
    plt.close(fig)
    print(f"Wrote {output_path}")

def save_combined_bubble_rates(
    df: pd.DataFrame,
    raw_df: pd.DataFrame | None = None,
) -> None:
    metrics = [
        ("steady_bubbles_created_rate_for_plot", "Created"),
        ("steady_bubbles_merged_rate_for_plot", "Merged"),
        ("steady_bubbles_exited_rate_for_plot", "Exited"),
        ("steady_bubbles_dissolved_rate_for_plot", "Transferred"),
    ]

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    plotted = False

    for metric, label in metrics:
        mean_column = f"{metric}_mean"
        error_column_name = error_column(metric)
        count_column = f"{metric}_count"

        required = [
            mean_column,
            error_column_name,
            count_column,
        ]

        if any(column not in df.columns for column in required):
            continue

        sub = (df.loc[df[count_column] >= MIN_OBSERVATIONS_PER_GRAVITY]
                .dropna(subset=["g_force", mean_column])
                .sort_values("g_force")
                .copy()
        )

        if sub.empty:
            continue

        mean_plot = ax.errorbar(
            sub["g_force"],
            sub[mean_column],
            yerr=sub[error_column_name].fillna(0.0),
            linestyle="none",
            marker="o",
            linewidth=1.8,
            markersize=6,
            elinewidth=ERROR_BAR_LINEWIDTH,
            capsize=ERROR_BAR_CAPSIZE,
            capthick=ERROR_BAR_LINEWIDTH,
            label=label,
            zorder=3,
        )
        soften_error_bars(mean_plot)

        series_color = mean_plot.lines[0].get_color()

        if PLOT_INDIVIDUAL_POINTS and raw_df is not None:
            add_individual_seed_points(
                ax=ax,
                raw_df=raw_df,
                y_column=metric,
                color=series_color,
                marker="o",
                alpha=0.35,
                marker_size=24,
                jitter=False,
                label=None,
            )

        plotted = True

    if not plotted:
        plt.close(fig)
        print("Skipping combined bubble-rate plot: no valid quantities.")
        return

    ax.set_xlabel(r"Gravity multiplier $G$ [-]")
    ax.set_ylabel("Bubble event rate [1/s]")
    #ax.set_title("Steady-state bubble event rates")

    ax.set_xticks(gravity_tick_values(df["g_force"]))

    ax.set_ylim(bottom=0.0)
    style_axes(ax)
    ax.legend(loc="upper left")

    apply_fixed_figure_layout(fig)

    output_path = (OUT_DIR / "03_combined_steady_bubble_rates_vs_g.png")

    fig.savefig(
        output_path,
        dpi=FIGURE_DPI,
    )

    plt.close(fig)
    print(f"Wrote {output_path}")

def save_combined_bubble_rates_vs_detachment_ratio(
    df: pd.DataFrame,
    raw_df: pd.DataFrame | None = None,
) -> None:
    metrics = [
        ("steady_bubbles_created_rate_for_plot", "Created"),
        ("steady_bubbles_merged_rate_for_plot", "Merged"),
        ("steady_bubbles_exited_rate_for_plot", "Exited"),
        ("steady_bubbles_dissolved_rate_for_plot", "Transferred"),
    ]

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    plotted = False

    for metric, label in metrics:
        mean_column = f"{metric}_mean"
        error_column_name = error_column(metric)
        count_column = f"{metric}_count"

        required = ["g_force", mean_column, error_column_name, count_column]

        if any(column not in df.columns for column in required):
            continue

        sub = (df.loc[df[count_column] >= MIN_OBSERVATIONS_PER_GRAVITY]
                .dropna(subset=["g_force", mean_column])
                .copy()
        )

        if sub.empty:
            continue

        # Convert G to relative detachment radius.
        sub["detachment_radius_ratio"] = (
            detachment_radius_ratio_from_g(
                sub["g_force"]
            )
        )

        # Increasing x-coordinate from left to right.
        sub = sub.sort_values(
            "detachment_radius_ratio"
        )

        mean_plot = ax.errorbar(
            sub["detachment_radius_ratio"],
            sub[mean_column],
            yerr=sub[error_column_name].fillna(0.0),
            linestyle="none",
            marker="o",
            linewidth=1.8,
            markersize=6,
            elinewidth=ERROR_BAR_LINEWIDTH,
            capsize=ERROR_BAR_CAPSIZE,
            capthick=ERROR_BAR_LINEWIDTH,
            label=label,
            zorder=3,
        )
        soften_error_bars(mean_plot)

        series_color = mean_plot.lines[0].get_color()

        if PLOT_INDIVIDUAL_POINTS and raw_df is not None:
            raw_points = (
                raw_df.dropna(
                    subset=[
                        "g_force",
                        metric,
                    ]
                )
                .copy()
            )

            if not raw_points.empty:
                raw_points["detachment_radius_ratio"] = (
                    detachment_radius_ratio_from_g(
                        raw_points["g_force"]
                    )
                )

                ax.scatter(
                    raw_points["detachment_radius_ratio"],
                    raw_points[metric],
                    s=24,
                    marker="o",
                    facecolors="none",
                    edgecolors=series_color,
                    linewidths=1.0,
                    alpha=0.35,
                    zorder=1,
                )

        plotted = True

    if not plotted:
        plt.close(fig)
        print(
            "Skipping combined bubble-rate "
            "detachment-radius plot: "
            "no valid quantities."
        )
        return

    # -------------------------------------------------------------
    # X axis
    # -------------------------------------------------------------

    ax.set_xscale("log")
    ax.set_xlim(0.2, 1.8)

    ax.set_xticks([
        0.2,
        0.4,
        0.8,
        1.6,
    ])

    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.1f}"))
    ax.xaxis.set_minor_formatter(NullFormatter())

    ax.set_xlabel(r"Relative detachment radius $r_d/\overline{r}_p$ [-]")
    ax.set_ylabel("Bubble event rate [1/s]")
    ax.set_ylim(bottom=0.0)
    style_axes(ax)
    ax.legend(loc="upper right")

    apply_fixed_figure_layout(fig)

    output_path = (OUT_DIR/ "03b_combined_steady_bubble_rates_vs_detachment_radius_ratio.png")

    fig.savefig(
        output_path,
        dpi=FIGURE_DPI,
    )

    plt.close(fig)
    print(f"Wrote {output_path}")

# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"Plot error bars: {error_statistic_label()}"
    )
    print(f"Plot individual points: {PLOT_INDIVIDUAL_POINTS}")

    filtered_df = load_data()

    filtered_path = (OUT_DIR / "acceptable_timestep_datapoints.csv")

    filtered_df.to_csv(
        filtered_path,
        index=False,
    )

    print(f"\nWrote {filtered_path}")

    # Runtime dependence on timestep size
    save_runtime_vs_timestep(filtered_df)

    summary_path = (OUT_DIR / "steady_statistics_by_gravity.csv")
    gravity_df = aggregate_by_gravity(filtered_df)
    gravity_df.to_csv(summary_path, index=False,)
    print(f"Wrote {summary_path}")
    print_gravity_summary(gravity_df)

    save_metric_vs_gravity(
        df=gravity_df,
        raw_df=filtered_df,
        metric="bubble_exit_ratio",
        ylabel=("Bubble gas exit ratio [-]"),
        title=("Bubble gas exit fraction"),
        filename=("01a_steady_bubble_exit_ratio_vs_g.png"),
        ylim=(0.0, 1.0),
    )

    save_metric_vs_gravity(
        df=gravity_df,
        raw_df=filtered_df,
        metric="bubble_production_ratio",
        ylabel=("Bubble gas production ratio [-]"),
        title=("Bubble gas production fraction"),
        filename=("02a_steady_bubble_production_ratio_vs_g.png"),
        ylim=(0.0, 1.0),
    )

    save_combined_gas_rates(
        df=gravity_df,
        raw_df=filtered_df,
        metrics=[
            ("bubble_gas_exit_rate", "Bubble"),
            ("continuum_gas_exit_rate", "Continuum"),
            ("total_gas_exit_rate", "Total"),
        ],
        ylabel=r"Gas exit rate [$\mathrm{kg/s}$]",
        filename="01b_steady_gas_exit_rates_vs_g.png",
        overlay_path=PNM_OUTLET_IMAGE,
        overlay_caption="Outlet pores",
        overlay_xy=(0.21, 0.50),
        overlay_zoom=0.14,
        overlay_caption_offset_y=0.12,
    )

    if DETACHMENT_DEVIATION_REFERENCE_RADIUS_M is not None:
        save_combined_gas_rates(
            df=gravity_df,
            raw_df=filtered_df,
            metrics=[
                ("bubble_gas_exit_rate", "Bubble"),
                ("continuum_gas_exit_rate", "Continuum"),
                ("total_gas_exit_rate", "Total"),
            ],
            ylabel=r"Gas exit rate [$\mathrm{kg/s}$]",
            filename=(
                "01d_steady_gas_exit_rates_with_"
                "detachment_radius_deviation_vs_g.png"
            ),
            overlay_path=PNM_OUTLET_IMAGE,
            overlay_caption="Outlet pores",
            overlay_xy=(0.21, 0.46),
            overlay_zoom=0.14,
            overlay_caption_offset_y=0.17,
            fixed_detachment_radius_m=(
                DETACHMENT_DEVIATION_REFERENCE_RADIUS_M
            ),
        )

    save_combined_gas_rates_vs_detachment_ratio(
        df=gravity_df,
        raw_df=filtered_df,
        metrics=[
            ("bubble_gas_exit_rate", "Bubble"),
            ("continuum_gas_exit_rate", "Continuum"),
            ("total_gas_exit_rate", "Total"),
        ],
        ylabel=r"Gas exit rate [$\mathrm{kg/s}$]",
        filename=(
            "01c_steady_gas_exit_rates"
            "_vs_detachment_radius_ratio.png"
        ),
        overlay_path=PNM_OUTLET_IMAGE,
        overlay_caption="Outlet pores",
        overlay_xy=(0.79, 0.50),
        overlay_zoom=0.14,
        overlay_caption_offset_y=0.12,
    )

    save_combined_gas_rates(
        df=gravity_df,
        raw_df=filtered_df,
        metrics=[
            ("bubble_gas_production_rate", "Bubble"),
            ("continuum_gas_production_rate", "Continuum"),
            ("total_gas_production_rate", "Total"),
        ],
        ylabel=r"Gas production rate [$\mathrm{kg/s}$]",
        filename="02b_steady_gas_production_rates_vs_g.png",
        overlay_path=PNM_INLET_IMAGE,
        overlay_caption="Source pores",
        overlay_xy=(0.21, 0.50),
        overlay_zoom=0.14,
        overlay_caption_offset_y=0.12,
    )

    if DETACHMENT_DEVIATION_REFERENCE_RADIUS_M is not None:
        save_combined_gas_rates(
            df=gravity_df,
            raw_df=filtered_df,
            metrics=[
                ("bubble_gas_production_rate", "Bubble"),
                ("continuum_gas_production_rate", "Continuum"),
                ("total_gas_production_rate", "Total"),
            ],
            ylabel=r"Gas production rate [$\mathrm{kg/s}$]",
            filename=(
                "02d_steady_gas_production_rates_with_"
                "detachment_radius_deviation_vs_g.png"
            ),
            overlay_path=PNM_INLET_IMAGE,
            overlay_caption="Source pores",
            overlay_xy=(0.21, 0.46),
            overlay_zoom=0.14,
            overlay_caption_offset_y=0.17,
            fixed_detachment_radius_m=(
                DETACHMENT_DEVIATION_REFERENCE_RADIUS_M
            ),
        )

    save_combined_gas_rates_vs_detachment_ratio(
        df=gravity_df,
        raw_df=filtered_df,
        metrics=[
            ("bubble_gas_production_rate", "Bubble"),
            ("continuum_gas_production_rate", "Continuum"),
            ("total_gas_production_rate", "Total"),
        ],
        ylabel=r"Gas production rate [$\mathrm{kg/s}$]",
        filename=(
            "02c_steady_gas_production_rates"
            "_vs_detachment_radius_ratio.png"
        ),
        overlay_path=PNM_INLET_IMAGE,
        overlay_caption="Source pores",
        overlay_xy=(0.79, 0.50),
        overlay_zoom=0.14,
        overlay_caption_offset_y=0.12,
    )

    save_combined_bubble_rates(
        df=gravity_df,
        raw_df=filtered_df,
    )
    save_combined_bubble_rates_vs_detachment_ratio(
        df=gravity_df,
        raw_df=filtered_df,
    )
    save_bubble_fate_ratios_vs_detachment_ratio(gravity_df)

    save_metric_vs_gravity(
        df=gravity_df,
        raw_df=filtered_df,
        metric=("steady_bubbles_active_for_plot"),
        ylabel=("Active bubbles [-]"),
        title=("Mean active bubble count at end of steady-state measurement"),
        filename=("04_steady_active_bubbles_vs_g.png"),
        ylim=(0.0, None),
    )

    save_metric_vs_gravity(
        df=gravity_df,
        raw_df=filtered_df,
        metric=("two_back_acceptance_ratio"),
        ylabel=("Two-cycle acceptance ratio [-]"),
        title=("Mean steady-state two-cycle acceptance fraction"),
        filename=("05a_steady_two_cycle_fraction_vs_g.png"),
        ylim=(0.0, 1.0),
    )

    save_metric_vs_gravity(
        df=gravity_df,
        raw_df=filtered_df,
        metric=("steady_coupling_timestep_reductions_rate"),
        ylabel=("Timestep reduction rate [1/s]"),
        title=("Mean steady-state coupling timestep reduction rate"),
        filename=("05b_steady_coupling_dt_reduction_rate_vs_g.png"),
        ylim=(0.0, None),
    )

    save_metric_vs_gravity(
        df=gravity_df,
        raw_df=filtered_df,
        metric="steady_state_time_s",
        ylabel=("Steady-state detection time [s]"),
        title=("Mean steady-state detection time"),
        filename=("06_steady_state_detection_time_vs_g.png"),
        ylim=(0.0, 10.0),
    )

    save_metric_vs_gravity(
        df=gravity_df,
        raw_df=filtered_df,
        metric="final_simulation_time_s",
        ylabel="Final simulated time [s]",
        title="Mean final simulation time",
        filename="06b_final_simulation_time_vs_g.png",
        ylim=(0.0, None),
    )

    save_metric_vs_gravity(
        df=gravity_df,
        raw_df=filtered_df,
        metric="runtime_s",
        ylabel="Runtime [s]",
        title=("Mean runtime across accepted timestep cases"),
        filename=("07_runtime_vs_g.png"),
        ylim=(0.0, None),
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
