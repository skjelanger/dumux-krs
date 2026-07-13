#!/usr/bin/env python3

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


SUMMARY_CSV = Path("campaign_steady_runs/campaign_summary.csv")
OUT_DIR = Path("campaign_steady_runs/plots_steady_by_g")

X_LIM = (0.5e-5, 1e-3)
VALID_STATUSES = {"ok", "existing_parsed"}
PLOT_G_VALUES = [1, 20, 40, 60, 80, 100, 200, 300]

AVERAGE_RANDOM_SEEDS = True
MIN_SEEDS_PER_POINT = 2

# "std" shows seed-to-seed variability.
# "sem" shows uncertainty in the estimated mean.
ERROR_BAR_MODE = "sem"  # "std" or "sem"

# Require the currently valid steady measurement window.
# This should be true for the steady-state plots.
REQUIRE_VALID_STEADY_MEASUREMENT = True
EPS = 1e-3

FILTER_ESTIMATED_MAX_DT = True

MIN_THROAT_LENGTH_BY_SEED_M = {
    30: 8.41567e-05,
    31: 6.41290e-05,
    32: 8.11061e-05,
    33: 1.09624e-04,
    34: 7.55666e-05,
    35: 8.43252e-05,
    36: 8.05802e-05,
    37: 6.05475e-05,
    38: 1.14482e-04,
    39: 9.05467e-05,
    40: 9.05903e-05,
}

# ---------------------------------------------------------------------
# Data loading / cleanup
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
    denominator = denominator.where(denominator != 0)
    return numerator / denominator


def column_or_zero(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return df[col].fillna(0)
    return pd.Series(0.0, index=df.index)


def require_columns(df: pd.DataFrame, columns: list[str], context: str) -> None:
    missing = [col for col in columns if col not in df.columns]

    if missing:
        raise RuntimeError(
            f"Missing required columns for {context}: {missing}\n"
            "Update the runner STAT_PATTERNS and rerun/refresh the campaign summary."
        )

def filter_by_estimated_max_dt(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Remove rows whose configured max_dt exceeds the estimated
    seed- and gravity-dependent allowable timestep.
    """

    muL = 4.656e-4       # Liquid dynamic viscosity [Pa s]
    muG = 2.253e-5       # Gas dynamic viscosity [Pa s]
    rhoL = 983.19        # Liquid density [kg/m^3]
    rhoG = 1.156         # Gas density [kg/m^3]
    sigma = 0.0662       # Surface tension [N/m]

    contact_radius = 100e-9  # [m]

    delta_rho = rhoL - rhoG

    # --------------------------------------------------------------
    # Assign each row its seed-specific minimum throat length
    # --------------------------------------------------------------

    require_columns(
        df,
        ["random_seed"],
        "seed-specific maximum timestep calculation",
    )

    if df["random_seed"].isna().any():
        bad_rows = df.loc[
            df["random_seed"].isna(),
            [
                "run_name",
                "g_force",
                "max_dt",
                "random_seed",
            ],
        ]

        print("\nRows with missing random seeds:")

        print(bad_rows.to_string(index=False))

        raise RuntimeError("Cannot calculate a seed-specific maximum timestep because one or more rows have no random seed.")

    # Random seeds must be whole numbers.
    non_integer_seed = (df["random_seed"] != df["random_seed"].round())

    if non_integer_seed.any():
        bad_rows = df.loc[
            non_integer_seed,
            [
                "run_name",
                "random_seed",
            ],
        ]

        print("\nRows with non-integer random seeds:")
        print(bad_rows.to_string(index=False))
        raise RuntimeError("Random-seed values must be integers.")

    df = df.copy()

    df["random_seed_int"] = (df["random_seed"].round().astype(int))
    df["min_throat_length_m"] = (df["random_seed_int"].map(MIN_THROAT_LENGTH_BY_SEED_M))
    unknown_seed_mask = (df["min_throat_length_m"].isna())

    if unknown_seed_mask.any():
        unknown_seeds = sorted(
            df.loc[
                unknown_seed_mask,
                "random_seed_int",
            ]
            .unique()
            .tolist()
        )

        raise RuntimeError(f"No minimum throat length is defined for random seeds: {unknown_seeds}")

    # --------------------------------------------------------------
    # Calculate bubble-rise velocity
    # --------------------------------------------------------------

    gravity_acceleration = (9.81 * df["g_force"])
    detachment_radius = (3.0 * contact_radius * sigma / (2.0 * gravity_acceleration * delta_rho)) ** (1.0 / 3.0)
    viscosity_ratio = ((muL + muG) / (2.0 * muL + 3.0 * muG))
    uHR = ((2.0 / 3.0) * (detachment_radius**2 * gravity_acceleration * delta_rho / muL) * viscosity_ratio)

    # --------------------------------------------------------------
    # Calculate and apply the allowable timestep
    # --------------------------------------------------------------

    df["estimated_max_dt"] = (df["min_throat_length_m"] / (2*uHR))

    too_large = (df["max_dt"] > df["estimated_max_dt"])

    if too_large.any():
        print(
            "\nDropping rows whose max_dt exceeds the seed- and "
            "gravity-dependent estimated allowable max_dt:"
        )

        print(
            df.loc[
                too_large,
                [
                    "run_name",
                    "g_force",
                    "random_seed_int",
                    "min_throat_length_m",
                    "max_dt",
                    "estimated_max_dt",
                ],
            ]
            .sort_values(
                [
                    "g_force",
                    "random_seed_int",
                    "max_dt",
                ]
            )
            .to_string(
                index=False
            )
        )

    before_dt_filter = len(df)
    df = df.loc[~too_large].copy()

    print(f"Dropped {before_dt_filter - len(df)} rows because max_dt exceeded the seed- and gravity-dependent estimated maximum timestep.")

    if df.empty:
        raise RuntimeError("No rows remain after applying the estimated maximum timestep filter." )

    return df


def load_data() -> pd.DataFrame:
    if not SUMMARY_CSV.exists():
        raise FileNotFoundError(f"Could not find {SUMMARY_CSV}")

    df = pd.read_csv(
        SUMMARY_CSV,
        dtype=str,
        na_values=["None", "nan", "NaN", ""],
        keep_default_na=True,
    )

    for col in df.columns:
        df[col] = normalize_text_column(df[col])

    df = df[df["status"].isin(VALID_STATUSES)].copy()

    text_cols = {
        "status",
        "run_dir",
        "run_name",
        "stderr_log",
        "stdout_log",
        "error_tail",
    }

    for col in df.columns:
        if col not in text_cols:
            df[col] = to_numeric_column(df[col])

    require_columns(
        df,
        [
            "g_force",
            "max_dt",
            "steady_state_reached",
        ],
        "steady-state filtering",
    )

    if REQUIRE_VALID_STEADY_MEASUREMENT:
        require_columns(
            df,
            ["steady_measurement_valid"],
            "valid steady-state measurement filtering",
        )

    df = df.dropna(subset=["g_force", "max_dt", "steady_state_reached"])

    if PLOT_G_VALUES is not None:
        df = df[df["g_force"].isin(PLOT_G_VALUES)].copy()

        if df.empty:
            raise RuntimeError(f"No rows found for PLOT_G_VALUES = {PLOT_G_VALUES}")

    dedup_cols = [
        "g_force",
        "max_dt",
        "mean_pore_radius",
        "std_pore_radius",
        "deletion_probability",
        "random_seed",
    ]
    dedup_cols = [col for col in dedup_cols if col in df.columns]

    before = len(df)
    case_key_cols = [
        "g_force",
        "max_dt",
        "mean_pore_radius",
        "std_pore_radius",
        "deletion_probability",
        "random_seed",
    ]

    require_columns(
        df,
        case_key_cols,
        "unique simulation identity",
    )

    duplicate_mask = df.duplicated(
        subset=case_key_cols,
        keep=False,
    )

    if duplicate_mask.any():
        duplicate_rows = (
            df.loc[
                duplicate_mask,
                [
                    "run_name",
                    *case_key_cols,
                    "status",
                ],
            ]
            .sort_values(case_key_cols)
        )

        print("\nDuplicate simulation identities found:")

        print(duplicate_rows.to_string(index=False))

        raise RuntimeError(f"Found {duplicate_mask.sum()} rows belonging to duplicated simulation identities.")

    print("Duplicate check passed - every simulation identity is unique.")

    duplicate_run_name_mask = df.duplicated(
        subset=["run_name"],
        keep=False,
    )

    if duplicate_run_name_mask.any():
        print(
            df.loc[
                duplicate_run_name_mask,
                [
                    "run_name",
                    *case_key_cols,
                ],
            ].to_string(index=False)
        )

        raise RuntimeError("Duplicate run_name values found.")

    # ------------------------------------------------------------------
    # Keep only successful steady-state measurements
    # ------------------------------------------------------------------

    before_steady_filter = len(df)
    print("Maximum 'steady_measurement_duration_s': ", df['steady_measurement_duration_s'].max())

    valid_steady_mask = df["steady_state_reached"] == 1

    if REQUIRE_VALID_STEADY_MEASUREMENT:
        valid_steady_mask &= df["steady_measurement_valid"] == 1

        valid_steady_mask &= (
            df["steady_measurement_duration_s"]
            .between(1.0 - EPS, 1.0 + EPS)
        )

    invalid_steady_rows = df.loc[
        ~valid_steady_mask,
        [
            "run_name",
            "steady_state_reached",
            "steady_measurement_valid",
            "steady_measurement_duration_s",
        ],
    ]

    if not invalid_steady_rows.empty:
        print("\nRows rejected by steady-state validation:")
        print(invalid_steady_rows.to_string(index=False))

    df = df.loc[valid_steady_mask].copy()

    if df.empty:
        raise RuntimeError("No rows have a valid steady-state measurement. Check steady_state_reached and steady_measurement_valid in campaign_summary.csv.")

    print(f"Kept {len(df)}/{before_steady_filter} rows with valid steady-state measurement time.")

    # ------------------------------------------------------------------
    # Optional seed- and gravity-dependent max_dt filtering
    # ------------------------------------------------------------------

    if FILTER_ESTIMATED_MAX_DT:
        print("\nEstimated maximum timestep filtering is ENABLED.")
        df = filter_by_estimated_max_dt(df)

    else:
        print("\nEstimated maximum timestep filtering is DISABLED. All valid steady-state rows are retained.")

    # ------------------------------------------------------------------
    # Required steady-state columns
    # ------------------------------------------------------------------

    require_columns(
        df,
        [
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
        ],
        "steady-state derived quantities",
    )

    if "steady_bubbles_dissolved_total" not in df.columns:
        require_columns(
            df,
            [
                "steady_bubbles_dissolved_invaded",
                "steady_bubbles_dissolved_too_big",
            ],
            "steady-state dissolved bubble count",
        )

    df = df.dropna(subset=["steady_measurement_duration_s"])
    df = df[df["steady_measurement_duration_s"] > 0].copy()

    if df.empty:
        raise RuntimeError("No steady-state rows have positive measurement duration.")

    df = df.sort_values(["g_force", "max_dt"])

    # ------------------------------------------------------------------
    # Steady-state gas ratios
    # ------------------------------------------------------------------

    df["bubble_exit_ratio"] = safe_divide(
        df["steady_bubble_gas_exited_top_kg"],
        df["steady_total_gas_exited_top_kg"],
    )

    df["bubble_production_ratio"] = safe_divide(
        df["steady_gas_produced_as_bubbles_kg"],
        df["steady_gas_produced_total_kg"],
    )

    # ------------------------------------------------------------------
    # Steady-state coupling diagnostics
    # ------------------------------------------------------------------

    df["coupling_acceptances_total"] = (
        column_or_zero(df, "steady_exact_fixed_point_acceptances")
        + column_or_zero(df, "steady_two_back_acceptances")
    )

    df["two_back_acceptance_ratio"] = safe_divide(
        column_or_zero(df, "steady_two_back_acceptances"),
        df["coupling_acceptances_total"],
    )

    df["steady_coupling_timestep_reductions_rate"] = safe_divide(
        column_or_zero(df, "steady_coupling_timestep_reductions"),
        df["steady_measurement_duration_s"],
    )

    # ------------------------------------------------------------------
    # Steady-state bubble fate quantities
    # ------------------------------------------------------------------
    
    df["steady_bubbles_merged_rate_for_plot"] = safe_divide(
        df["steady_bubbles_merged"],
        df["steady_measurement_duration_s"],
    )

    if "steady_bubbles_dissolved_total" in df.columns:
        df["steady_bubbles_dissolved_total_for_plot"] = df[
            "steady_bubbles_dissolved_total"
        ]
    else:
        df["steady_bubbles_dissolved_total_for_plot"] = (
            column_or_zero(df, "steady_bubbles_dissolved_invaded")
            + column_or_zero(df, "steady_bubbles_dissolved_too_big")
        )

    if "steady_bubbles_created_rate" in df.columns:
        df["steady_bubbles_created_rate_for_plot"] = df["steady_bubbles_created_rate"]
    else:
        df["steady_bubbles_created_rate_for_plot"] = safe_divide(
            column_or_zero(df, "steady_bubbles_created"),
            df["steady_measurement_duration_s"],
        )

    if "steady_bubbles_exited_rate" in df.columns:
        df["steady_bubbles_exited_rate_for_plot"] = df["steady_bubbles_exited_rate"]
    else:
        df["steady_bubbles_exited_rate_for_plot"] = safe_divide(
            column_or_zero(df, "steady_bubbles_exited"),
            df["steady_measurement_duration_s"],
        )

    if "steady_bubbles_dissolved_rate" in df.columns:
        df["steady_bubbles_dissolved_rate_for_plot"] = df[
            "steady_bubbles_dissolved_rate"
        ]
    else:
        df["steady_bubbles_dissolved_rate_for_plot"] = safe_divide(
            df["steady_bubbles_dissolved_total_for_plot"],
            df["steady_measurement_duration_s"],
        )

    df["steady_bubbles_active_for_plot"] = df["steady_bubbles_active_final"]

    return df


# ---------------------------------------------------------------------
# Averaging / formatting helpers
# ---------------------------------------------------------------------

def mean_col(col: str) -> str:
    if AVERAGE_RANDOM_SEEDS:
        return f"{col}_mean"
    return col


def err_col(col: str) -> str | None:
    if not AVERAGE_RANDOM_SEEDS:
        return None

    if ERROR_BAR_MODE == "std":
        return f"{col}_std"

    if ERROR_BAR_MODE == "sem":
        return f"{col}_sem"

    raise ValueError(f"Unknown ERROR_BAR_MODE: {ERROR_BAR_MODE}")


def count_col(col: str) -> str:
    if AVERAGE_RANDOM_SEEDS:
        return f"{col}_count"
    return ""


def format_seed_list(values: pd.Series) -> str:
    seeds = sorted(pd.to_numeric(values, errors="coerce").dropna().unique())

    formatted = []
    for seed in seeds:
        if float(seed).is_integer():
            formatted.append(str(int(seed)))
        else:
            formatted.append(f"{seed:g}")

    return ", ".join(formatted)


def format_number(value, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "nan"

    value = float(value)

    if value == 0.0:
        return "0"

    abs_value = abs(value)

    if abs_value < 1e-3 or abs_value >= 1e4:
        return f"{value:.{digits}e}"

    return f"{value:.{digits}g}"


def format_dt(value) -> str:
    if value is None or pd.isna(value):
        return "nan"

    return f"{float(value):.0e}"


def format_mean_error(row: pd.Series, col: str, digits: int = 3) -> str:
    mean_name = mean_col(col)
    err_name = err_col(col)

    if mean_name not in row.index or pd.isna(row[mean_name]):
        return ""

    mean = row[mean_name]

    if (
        not AVERAGE_RANDOM_SEEDS
        or err_name is None
        or err_name not in row.index
        or pd.isna(row[err_name])
    ):
        return format_number(mean, digits)

    return f"{format_number(mean, digits)} ± {format_number(row[err_name], digits)}"


def average_over_random_seeds(df: pd.DataFrame) -> pd.DataFrame:
    if not AVERAGE_RANDOM_SEEDS:
        return df

    if "random_seed" not in df.columns:
        print("No random_seed column found; plotting individual rows.")
        return df

    group_cols = [
        "g_force",
        "max_dt",
        "mean_pore_radius",
        "std_pore_radius",
        "deletion_probability",
    ]
    group_cols = [col for col in group_cols if col in df.columns]

    metric_cols = [
        "bubble_exit_ratio",
        "bubble_production_ratio",

        "steady_bubbles_created_rate_for_plot",
        "steady_bubbles_merged_rate_for_plot",
        "steady_bubbles_exited_rate_for_plot",
        "steady_bubbles_dissolved_rate_for_plot",

        "steady_bubbles_active_for_plot",

        "steady_bubbles_created",
        "steady_bubbles_merged",
        "steady_bubbles_exited",
        "steady_bubbles_dissolved_total_for_plot",

        "coupling_acceptances_total",
        "two_back_acceptance_ratio",
        "steady_coupling_timestep_reductions",
        "steady_coupling_timestep_reductions_rate",

        "steady_measurement_duration_s",
        "steady_state_time_s",
        "runtime_s",
    ]
    metric_cols = [col for col in metric_cols if col in df.columns]

    grouped = df.groupby(group_cols, dropna=False)

    mean_df = grouped[metric_cols].mean().reset_index()
    std_df = grouped[metric_cols].std(ddof=1).reset_index()
    count_df = grouped[metric_cols].count().reset_index()

    seed_info = grouped["random_seed"].agg(
        [
            (
                "seed_count",
                lambda values: int(
                    pd.to_numeric(values, errors="coerce").dropna().nunique()
                ),
            ),
            ("seeds_used", format_seed_list),
        ]
    ).reset_index()

    mean_df = mean_df.merge(seed_info, on=group_cols, how="left")

    for col in metric_cols:
        mean_df[f"{col}_mean"] = mean_df[col]
        mean_df[f"{col}_std"] = std_df[col]
        mean_df[f"{col}_count"] = count_df[col]
        mean_df[f"{col}_sem"] = (
            mean_df[f"{col}_std"] / mean_df[f"{col}_count"].pow(0.5)
        )

    before = len(mean_df)
    mean_df = mean_df[mean_df["seed_count"] >= MIN_SEEDS_PER_POINT].copy()
    dropped = before - len(mean_df)

    print(
        f"\nAveraging over random seeds using mean ± {ERROR_BAR_MODE}. "
        f"Kept {len(mean_df)} datapoints with at least {MIN_SEEDS_PER_POINT} seeds."
    )

    if dropped > 0:
        print(f"Dropped {dropped} datapoints with fewer than {MIN_SEEDS_PER_POINT} seeds.")

    if mean_df.empty:
        raise RuntimeError(
            f"No averaged datapoints have at least {MIN_SEEDS_PER_POINT} random seeds."
        )

    return mean_df


def print_compact_averaged_summary(df: pd.DataFrame) -> None:
    rows = []

    for _, row in df.sort_values(["g_force", "max_dt"]).iterrows():
        rows.append(
            {
                "g": format_number(row["g_force"], digits=4),
                "dt": format_dt(row["max_dt"]),
                "n": int(row["seed_count"]) if "seed_count" in row.index else "",
                "seeds": row.get("seeds_used", ""),
                "steady t [s]": format_mean_error(row, "steady_state_time_s"),
                "duration [s]": format_mean_error(row, "steady_measurement_duration_s"),
                "exit ratio": format_mean_error(row, "bubble_exit_ratio"),
                "prod ratio": format_mean_error(row, "bubble_production_ratio"),
                "exit rate [1/s]": format_mean_error(row, "steady_bubbles_exited_rate_for_plot"),
                "merge rate [1/s]": format_mean_error(row, "steady_bubbles_merged_rate_for_plot"),
                "diss rate [1/s]": format_mean_error(row, "steady_bubbles_dissolved_rate_for_plot"),
                "two-cycle": format_mean_error(row, "two_back_acceptance_ratio"),
                "runtime [s]": format_mean_error(row, "runtime_s"),
            }
        )

    print("\nAveraged steady-state datapoints used for plotting:")
    print(pd.DataFrame(rows).to_string(index=False))


# ---------------------------------------------------------------------
# Plot styling
# ---------------------------------------------------------------------

def style_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(top=False, right=False)
    ax.grid(True, which="both", alpha=0.25)

def gravity_label(g: float) -> str:
    return fr"$g={g:g}$"


def make_gravity_styles(df: pd.DataFrame) -> dict[float, dict[str, str]]:
    linestyles = ["-", "--", "-.", ":"]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]

    g_values = sorted(df["g_force"].dropna().unique())

    styles = {}
    for i, g in enumerate(g_values):
        styles[g] = {
            "linestyle": linestyles[i % len(linestyles)],
            "marker": markers[i % len(markers)],
        }

    return styles


def make_quantity_colors(columns: list[str]) -> dict[str, str]:
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    return {
        col: colors[i % len(colors)]
        for i, col in enumerate(columns)
    }


def add_combined_legends(
    ax,
    gravity_styles: dict[float, dict[str, str]],
    quantity_pairs: list[tuple[str, str]],
    quantity_colors: dict[str, str],
) -> None:
    quantity_handles = [
        Line2D(
            [0],
            [0],
            color=quantity_colors[col],
            linestyle="-",
            linewidth=2.2,
            label=label,
        )
        for col, label in quantity_pairs
    ]

    gravity_handles = [
        Line2D(
            [0],
            [0],
            color="black",
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=6,
            linewidth=1.8,
            label=gravity_label(g),
        )
        for g, style in reversed(list(gravity_styles.items()))
    ]

    leg1 = ax.legend(
        handles=quantity_handles,
        title="Quantity",
        loc="upper left",
        bbox_to_anchor=(1.02, 1.00),
        frameon=True,
    )
    ax.add_artist(leg1)

    ax.legend(
        handles=gravity_handles,
        title="Gravity",
        loc="lower left",
        bbox_to_anchor=(1.02, 0.00),
        frameon=True,
    )


# ---------------------------------------------------------------------
# Plot functions
# ---------------------------------------------------------------------

def save_single_metric_by_g(
    df: pd.DataFrame,
    y_col: str,
    ylabel: str,
    title: str,
    filename: str,
    yscale: str = "linear",
    ylim: tuple[float, float] | None = None,
) -> None:

    plot_y_col = mean_col(y_col)
    plot_err_col = err_col(y_col)

    if plot_y_col not in df.columns or not df[plot_y_col].notna().any():
        print(f"Skipping {filename}: no valid column {plot_y_col}.")
        return

    gravity_styles = make_gravity_styles(df)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    fig, ax = plt.subplots(figsize=(7, 5))

    for i, (g, g_style) in enumerate(gravity_styles.items()):
        sub = df[df["g_force"] == g].sort_values("max_dt")
        sub = sub.dropna(subset=["max_dt", plot_y_col])

        if AVERAGE_RANDOM_SEEDS:
            plot_count_col = count_col(y_col)
            if plot_count_col in sub.columns:
                sub = sub[sub[plot_count_col] >= MIN_SEEDS_PER_POINT]

        if sub.empty:
            continue

        if plot_err_col is not None and plot_err_col in sub.columns:
            yerr = sub[plot_err_col]
        else:
            yerr = None

        ax.errorbar(
            sub["max_dt"],
            sub[plot_y_col],
            yerr=yerr,
            color=colors[i % len(colors)],
            linestyle=g_style["linestyle"],
            marker=g_style["marker"],
            markersize=6,
            linewidth=1.8,
            capsize=3,
            label=gravity_label(g),
        )

    ax.set_xscale("log")

    if yscale == "log":
        ax.set_yscale("log")
    elif yscale == "linear":
        ax.set_yscale("linear")

    if X_LIM is not None:
        ax.set_xlim(*X_LIM)

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.set_xlabel(r"Maximum time step $\Delta t_{\max}$ [s]")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    style_axes(ax)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(
            handles[::-1],
            labels[::-1],
            title="Gravity",
            frameon=True,
            loc="best",
            fontsize=10,
        )

    fig.tight_layout()

    path = OUT_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote {path}")


def save_combined_metric_by_g(
    df: pd.DataFrame,
    columns: list[str],
    labels: list[str],
    ylabel: str,
    title: str,
    filename: str,
    yscale: str = "linear",
    ylim: tuple[float, float] | None = None,
) -> None:
    quantity_pairs = [
        (col, label)
        for col, label in zip(columns, labels)
        if mean_col(col) in df.columns and df[mean_col(col)].notna().any()
    ]

    if not quantity_pairs:
        print(f"Skipping {filename}: no valid columns.")
        return

    valid_columns = [col for col, _ in quantity_pairs]

    gravity_styles = make_gravity_styles(df)
    quantity_colors = make_quantity_colors(valid_columns)

    fig, ax = plt.subplots(figsize=(7.4, 5.0))

    for col, _label in quantity_pairs:
        plot_y_col = mean_col(col)
        plot_err_col = err_col(col)

        for g, g_style in gravity_styles.items():
            sub = df[df["g_force"] == g].sort_values("max_dt")
            sub = sub.dropna(subset=["max_dt", plot_y_col])

            if AVERAGE_RANDOM_SEEDS:
                plot_count_col = count_col(col)
                if plot_count_col in sub.columns:
                    sub = sub[sub[plot_count_col] >= MIN_SEEDS_PER_POINT]

            if sub.empty:
                continue

            if plot_err_col is not None and plot_err_col in sub.columns:
                yerr = sub[plot_err_col]
            else:
                yerr = None

            ax.errorbar(
                sub["max_dt"],
                sub[plot_y_col],
                yerr=yerr,
                color=quantity_colors[col],
                linestyle=g_style["linestyle"],
                marker=g_style["marker"],
                markersize=5.5,
                linewidth=1.8,
                alpha=0.95,
                capsize=3,
                label="_nolegend_",
            )

    ax.set_xscale("log")
    if yscale == "log":
        ax.set_yscale("log")
    elif yscale == "linear":
        ax.set_yscale("linear")

    if X_LIM is not None:
        ax.set_xlim(*X_LIM)

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.set_xlabel(r"Maximum time step $\Delta t_{\max}$ [s]")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    style_axes(ax)
    add_combined_legends(ax, gravity_styles, quantity_pairs, quantity_colors)

    fig.tight_layout()

    path = OUT_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote {path}")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df_raw = load_data()
    df = average_over_random_seeds(df_raw)

    if df.empty:
        raise RuntimeError("No successful steady-state runs found.")

    print_compact_averaged_summary(df)

    print("\nAvailable max_dt values per gravity:")
    for g, sub in df.groupby("g_force"):
        dt_values = ", ".join(format_dt(v) for v in sorted(sub["max_dt"].unique()))
        print(f"  g={g:g}: {dt_values}")

    # ------------------------------------------------------------------
    # 1. Steady-state ratio of gas leaving as bubbles
    # ------------------------------------------------------------------
    save_single_metric_by_g(
        df=df,
        y_col="bubble_exit_ratio",
        ylabel="Steady bubble gas exited / steady total gas exited [-]",
        title="Steady-state ratio of gas leaving as bubbles",
        filename="01_steady_bubble_exit_ratio_by_g.png",
        ylim=(1e-4, 1.0),
    )

    # ------------------------------------------------------------------
    # 2. Steady-state ratio of gas produced as bubbles
    # ------------------------------------------------------------------
    save_single_metric_by_g(
        df=df,
        y_col="bubble_production_ratio",
        ylabel="Steady bubble gas produced / steady total gas produced [-]",
        title="Steady-state ratio of gas produced as bubbles",
        filename="02_steady_bubble_production_ratio_by_g.png",
        ylim=(1e-2, 1.0),
    )

    # ------------------------------------------------------------------
    # 3. Steady-state bubble fates/rates
    # ------------------------------------------------------------------

    save_single_metric_by_g(
        df=df,
        y_col="steady_bubbles_created_rate_for_plot",
        ylabel="Steady bubbles created rate [1/s]",
        title="Steady-state bubble creation rate",
        filename="03a_steady_bubbles_created_rate_by_g.png",
        yscale="log",
        ylim=(1.0, 10000.0),
    )

    save_single_metric_by_g(
        df=df,
        y_col="steady_bubbles_exited_rate_for_plot",
        ylabel="Steady bubbles exited rate [1/s]",
        title="Steady-state bubble exit rate",
        filename="03b_steady_bubbles_exited_rate_by_g.png",
        yscale="log",
        ylim=(1e-1, 2000.0),
    )

    save_single_metric_by_g(
        df=df,
        y_col="steady_bubbles_dissolved_rate_for_plot",
        ylabel="Steady bubbles dissolved rate [1/s]",
        title="Steady-state bubble dissolution rate",
        filename="03c_steady_bubbles_dissolved_rate_by_g.png",
        yscale="log",
        ylim=(10.0, 2000.0),
    )

    save_single_metric_by_g(
        df=df,
        y_col="steady_bubbles_active_for_plot",
        ylabel="Active bubbles at final steady-state time [-]",
        title="Active bubbles during steady-state window",
        filename="03d_steady_bubbles_active_by_g.png",
        yscale="log",
        ylim=(1.0, 100.0),
    )

    save_single_metric_by_g(
        df=df,
        y_col="steady_bubbles_merged_rate_for_plot",
        ylabel="Steady bubble merge rate [1/s]",
        title="Steady-state bubble merging rate",
        filename="03e_steady_bubbles_merged_rate_by_g.png",
        yscale="linear",
        ylim=None,
    )

    # ------------------------------------------------------------------
    # 4. Steady-state coupling robustness
    # ------------------------------------------------------------------

    save_single_metric_by_g(
        df=df,
        y_col="two_back_acceptance_ratio",
        ylabel="Steady two-cycle acceptances / steady total acceptances [-]",
        title="Steady-state fraction of coupling acceptances that were two-cycle",
        filename="04a_steady_two_cycle_acceptance_fraction_by_g.png",
        ylim=(1e-4, 0.2),
    )

    save_single_metric_by_g(
        df=df,
        y_col="steady_coupling_timestep_reductions_rate",
        ylabel="Steady coupling timestep reductions rate [1/s]",
        title="Steady-state coupling timestep reduction rate",
        filename="04b_steady_coupling_timestep_reduction_rate_by_g.png",
        yscale="linear",
        ylim=(0.0, 4.0),
    )

    # ------------------------------------------------------------------
    # 5. Steady-state detection timing
    # ------------------------------------------------------------------

    save_single_metric_by_g(
        df=df,
        y_col="steady_state_time_s",
        ylabel="Steady-state detection time [s]",
        title="Time when steady state was detected",
        filename="05a_steady_state_detection_time_by_g.png",
        yscale="linear",
        ylim=(1e-1, 5.0),
    )

    save_single_metric_by_g(
        df=df,
        y_col="steady_measurement_duration_s",
        ylabel="Steady-state measurement duration [s]",
        title="Steady-state measurement duration",
        filename="05b_steady_measurement_duration_by_g.png",
        yscale="linear",
        ylim=(1e-1, 5.0),
    )

    # ------------------------------------------------------------------
    # 6. Runtime
    # ------------------------------------------------------------------
    save_single_metric_by_g(
        df=df,
        y_col="runtime_s",
        ylabel="Runtime [s]",
        title="Runtime to steady-state stop/end",
        filename="06_runtime_by_g.png",
        yscale="log",
        ylim=(1.0, 10000),
    )

    compact_path = OUT_DIR / "campaign_summary_steady_sorted_with_derived_quantities.csv"
    df.to_csv(compact_path, index=False)
    print(f"Wrote {compact_path}")


if __name__ == "__main__":
    main()