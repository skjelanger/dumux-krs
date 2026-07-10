#!/usr/bin/env python3

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


SUMMARY_CSV = Path("campaign_runs/campaign_summary.csv")
OUT_DIR = Path("campaign_runs/plots_by_g")

X_LIM = (1e-5, 1e-3)
VALID_STATUSES = {"ok", "existing_parsed"}
PLOT_G_VALUES = [1, 20, 40, 60, 80, 100]

AVERAGE_RANDOM_SEEDS = True
MIN_SEEDS_PER_POINT = 2

# "std" shows seed-to-seed variability.
# "sem" shows uncertainty in the estimated mean.
ERROR_BAR_MODE = "sem" # "std" or "sem"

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

    df = df.dropna(subset=["g_force", "max_dt", "gas_produced_total_kg"])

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
    df = df.drop_duplicates(subset=dedup_cols, keep="last")
    after = len(df)

    if after < before:
        print(f"Dropped {before - after} duplicate rows.")

    df = df.sort_values(["g_force", "max_dt"])

    # ------------------------------------------------------------------
    # Derived ratios
    # ------------------------------------------------------------------

    # 1. Fraction of the gas leaving through the top that leaves as bubbles.
    #    Inverse is continuum-exit fraction.
    df["bubble_exit_ratio"] = safe_divide(
        df["bubble_gas_exited_top_kg"],
        df["total_gas_exited_top_kg"],
    )

    # 2. Fraction of produced gas produced as bubbles.
    #    Inverse is continuum-production fraction.
    df["bubble_production_ratio"] = safe_divide(
        df["gas_produced_as_bubbles_kg"],
        df["gas_produced_total_kg"],
    )

    # ------------------------------------------------------------------
    # Coupling diagnostics
    # ------------------------------------------------------------------

    df["coupling_acceptances_total"] = (
        column_or_zero(df, "exact_fixed_point_acceptances")
        + column_or_zero(df, "two_back_acceptances")
    )

    df["two_back_acceptance_ratio"] = safe_divide(
        column_or_zero(df, "two_back_acceptances"),
        df["coupling_acceptances_total"],
    )

    # ------------------------------------------------------------------
    # Derived bubble fate counters
    # ------------------------------------------------------------------

    df["bubbles_dissolved_total"] = (
        column_or_zero(df, "bubbles_dissolved_invaded")
        + column_or_zero(df, "bubbles_dissolved_too_big")
    )

    df["bubbles_still_active_approx"] = (
        column_or_zero(df, "bubbles_created")
        - column_or_zero(df, "bubbles_exited")
        - column_or_zero(df, "bubbles_dissolved_total")
        - column_or_zero(df, "bubbles_merged")
        - column_or_zero(df, "bubbles_stuck_inlet")
    ).clip(lower=0)

    # Prefer the true final active bubble count if the simulator/runner saved it.
    # Fall back to the approximate count for old CSV files or old rows.
    if "bubbles_active_final" in df.columns and df["bubbles_active_final"].notna().any():
        df["bubbles_active_for_plot"] = df["bubbles_active_final"].where(
            df["bubbles_active_final"].notna(),
            df["bubbles_still_active_approx"],
        )

        n_exact = int(df["bubbles_active_final"].notna().sum())
        n_total = len(df)
        print(
            f"Using bubbles_active_final for {n_exact}/{n_total} rows; "
            "using approximation for the rest."
        )
    else:
        df["bubbles_active_for_plot"] = df["bubbles_still_active_approx"]
        print("bubbles_active_final not found; using approximate active bubble count.")

    return df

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
    if pd.isna(value):
        return "nan"

    value = float(value)

    if value == 0.0:
        return "0"

    abs_value = abs(value)

    if abs_value < 1e-3 or abs_value >= 1e4:
        return f"{value:.{digits}e}"

    return f"{value:.{digits}g}"


def format_dt(value) -> str:
    if pd.isna(value):
        return "nan"
    return f"{float(value):.0e}"


def format_mean_error(row: pd.Series, col: str, digits: int = 3) -> str:
    mean_name = mean_col(col)
    err_name = err_col(col)
    count_name = count_col(col)

    if mean_name not in row.index:
        return ""

    mean = row[mean_name]

    if pd.isna(mean):
        return ""

    if (
        err_name is None
        or err_name not in row.index
        or pd.isna(row[err_name])
        or count_name not in row.index
        or row[count_name] < MIN_SEEDS_PER_POINT
    ):
        return format_number(mean, digits)

    return f"{format_number(mean, digits)} ± {format_number(row[err_name], digits)}"


def print_averaged_summary(df: pd.DataFrame) -> None:
    if not PRINT_AVERAGED_SUMMARY:
        return

    rows = []

    for _, row in df.sort_values(["g_force", "max_dt"]).iterrows():
        rows.append(
            {
                "g": format_number(row["g_force"], digits=4),
                "max_dt": format_dt(row["max_dt"]),
                "n": int(row["seed_count"]) if "seed_count" in row.index else "",
                "seeds": row.get("seeds_used", ""),
                "exit ratio": format_mean_error(row, "bubble_exit_ratio"),
                "prod ratio": format_mean_error(row, "bubble_production_ratio"),
                "exited": format_mean_error(row, "bubbles_exited"),
                "dissolved": format_mean_error(row, "bubbles_dissolved_total"),
                "active": format_mean_error(row, "bubbles_active_for_plot"),
                "runtime [s]": format_mean_error(row, "runtime_s"),
            }
        )

    print("\nAveraged datapoints:")
    print(pd.DataFrame(rows).to_string(index=False))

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
        "bubbles_exited",
        "bubbles_dissolved_total",
        "bubbles_active_for_plot",
        "coupling_acceptances_total",
        "two_back_acceptance_ratio",
        "coupling_timestep_reductions",
        "runtime_s",
    ]
    metric_cols = [col for col in metric_cols if col in df.columns]

    grouped = df.groupby(group_cols, dropna=False)

    mean_df = grouped[metric_cols].mean().reset_index()
    std_df = grouped[metric_cols].std(ddof=1).reset_index()
    count_df = grouped[metric_cols].count().reset_index()

    seed_info = grouped["random_seed"].agg(
        seed_count=lambda values: int(
            pd.to_numeric(values, errors="coerce").dropna().nunique()
        ),
        seeds_used=format_seed_list,
    ).reset_index()

    mean_df = mean_df.merge(seed_info, on=group_cols, how="left")

    for col in metric_cols:
        mean_df[f"{col}_mean"] = mean_df[col]
        mean_df[f"{col}_std"] = std_df[col]
        mean_df[f"{col}_count"] = count_df[col]
        mean_df[f"{col}_sem"] = mean_df[f"{col}_std"] / mean_df[f"{col}_count"].pow(0.5)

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

# ---------------------------------------------------------------------
# Plot styling
# ---------------------------------------------------------------------

def style_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(top=False, right=False)
    ax.grid(True, which="both", alpha=0.25)


def set_y_scale(ax, yscale: str) -> None:
    if yscale == "symlog":
        ax.set_yscale("symlog", linthresh=1)
    else:
        ax.set_yscale(yscale)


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
        for g, style in gravity_styles.items()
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

    fig, ax = plt.subplots(figsize=(7.0, 5.0))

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
    set_y_scale(ax, yscale)

    if X_LIM is not None:
        ax.set_xlim(*X_LIM)

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.set_xlabel(r"Maximum time step $\Delta t_{\max}$ [s]")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    style_axes(ax)
    ax.legend(title="Gravity", frameon=True, loc="best", fontsize=10)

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
    set_y_scale(ax, yscale)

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


def count_col(col: str) -> str:
    if AVERAGE_RANDOM_SEEDS:
        return f"{col}_count"
    return ""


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


def print_compact_averaged_summary(df: pd.DataFrame) -> None:
    rows = []

    for _, row in df.sort_values(["g_force", "max_dt"]).iterrows():
        rows.append(
            {
                "g": format_number(row["g_force"], digits=4),
                "dt": format_dt(row["max_dt"]),
                "n": int(row["seed_count"]) if "seed_count" in row.index else "",
                "seeds": row.get("seeds_used", ""),
                "exit ratio": format_mean_error(row, "bubble_exit_ratio"),
                "prod ratio": format_mean_error(row, "bubble_production_ratio"),
                "runtime [s]": format_mean_error(row, "runtime_s"),
            }
        )

    print("\nAveraged datapoints used for plotting:")
    print(pd.DataFrame(rows).to_string(index=False))


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df_raw = load_data()
    df = average_over_random_seeds(df_raw)

    if df.empty:
        raise RuntimeError("No successful runs found.")

    print_compact_averaged_summary(df)

    print("\nAvailable max_dt values per gravity:")
    for g, sub in df.groupby("g_force"):
        dt_values = ", ".join(format_dt(v) for v in sorted(sub["max_dt"].unique()))
        print(f"  g={g:g}: {dt_values}")

    # ------------------------------------------------------------------
    # 1. Ratio of gas leaving as bubbles
    # ------------------------------------------------------------------
    save_single_metric_by_g(
        df=df,
        y_col="bubble_exit_ratio",
        ylabel="Bubble gas exited / total gas exited [-]",
        title="Ratio of gas leaving as bubbles",
        filename="01_bubble_exit_ratio_by_g.png",
        ylim=(0.0, 1.0),
    )

    # ------------------------------------------------------------------
    # 2. Ratio of gas produced as bubbles
    # ------------------------------------------------------------------
    save_single_metric_by_g(
        df=df,
        y_col="bubble_production_ratio",
        ylabel="Bubble gas produced / total gas produced [-]",
        title="Ratio of gas produced as bubbles",
        filename="02_bubble_production_ratio_by_g.png",
        ylim=(0.0, 1.0),
    )

    # ------------------------------------------------------------------
    # 3. Bubble fates
    # ------------------------------------------------------------------

    save_single_metric_by_g(
        df=df,
        y_col="bubbles_exited",
        ylabel="Bubbles exited [-]",
        title="Bubbles exited",
        filename="03a_bubbles_exited_by_g.png",
        yscale="log",
    )

    save_single_metric_by_g(
        df=df,
        y_col="bubbles_dissolved_total",
        ylabel="Bubbles dissolved [-]",
        title="Bubbles dissolved",
        filename="03b_bubbles_dissolved_by_g.png",
        yscale="log",
    )

    save_single_metric_by_g(
        df=df,
        y_col="bubbles_active_for_plot",
        ylabel="Bubbles still active [-]",
        title="Bubbles still active at final time",
        filename="03c_bubbles_active_by_g.png",
        yscale="log",
    )

    # ------------------------------------------------------------------
    # 4. Coupling robustness
    # ------------------------------------------------------------------

    save_single_metric_by_g(
        df=df,
        y_col="two_back_acceptance_ratio",
        ylabel="Two-cycle acceptances / total acceptances [-]",
        title="Fraction of coupling acceptances that were two-cycle",
        filename="04a_two_cycle_acceptance_fraction_by_g.png",
        ylim=(0.0, 1.0),
    )

    save_single_metric_by_g(
        df=df,
        y_col="coupling_timestep_reductions",
        ylabel="Timestep reductions [-]",
        title="Coupling timestep reductions",
        filename="04b_coupling_timestep_reductions_by_g.png",
        yscale="linear",
    )

    # ------------------------------------------------------------------
    # 5. Runtime
    # ------------------------------------------------------------------
    save_single_metric_by_g(
        df=df,
        y_col="runtime_s",
        ylabel="Runtime [s]",
        title="Runtime",
        filename="05_runtime_by_g.png",
        yscale="log",
    )

    compact_path = OUT_DIR / "campaign_summary_sorted_with_derived_quantities.csv"
    df.to_csv(compact_path, index=False)
    print(f"Wrote {compact_path}")


if __name__ == "__main__":
    main()