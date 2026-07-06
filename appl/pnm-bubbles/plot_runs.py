#!/usr/bin/env python3

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


SUMMARY_CSV = Path("campaign_runs/campaign_summary.csv")
OUT_DIR = Path("campaign_runs/plots")


def load_data() -> pd.DataFrame:
    df = pd.read_csv(SUMMARY_CSV, na_values=["None", "nan", "NaN", ""])

    df = df[df["status"] == "ok"].copy()

    for col in df.columns:
        if col not in ["status", "run_dir", "run_name", "stderr_log", "stdout_log"]:
            df[col] = pd.to_numeric(df[col], errors="ignore")

    df = df.sort_values("max_dt")

    df["bubble_exit_fraction_of_total_gas"] = (
        df["bubble_gas_exited_top_kg"] / df["gas_produced_total_kg"]
    )

    df["continuum_exit_fraction_of_total_gas"] = (
        df["continuum_gas_exited_top_kg"] / df["gas_produced_total_kg"]
    )

    df["total_exit_fraction_of_total_gas"] = (
        df["total_gas_exited_top_kg"] / df["gas_produced_total_kg"]
    )

    df["bubble_exit_fraction_of_bubble_gas"] = (
        df["bubble_gas_exited_top_kg"] / df["gas_produced_as_bubbles_kg"]
    )

    df["dissolved_fraction_of_bubble_gas"] = (
        df["bubble_gas_dissolved_internally_kg"] / df["gas_produced_as_bubbles_kg"]
    )

    return df


def save_plot(df, columns, labels, ylabel, title, filename, yscale="linear"):
    fig, ax = plt.subplots(figsize=(8, 5))

    markers = [
        "o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "8"
    ]

    for i, (col, label) in enumerate(zip(columns, labels)):
        ax.plot(
            df["max_dt"],
            df[col],
            marker=markers[i % len(markers)],
            markersize=6,
            linewidth=1.8,
            label=label,
        )

    ax.set_xscale("log")
    ax.set_yscale(yscale)
    ax.set_xlabel(r"Maximum time step $\Delta t_{\max}$ [s]")
    ax.set_xlim(1e-5, 1e-3)

    ax.set_ylabel(ylabel)
    ax.set_title(title)

    # Remove top and right spines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Keep ticks only on left and bottom
    ax.tick_params(top=False, right=False)

    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig.tight_layout()

    path = OUT_DIR / filename
    fig.savefig(path, dpi=300)
    plt.close(fig)

    print(f"Wrote {path}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()

    print(df[[
        "max_dt",
        "bubble_gas_exited_top_kg",
        "continuum_gas_exited_top_kg",
        "total_gas_exited_top_kg",
        "runtime_s",
    ]])

    save_plot(
        df,
        columns=[
            "bubble_gas_exited_top_kg",
            "continuum_gas_exited_top_kg",
            "total_gas_exited_top_kg",
            #"bubble_gas_dissolved_internally_kg",
            "gas_still_in_active_bubbles_kg",
        ],
        labels=[
            "Bubble gas exited top",
            "Continuum gas exited top",
            "Total gas exited top",
            #"Bubble gas dissolved internally",
            "Gas still in active bubbles",
        ],
        ylabel="Gas mass [kg]",
        title="Gas fate",
        filename="gas_fate_vs_maxDt.png",
    )

    save_plot(
        df,
        columns=[
            "gas_produced_total_kg",
            "gas_produced_as_bubbles_kg",
            "gas_produced_into_continuum_kg",
        ],
        labels=[
            "Total gas produced",
            "Produced as bubbles",
            "Produced into continuum",
        ],
        ylabel="Gas mass [kg]",
        title="Gas production",
        filename="gas_production_vs_maxDt.png",
    )

    save_plot(
        df,
        columns=[
            "bubble_exit_fraction_of_total_gas",
            "continuum_exit_fraction_of_total_gas",
            "total_exit_fraction_of_total_gas",
        ],
        labels=[
            "Bubble exit / total produced",
            "Continuum exit / total produced",
            "Total exit / total produced",
        ],
        ylabel="Fraction [-]",
        title="Gas exit fractions",
        filename="gas_exit_fractions_vs_maxDt.png",
    )

    save_plot(
        df,
        columns=[
            "bubble_exit_fraction_of_bubble_gas",
            "dissolved_fraction_of_bubble_gas",
        ],
        labels=[
            "Bubble exited",
            "Bubble dissolved",
        ],
        ylabel="Fraction [-]",
        title="Bubble fates",
        filename="bubble_gas_fractions_vs_maxDt.png",
    )

    save_plot(
        df,
        columns=[
            "bubbles_created",
            "bubbles_exited",
            "bubbles_dissolved_invaded",
            "bubbles_merged",
            "bubbles_stuck",
        ],
        labels=[
            "Created",
            "Exited",
            "Dissolved",
            "Merged",
            "Stuck",
        ],
        ylabel="Count [-]",
        title="Bubble events",
        filename="bubble_counters_vs_maxDt.png",
    )

    save_plot(
        df,
        columns=[
            "exact_fixed_point_acceptances",
            "two_back_acceptances",
            "coupling_timestep_reductions",
        ],
        labels=[
            "Exact fixed-point",
            "Two-back fixed-point",
            "Timestep reductions",
        ],
        ylabel="Count [-]",
        title="Coupling statistics",
        filename="coupling_stats_vs_maxDt.png",
        yscale="log",
    )

    save_plot(
        df,
        columns=["runtime_s"],
        labels=["Runtime"],
        ylabel="Runtime [s]",
        title="Runtime",
        filename="runtime_vs_maxDt.png",
        yscale="log",
    )

    compact_path = OUT_DIR / "campaign_summary_sorted_with_fractions.csv"
    df.to_csv(compact_path, index=False)
    print(f"Wrote {compact_path}")


if __name__ == "__main__":
    main()