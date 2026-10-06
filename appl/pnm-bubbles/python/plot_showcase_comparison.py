#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Compare steady-state ratios and runtime for the two network sizes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
import pandas as pd

import plot_steady_runs_byG as steady


SCRIPT_DIR = Path(__file__).resolve().parent
APP_DIR = SCRIPT_DIR.parent
DATA_DIR = APP_DIR / "data"
OUT_DIR = DATA_DIR / "plots_showcase_comparison"


@dataclass(frozen=True)
class Campaign:
    label: str
    directory: Path
    color: str
    marker: str


CAMPAIGNS = [
    Campaign(
        label=r"$5\times5\times5$ network",
        directory=DATA_DIR / "campaign_steady_runs_noslip",
        color="tab:blue",
        marker="o",
    ),
    Campaign(
        label=r"$10\times10\times10$ network",
        directory=DATA_DIR / "campaign_steady_runs_showcase_large_noslip",
        color="tab:orange",
        marker="s",
    ),
]

# The showcase campaign currently contains one accepted realization at each
# gravity. Keep those means in the comparison; their unavailable STD is drawn
# as a zero-length error bar.
steady.MIN_OBSERVATIONS_PER_GRAVITY = 1


def load_campaign(campaign: Campaign) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load, filter, and aggregate one campaign with the by-G workflow."""
    summary_csv = campaign.directory / "campaign_summary.csv"

    if not summary_csv.is_file():
        raise FileNotFoundError(f"Could not find {summary_csv.resolve()}")

    steady.CAMPAIGN_DIR = campaign.directory
    steady.SUMMARY_CSV = summary_csv

    print(f"\n{'=' * 72}\n{campaign.label}\n{'=' * 72}")
    raw_df = steady.load_data()
    gravity_df = steady.aggregate_by_gravity(raw_df)
    return raw_df, gravity_df


def plot_metric_comparison(
    results: list[tuple[Campaign, pd.DataFrame, pd.DataFrame]],
    metric: str,
    ylabel: str,
    filename: str,
    ylim: tuple[float | None, float | None] = (0.0, 1.0),
    yscale: str = "linear",
    x_axis: str = "gravity",
    overlay_path: Path | None = None,
    overlay_caption: str | None = None,
) -> None:
    """Plot one metric for both campaigns against the selected x-axis."""
    fig, ax = plt.subplots(figsize=steady.FIGURE_SIZE)
    plotted = False

    for campaign, _raw_df, gravity_df in results:
        mean_column = f"{metric}_mean"
        error_column = steady.error_column(metric)
        count_column = f"{metric}_count"
        required = ["g_force", mean_column, error_column, count_column]

        if any(column not in gravity_df.columns for column in required):
            print(f"Skipping {campaign.label} in {filename}: missing columns.")
            continue

        plot_df = (
            gravity_df.loc[gravity_df[count_column] >= 1]
            .dropna(subset=["g_force", mean_column])
            .sort_values("g_force")
        )

        if plot_df.empty:
            continue

        if x_axis == "detachment_ratio":
            x_values = steady.detachment_radius_ratio_from_g(plot_df["g_force"])
        else:
            x_values = plot_df["g_force"]

        errorbar = ax.errorbar(
            x_values,
            plot_df[mean_column],
            yerr=plot_df[error_column].fillna(0.0),
            color=campaign.color,
            marker=campaign.marker,
            linestyle="none",
            markersize=7,
            linewidth=1.8,
            elinewidth=steady.ERROR_BAR_LINEWIDTH,
            capsize=steady.ERROR_BAR_CAPSIZE,
            capthick=steady.ERROR_BAR_LINEWIDTH,
            label=campaign.label,
            zorder=3,
        )
        steady.soften_error_bars(errorbar)
        plotted = True

    if not plotted:
        plt.close(fig)
        print(f"Skipping {filename}: no valid data.")
        return

    ax.set_ylabel(ylabel)
    ax.set_xscale("log")
    if x_axis == "detachment_ratio":
        ax.set_xlim(0.2, 1.8)
        ax.set_xticks([0.2, 0.4, 0.8, 1.6])
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda value, _: f"{value:.1f}")
        )
        ax.set_xlabel(r"Relative detachment radius $r_d/\overline{r}_p$ [-]")
    else:
        ax.set_xticks([1, 10, 100, 300])
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda value, _: f"{value:g}")
        )
        ax.set_xlabel(r"Gravity multiplier $\mathrm{\Gamma}$ [-]")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yscale(yscale)
    ax.set_ylim(*ylim)
    steady.style_axes(ax)
    ax.legend(loc="best")
    if overlay_path is not None:
        steady.add_image_overlay(
            ax=ax,
            image_path=overlay_path,
            caption=overlay_caption,
            xy=(0.79, 0.50),
            zoom=0.14,
            caption_offset_y=0.12,
        )
    steady.apply_fixed_figure_layout(fig)

    output_path = OUT_DIR / filename
    fig.savefig(output_path, dpi=steady.FIGURE_DPI)
    plt.close(fig)
    print(f"Wrote {output_path}")


def plot_bubble_fate_ratios(
    results: list[tuple[Campaign, pd.DataFrame, pd.DataFrame]],
) -> None:
    """Compare the three bubble-fate ratios against relative bubble size."""
    metrics = [
        ("bubble_exited_per_created", "Exited", "o"),
        ("bubble_transferred_per_created", "Transferred", "s"),
        ("bubble_merged_per_created", "Merged", "^"),
    ]
    filename = (
        "03_steady_bubble_fate_ratios_comparison_"
        "vs_detachment_radius_ratio.png"
    )

    fig, ax = plt.subplots(figsize=steady.FIGURE_SIZE)
    plotted = False

    for campaign, _raw_df, gravity_df in results:
        for metric, fate_label, fate_marker in metrics:
            mean_column = f"{metric}_mean"
            error_column = steady.error_column(metric)
            count_column = f"{metric}_count"
            required = ["g_force", mean_column, error_column, count_column]

            if any(column not in gravity_df.columns for column in required):
                continue

            plot_df = (
                gravity_df.loc[gravity_df[count_column] >= 1]
                .dropna(subset=["g_force", mean_column])
                .copy()
            )

            if plot_df.empty:
                continue

            plot_df["detachment_radius_ratio"] = (
                steady.detachment_radius_ratio_from_g(plot_df["g_force"])
            )
            plot_df = plot_df.sort_values("detachment_radius_ratio")

            errorbar = ax.errorbar(
                plot_df["detachment_radius_ratio"],
                plot_df[mean_column],
                yerr=plot_df[error_column].fillna(0.0),
                color=campaign.color,
                marker=fate_marker,
                linestyle="none",
                markersize=6,
                linewidth=1.8,
                elinewidth=steady.ERROR_BAR_LINEWIDTH,
                capsize=steady.ERROR_BAR_CAPSIZE,
                capthick=steady.ERROR_BAR_LINEWIDTH,
                markeredgewidth=1.5,
                label=f"{campaign.label}: {fate_label}",
                zorder=3,
            )
            steady.soften_error_bars(errorbar)
            plotted = True

    if not plotted:
        plt.close(fig)
        print(f"Skipping {filename}: no valid data.")
        return

    ax.set_xscale("log")
    ax.set_xlim(0.2, 1.8)
    ax.set_xticks([0.2, 0.4, 0.8, 1.6])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1f}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"Relative detachment radius $r_d/\overline{r}_p$ [-]")
    ax.set_ylabel("Bubble fate ratios [-]")
    ax.set_ylim(bottom=0.0)
    steady.style_axes(ax)
    ax.legend(loc="best", fontsize=9)
    steady.apply_fixed_figure_layout(fig)

    output_path = OUT_DIR / filename
    fig.savefig(output_path, dpi=steady.FIGURE_DPI)
    plt.close(fig)
    print(f"Wrote {output_path}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Plot error bars: {steady.error_statistic_label()}")
    results = [
        (campaign, *load_campaign(campaign))
        for campaign in CAMPAIGNS
    ]

    plot_metric_comparison(
        results,
        metric="bubble_exit_ratio",
        ylabel="Bubble gas exit ratio [-]",
        filename="01_steady_bubble_exit_ratio_comparison_vs_g.png",
    )
    plot_metric_comparison(
        results,
        metric="bubble_exit_ratio",
        ylabel="Bubble gas exit ratio [-]",
        filename=(
            "01b_steady_bubble_exit_ratio_comparison_"
            "vs_detachment_radius_ratio.png"
        ),
        x_axis="detachment_ratio",
        overlay_path=steady.PNM_OUTLET_IMAGE,
        overlay_caption="Outlet pores",
    )
    plot_metric_comparison(
        results,
        metric="bubble_production_ratio",
        ylabel="Bubble gas production ratio [-]",
        filename="02_steady_bubble_production_ratio_comparison_vs_g.png",
    )
    plot_metric_comparison(
        results,
        metric="bubble_production_ratio",
        ylabel="Bubble gas production ratio [-]",
        filename=(
            "02b_steady_bubble_production_ratio_comparison_"
            "vs_detachment_radius_ratio.png"
        ),
        x_axis="detachment_ratio",
        overlay_path=steady.PNM_INLET_IMAGE,
        overlay_caption="Source pores",
    )
    plot_bubble_fate_ratios(results)
    plot_metric_comparison(
        results,
        metric="two_back_acceptance_ratio",
        ylabel="Two-cycle acceptance ratio [-]",
        filename="04_steady_two_cycle_fraction_comparison_vs_g.png",
    )
    plot_metric_comparison(
        results,
        metric="runtime_s",
        ylabel="Runtime [s]",
        filename="05_runtime_comparison_vs_g.png",
        ylim=(None, None),
        yscale="log",
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
