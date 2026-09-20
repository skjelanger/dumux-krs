#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Overlay bubble Reynolds-number distributions from one or more G runs."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullFormatter

plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
})

SCRIPT_DIR = Path(__file__).resolve().parent
APP_DIR = SCRIPT_DIR.parent
REPO_ROOT = SCRIPT_DIR.parents[2]
DEFAULT_LOG_DIR = (REPO_ROOT / "build-cmake/appl/pnm-bubbles").resolve()
G_FILE_PATTERN = re.compile(r"bubble_reynolds_G(.+)\.csv$")
DEFAULT_G_VALUES = (10, 100, 300)
PLOT_COLORS = ("C0", "C1", "C2", "C4")
DEFAULT_OUTPUT = APP_DIR / "plots/bubble_reynolds_distribution.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv",
        nargs="*",
        type=Path,
        help="Reynolds CSVs (default: 10 G, 100 G, and 300 G)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output image (default: bubble_reynolds_distribution.png)",
    )
    timestep_group = parser.add_mutually_exclusive_group()
    timestep_group.add_argument(
        "--step",
        type=int,
        help="Accepted timestep to plot (default: latest step in each CSV)",
    )
    timestep_group.add_argument(
        "--all-steps",
        action="store_true",
        help="Plot all accumulated observations from every accepted timestep",
    )
    parser.add_argument("--bins", type=int, default=50)
    parser.add_argument(
        "--log-x",
        action="store_true",
        help="Use logarithmic Reynolds-number bins and x-axis",
    )
    parser.add_argument(
        "--linear-y",
        action="store_true",
        help="Use a linear frequency axis instead of the default logarithmic axis",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save the plot without opening an interactive window",
    )
    return parser.parse_args()


def gravity_value(csv_path: Path) -> float | None:
    match = G_FILE_PATTERN.fullmatch(csv_path.name)
    if match is None:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def run_label(csv_path: Path) -> str:
    gravity = gravity_value(csv_path)
    return f"G = {gravity:g}" if gravity is not None else csv_path.stem


def resolve_csvs(csv_paths: list[Path]) -> list[Path]:
    if csv_paths:
        resolved = [path.resolve() for path in csv_paths]
    else:
        resolved = [
            DEFAULT_LOG_DIR / f"bubble_reynolds_G{gravity:g}.csv"
            for gravity in DEFAULT_G_VALUES
        ]

    if not resolved:
        raise FileNotFoundError(
            f"No Reynolds CSV files selected in {DEFAULT_LOG_DIR}"
        )

    missing = [path for path in resolved if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Could not find: {missing}")

    return resolved


def load_selected_step(
    csv_path: Path,
    requested_step: int | None,
    all_steps: bool,
) -> tuple[pd.DataFrame, int | None]:
    data = pd.read_csv(csv_path)
    required = {"reynoldsNumber", "bubbleId", "step"}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise RuntimeError(f"{csv_path}: missing required columns: {missing}")

    data["reynoldsNumber"] = pd.to_numeric(data["reynoldsNumber"], errors="coerce")
    data["step"] = pd.to_numeric(data["step"], errors="coerce")
    data = data.loc[
        np.isfinite(data["reynoldsNumber"])
        & (data["reynoldsNumber"] >= 0.0)
        & data["step"].notna()
    ].copy()
    if data.empty:
        raise RuntimeError(f"{csv_path}: no valid Reynolds-number samples found")

    available_steps = data["step"].astype(int)
    if all_steps:
        return data, None

    selected_step = requested_step if requested_step is not None else int(available_steps.max())
    selected = data.loc[data["step"] == selected_step].copy()
    if selected.empty:
        raise RuntimeError(
            f"{csv_path}: no samples for step {selected_step}; "
            f"available range is {available_steps.min()} to {available_steps.max()}"
        )

    return selected, selected_step


def common_bin_edges(values: list[np.ndarray], bins: int, logarithmic: bool) -> np.ndarray:
    combined = np.concatenate(values)
    value_min = float(combined.min())
    value_max = float(combined.max())

    if logarithmic and value_min <= 0.0:
        raise RuntimeError("Logarithmic plotting requires positive Reynolds numbers.")

    if value_min == value_max:
        delta = 0.1 * abs(value_min) if value_min != 0.0 else 0.5
        value_min -= delta
        value_max += delta

    if logarithmic:
        return np.geomspace(value_min, value_max, bins + 1)
    return np.linspace(value_min, value_max, bins + 1)


def main() -> None:
    args = parse_args()
    if args.bins < 1:
        raise ValueError("--bins must be at least 1")

    csv_paths = resolve_csvs(args.csv)
    datasets = []
    for csv_path in csv_paths:
        data, selected_step = load_selected_step(
            csv_path,
            args.step,
            args.all_steps,
        )
        values = data["reynoldsNumber"].to_numpy(dtype=float)
        if args.log_x:
            positive = values[values > 0.0]
            if positive.size == 0:
                raise RuntimeError(f"{csv_path}: no positive Reynolds numbers for log plotting")
            if positive.size != values.size:
                print(f"{run_label(csv_path)}: excluded {values.size - positive.size} zero samples")
            values = positive
        datasets.append((csv_path, data, selected_step, values))

    bin_edges = common_bin_edges(
        [dataset[3] for dataset in datasets], args.bins, args.log_x
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    for index, (csv_path, data, selected_step, values) in enumerate(datasets):
        color = PLOT_COLORS[index % len(PLOT_COLORS)]
        mean = float(np.mean(values))
        label = f"{run_label(csv_path)} (mean {mean:.3g})"

        ax.hist(
            values,
            bins=bin_edges,
            histtype="step",
            color=color,
            linewidth=2.0,
            label=label,
        )
        # ax.axvline(mean, color=color, linewidth=1.3, linestyle="--", alpha=0.85)

        median = float(np.median(values))
        q10, q90 = np.quantile(values, [0.1, 0.9])
        print(f"\n{run_label(csv_path)}: {csv_path}")
        if selected_step is None:
            steps = data["step"].astype(int)
            print(f"  Selected steps:  all ({steps.min()} to {steps.max()})")
        else:
            print(f"  Selected step:   {selected_step}")
        if "time" in data.columns:
            times = pd.to_numeric(data["time"], errors="coerce").dropna().unique()
            if times.size == 1:
                print(f"  Time:            {times[0]:.8g} s")
        print(f"  Samples:         {values.size}")
        print(f"  Unique bubbles:  {data['bubbleId'].nunique()}")
        print(f"  Minimum:         {values.min():.8g}")
        print(f"  10th percentile: {q10:.8g}")
        print(f"  Mean:            {mean:.8g}")
        print(f"  Median:          {median:.8g}")
        print(f"  90th percentile: {q90:.8g}")
        print(f"  Maximum:         {values.max():.8g}")

    selected_steps = {dataset[2] for dataset in datasets}

    if args.log_x:
        ax.set_xscale("log")
    else:
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3))
    if not args.linear_y:
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.5)
        ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,)))
        ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
        ax.yaxis.set_minor_formatter(NullFormatter())

    ax.set_xlabel(r"Bubble Reynolds number, $\mathrm{Re}$ [-]")
    ax.set_ylabel("Number of observations [-]")
    # ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(top=False, right=False)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=True)
    fig.tight_layout()

    output = (args.output or DEFAULT_OUTPUT).resolve()
    if args.all_steps:
        selection_suffix = "all_timesteps"
    elif args.step is not None:
        selection_suffix = f"step{args.step}"
    else:
        selection_suffix = "final_timestep"
    output = output.with_name(
        f"{output.stem}_{selection_suffix}{output.suffix}"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    print(f"\nWrote {output}")

    if args.no_show:
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
