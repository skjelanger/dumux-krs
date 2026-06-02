#!/usr/bin/env python3
import re
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


# ============================================================
# Configuration
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_BASE = (SCRIPT_DIR / "../../build-cmake/appl/pnm-bubbles").resolve()

CASES = {
    "1G": {
        "label": r"$1g$",
        "file": "bubble_hist.csv",
        "color": "C0",
    },
    "10G": {
        "label": r"$10g$",
        "file": "bubble_hist_10G.csv",
        "color": "C1",
    },
    "50G": {
        "label": r"$50g$",
        "file": "bubble_hist_50G.csv",
        "color": "C3",
    },
}

OUT_DIR = Path("/mnt/c/Users/Kristoffer/Pictures/paper2")
OUT_PREFIX = "bubble_hist_report"

TIME_SCALE = 1e3
TIME_LABEL = r"Time [$\mathrm{ms}$]"

RADIUS_SCALE = 1e6
RADIUS_LABEL = r"Bubble radius [$\mu\mathrm{m}$]"


# ============================================================
# Matplotlib styling
# ============================================================
def set_report_style():
    plt.rcParams.update({
        "figure.figsize": (7.0, 4.5),
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "lines.linewidth": 1.8,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def clean_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, alpha=0.25)


# ============================================================
# Data loading
# ============================================================
def parse_bin_edges(bin_cols):
    edges_lr = []

    for col in bin_cols:
        m = re.search(r"_([0-9eE\.\+-]+)_to_([0-9eE\.\+-]+)$", col)
        if not m:
            raise RuntimeError(f"Could not parse bin edges from column name: {col}")

        edges_lr.append((float(m.group(1)), float(m.group(2))))

    left_edges = np.array([a for a, _ in edges_lr], dtype=float)
    right_edges = np.array([b for _, b in edges_lr], dtype=float)

    edges = np.concatenate([left_edges[:1], right_edges])
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = edges[1:] - edges[:-1]

    return edges, centers, widths


def load_histogram_csv(path):
    path = Path(path).resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Could not find histogram file: {path}")

    df = pd.read_csv(path)

    if "time" not in df.columns:
        raise RuntimeError(f"{path.name} does not contain a 'time' column.")

    bin_cols = [col for col in df.columns if col.startswith("bin[")]
    if not bin_cols:
        raise RuntimeError(f"{path.name} does not contain histogram bin columns.")

    edges, centers, widths = parse_bin_edges(bin_cols)
    counts = df[bin_cols].to_numpy(dtype=float)

    return {
        "path": path,
        "df": df,
        "bin_cols": bin_cols,
        "edges": edges,
        "centers": centers,
        "widths": widths,
        "counts": counts,
    }


def load_cases(base_dir, selected_cases):
    loaded = {}

    for name in selected_cases:
        case = CASES[name]
        path = Path(base_dir) / case["file"]

        loaded[name] = load_histogram_csv(path)
        loaded[name]["label"] = case["label"]
        loaded[name]["color"] = case["color"]

        print(f"Loaded {name}: {path}")

    return loaded


# ============================================================
# Plot helpers
# ============================================================
def time_ms(data):
    return data["df"]["time"].to_numpy(dtype=float) * TIME_SCALE


def radius_um(values):
    return np.asarray(values, dtype=float) * RADIUS_SCALE


def savefig(fig, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path)
    print(f"Saved: {path}")


# ============================================================
# Plot 1: active bubbles
# ============================================================
def plot_active_bubbles(loaded, out_dir):
    fig, ax = plt.subplots(figsize=(7.0, 4.0))

    for name, data in loaded.items():
        df = data["df"]
        if "nActive" not in df.columns:
            continue

        ax.plot(
            time_ms(data),
            df["nActive"].to_numpy(dtype=float),
            color=data["color"],
            label=data["label"],
        )

    ax.set_xlabel(TIME_LABEL)
    ax.set_ylabel(r"Number of active bubbles [-]")
    clean_axes(ax)
    ax.legend(frameon=False)

    savefig(fig, out_dir, f"{OUT_PREFIX}_active_bubbles.png")


# ============================================================
# Plot 2: radius statistics
# ============================================================
def plot_radius_stats(loaded, out_dir):
    fig, ax = plt.subplots(figsize=(7.0, 4.2))

    for name, data in loaded.items():
        df = data["df"]
        t = time_ms(data)
        color = data["color"]

        if "rMean" in df.columns:
            ax.plot(
                t,
                radius_um(df["rMean"]),
                color=color,
                label=rf"{data['label']} mean",
            )

        if "p10" in df.columns and "p90" in df.columns:
            ax.fill_between(
                t,
                radius_um(df["p10"]),
                radius_um(df["p90"]),
                color=color,
                alpha=0.18,
                linewidth=0,
                label=rf"{data['label']} p10--p90",
            )

        if "p50" in df.columns:
            ax.plot(
                t,
                radius_um(df["p50"]),
                color=color,
                linestyle="--",
                linewidth=1.4,
                label=rf"{data['label']} median",
            )

    ax.set_xlabel(TIME_LABEL)
    ax.set_ylabel(RADIUS_LABEL)
    clean_axes(ax)
    ax.legend(frameon=False, ncol=2)

    savefig(fig, out_dir, f"{OUT_PREFIX}_radius_stats.png")


# ============================================================
# Plot 3: one heatmap per case
# ============================================================
def plot_histogram_heatmaps(loaded, out_dir):
    n_cases = len(loaded)
    fig, axes = plt.subplots(
        1,
        n_cases,
        figsize=(4.5 * n_cases, 4.2),
        sharey=True,
    )

    if n_cases == 1:
        axes = [axes]

    vmax = max(np.log10(data["counts"].T + 1.0).max() for data in loaded.values())

    im = None
    for ax, (name, data) in zip(axes, loaded.items()):
        t = time_ms(data)
        edges_um = radius_um(data["edges"])
        z = np.log10(data["counts"].T + 1.0)

        im = ax.imshow(
            z,
            aspect="auto",
            origin="lower",
            extent=[t.min(), t.max(), edges_um[0], edges_um[-1]],
            vmin=0,
            vmax=vmax,
        )

        ax.set_title(data["label"])
        ax.set_xlabel(TIME_LABEL)
        ax.set_yscale("log")
        clean_axes(ax)

    axes[0].set_ylabel(RADIUS_LABEL)

    cbar = fig.colorbar(im, ax=axes, pad=0.02)
    cbar.set_label(r"$\log_{10}(N+1)$ [-]")

    savefig(fig, out_dir, f"{OUT_PREFIX}_histogram_heatmaps.png")


# ============================================================
# Plot 4: final-time histogram comparison
# ============================================================
def plot_final_histograms(loaded, out_dir, target_time=None):
    fig, ax = plt.subplots(figsize=(7.0, 4.2))

    for name, data in loaded.items():
        df = data["df"]
        t = df["time"].to_numpy(dtype=float)

        if target_time is None:
            idx = len(t) - 1
        else:
            idx = int(np.argmin(np.abs(t - target_time)))

        centers_um = radius_um(data["centers"])
        widths_um = radius_um(data["widths"])
        counts = data["counts"][idx]

        ax.step(
            centers_um,
            counts,
            where="mid",
            color=data["color"],
            label=rf"{data['label']}, $t={t[idx] * TIME_SCALE:.1f}$ ms",
        )

    ax.set_xscale("log")
    ax.set_xlabel(RADIUS_LABEL)
    ax.set_ylabel(r"Count [-]")
    clean_axes(ax)
    ax.legend(frameon=False)

    suffix = "final" if target_time is None else f"t_{target_time:g}s"
    savefig(fig, out_dir, f"{OUT_PREFIX}_histogram_{suffix}.png")


# ============================================================
# Plot 5: compact report figure
# ============================================================
def plot_compact_report_figure(loaded, out_dir):
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(7.2, 6.2),
        sharex=True,
        gridspec_kw={"height_ratios": [0.8, 1.0]},
    )

    ax_n = axes[0]
    ax_r = axes[1]

    for name, data in loaded.items():
        df = data["df"]
        t = time_ms(data)
        color = data["color"]

        if "nActive" in df.columns:
            ax_n.plot(
                t,
                df["nActive"].to_numpy(dtype=float),
                color=color,
                label=data["label"],
            )

        if "rMean" in df.columns:
            ax_r.plot(
                t,
                radius_um(df["rMean"]),
                color=color,
                label=rf"{data['label']} mean",
            )

        if "p10" in df.columns and "p90" in df.columns:
            ax_r.fill_between(
                t,
                radius_um(df["p10"]),
                radius_um(df["p90"]),
                color=color,
                alpha=0.18,
                linewidth=0,
            )

        if "p50" in df.columns:
            ax_r.plot(
                t,
                radius_um(df["p50"]),
                color=color,
                linestyle="--",
                linewidth=1.4,
            )

    ax_n.set_ylabel(r"Active bubbles [-]")
    ax_r.set_ylabel(RADIUS_LABEL)
    ax_r.set_xlabel(TIME_LABEL)

    for ax in axes:
        clean_axes(ax)

    ax_n.legend(frameon=False, ncol=3)

    savefig(fig, out_dir, f"{OUT_PREFIX}_compact.png")


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-dir",
        default=str(DEFAULT_BASE),
        help="Directory containing bubble_hist_*.csv files.",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["1G", "10G", "50G"],
        choices=list(CASES.keys()),
        help="Cases to plot.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(OUT_DIR),
        help="Output directory for figures.",
    )
    parser.add_argument(
        "--target-time",
        type=float,
        default=None,
        help="Optional target time [s] for single histogram comparison. Default: final time.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show plots interactively after saving.",
    )

    args = parser.parse_args()

    set_report_style()

    loaded = load_cases(args.base_dir, args.cases)
    out_dir = Path(args.out_dir)

    plot_active_bubbles(loaded, out_dir)
    plot_radius_stats(loaded, out_dir)
    plot_histogram_heatmaps(loaded, out_dir)
    plot_final_histograms(loaded, out_dir, target_time=args.target_time)
    plot_compact_report_figure(loaded, out_dir)

    if args.show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()