import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, LogFormatterSciNotation

# -----------------------------
# Configuration
# -----------------------------
base_path = Path("../../build-cmake/appl/pnm-bubbles")

gas_exit_csv = base_path / "gas_exit_timeseries.csv"
hist_csv = base_path / "bubble_hist.csv"

# Rolling window for effective exit rates
window_steps = 20

# Optional axis limits
rate_ylim = None # e.g. (1e-14, 1e-8)
volume_ylim = None

styles = {
    "continuum": {
        "label": "Continuum gas",
        "color": "C0",
        "marker": "o",
        "linestyle": "-",
    },
    "bubble": {
        "label": "Bubble gas",
        "color": "C1",
        "marker": "s",
        "linestyle": "-",
    },
    "total": {
        "label": "Total gas",
        "color": "C3",
        "marker": "none",
        "linestyle": "--",
    },
    "volume": {
        "label": "Active bubble volume",
        "color": "C4",
        "linestyle": "-",
    },
}

# -----------------------------
# Helpers
# -----------------------------
def make_numeric(df):
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col])
        except (ValueError, TypeError):
            pass
    return df


def positive_only(s):
    return s.where(s > 0.0)


def rolling_rate(mass_step, dt, window):
    return (
        mass_step.rolling(window=window, min_periods=1).sum()
        / dt.rolling(window=window, min_periods=1).sum()
    )


def parse_bin_edges(bin_columns):
    parsed = []

    for col in bin_columns:
        idx_match = re.search(r"bin\[(\d+)\]", col)
        edge_match = re.match(r"bin\[\d+\]_(.+?)_to_(.+)", col)

        if idx_match is None or edge_match is None:
            continue

        idx = int(idx_match.group(1))
        lo = float(edge_match.group(1))
        hi = float(edge_match.group(2))

        parsed.append((idx, col, lo, hi))

    parsed.sort(key=lambda x: x[0])

    sorted_cols = [p[1] for p in parsed]
    lower_edges = [p[2] for p in parsed]
    upper_edges = [p[3] for p in parsed]

    if not sorted_cols:
        raise ValueError("No histogram bin columns could be parsed.")

    radius_edges = np.array(lower_edges + [upper_edges[-1]], dtype=float)
    return sorted_cols, radius_edges


def load_total_bubble_volume(hist_path):
    hist = pd.read_csv(hist_path)
    hist = hist.sort_values("time").copy()
    hist = make_numeric(hist)

    # Prefer an exact total-volume column if the logger provides one.
    volume_col_candidates = [
        "totalBubbleVolume",
        "totalVolume",
        "bubbleVolumeTotal",
        "activeBubbleVolume",
        "totalActiveBubbleVolume",
    ]

    volume_col = next((c for c in volume_col_candidates if c in hist.columns), None)

    if volume_col is not None:
        hist["totalBubbleVolume"] = hist[volume_col]
        return hist[["time", "totalBubbleVolume"]].copy()

    # Otherwise estimate total volume from histogram bins.
    # This assumes the bin edges are bubble radii in meters.
    bin_cols = [c for c in hist.columns if c.startswith("bin[")]
    bin_cols, radius_edges = parse_bin_edges(bin_cols)

    radius_centers = 0.5 * (radius_edges[:-1] + radius_edges[1:])
    bubble_volumes = (4.0 / 3.0) * np.pi * radius_centers**3

    counts = hist[bin_cols].to_numpy(dtype=float)
    hist["totalBubbleVolume"] = counts @ bubble_volumes

    return hist[["time", "totalBubbleVolume"]].copy()


# -----------------------------
# Load gas exit data
# -----------------------------
df = pd.read_csv(gas_exit_csv)
df = df.sort_values("time").copy()
df = make_numeric(df)

# Useful derived quantities
df["totalGasExitRateTop_check"] = (
    df["continuumGasExitRateTop"] + df["bubbleGasExitRateTop"]
)

df["totalGasExitMassStep_check"] = (
    df["continuumGasExitMassStep"] + df["bubbleGasExitMassStep"]
)

df["totalGasExitedTopMassCumulative_check"] = (
    df["continuumGasExitedTopMassCumulative"]
    + df["bubbleGasExitedTopMassCumulative"]
)

# Cumulative average rate
df["cumulativeAverageTotalGasExitRate"] = np.nan
mask = df["time"] > 0.0
df.loc[mask, "cumulativeAverageTotalGasExitRate"] = (
    df.loc[mask, "totalGasExitedTopMassCumulative"] / df.loc[mask, "time"]
)

# Windowed effective rates
df["continuumGasExitRateWindow"] = rolling_rate(
    df["continuumGasExitMassStep"],
    df["dt"],
    window_steps,
)

df["bubbleGasExitRateWindow"] = rolling_rate(
    df["bubbleGasExitMassStep"],
    df["dt"],
    window_steps,
)

df["totalGasExitRateWindow"] = rolling_rate(
    df["totalGasExitMassStep"],
    df["dt"],
    window_steps,
)

# -----------------------------
# Load bubble volume data
# -----------------------------
bubble_volume_df = load_total_bubble_volume(hist_csv)

# -----------------------------
# Plot
# -----------------------------
fig, axes = plt.subplots(
    2, 1,
    figsize=(9, 6),
    sharex=True,
    gridspec_kw={"height_ratios": [1.0, 0.8]},
)

# -----------------------------
# 1) Windowed gas exit rates
# -----------------------------
ax = axes[0]

ax.plot(
    df["time"],
    positive_only(df["continuumGasExitRateWindow"]),
    color=styles["continuum"]["color"],
    marker=styles["continuum"]["marker"],
    markersize=4.5,
    linestyle=styles["continuum"]["linestyle"],
    linewidth=1.4,
)

ax.plot(
    df["time"],
    positive_only(df["bubbleGasExitRateWindow"]),
    color=styles["bubble"]["color"],
    marker=styles["bubble"]["marker"],
    markersize=4.5,
    linestyle=styles["bubble"]["linestyle"],
    linewidth=1.4,
)

ax.plot(
    df["time"],
    positive_only(df["totalGasExitRateWindow"]),
    color=styles["total"]["color"],
    linestyle=styles["total"]["linestyle"],
    linewidth=2.0,
)

ax.set_ylabel(
    rf"Rolling average gas exit rate [$\mathrm{{kg}}/\mathrm{{s}}$]"
)

if rate_ylim is not None:
    ax.set_ylim(*rate_ylim)

# -----------------------------
# 2) Total active bubble volume
# -----------------------------
ax = axes[1]

ax.plot(
    bubble_volume_df["time"],
    bubble_volume_df["totalBubbleVolume"],
    color=styles["volume"]["color"],
    linestyle=styles["volume"]["linestyle"],
    linewidth=2.0,
)

ax.set_ylabel(r"Active bubble volume [$\mathrm{m^3}$]")
ax.set_xlabel(r"Time [$\mathrm{ms}$]")

if volume_ylim is not None:
    ax.set_ylim(*volume_ylim)

# -----------------------------
# Formatting
# -----------------------------
axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{1e3*x:.0f}"))

# Log formatting for first axis
axes[0].set_yscale("log")
axes[0].yaxis.set_major_locator(LogLocator(base=10.0))
axes[0].yaxis.set_major_formatter(LogFormatterSciNotation(base=10.0))

# Scientific notation only for the linear y-axes
axes[1].ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))

for i, ax in enumerate(axes):
    ax.spines[["top", "right"]].set_visible(False)

    # y=0 is invalid on log axes
    if i != 0:
        ax.axhline(0.0, color="0.75", linewidth=0.8, zorder=0)


axes[-1].set_xlim(0, 2.0)

# -----------------------------
# Legends
# -----------------------------
rate_handles = [
    Line2D(
        [0], [0],
        color=styles["continuum"]["color"],
        marker=styles["continuum"]["marker"],
        linestyle=styles["continuum"]["linestyle"],
        linewidth=1.7,
        markersize=5.5,
        label=styles["continuum"]["label"],
    ),
    Line2D(
        [0], [0],
        color=styles["bubble"]["color"],
        marker=styles["bubble"]["marker"],
        linestyle=styles["bubble"]["linestyle"],
        linewidth=1.7,
        markersize=5.5,
        label=styles["bubble"]["label"],
    ),
    Line2D(
        [0], [0],
        color=styles["total"]["color"],
        linestyle=styles["total"]["linestyle"],
        linewidth=2.0,
        label=styles["total"]["label"],
    ),
]

axes[0].legend(
    handles=rate_handles,
    loc="upper right",
    bbox_to_anchor=(1.0, 1.05),
    fontsize=10,
    handlelength=3.0,
)

axes[1].legend(
    handles=[
        Line2D(
            [0], [0],
            color=styles["volume"]["color"],
            linestyle=styles["volume"]["linestyle"],
            linewidth=2.0,
            label=styles["volume"]["label"],
        )
    ],
    loc="upper right",
    fontsize=10,
    handlelength=2.5,
)

run_text = (f"Rolling window length: {window_steps}")

axes[0].text(
    0.96,
    0.01,
    run_text,
    transform=axes[0].transAxes,
    fontsize=8.0,
    verticalalignment="bottom",
    horizontalalignment="right",
)

plt.tight_layout()
plt.savefig("/mnt/c/Users/Kristoffer/Pictures/paper2/gas_exit_timeseries.png", dpi=300, bbox_inches="tight")
plt.show()