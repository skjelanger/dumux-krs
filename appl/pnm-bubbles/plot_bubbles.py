import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from matplotlib.colors import LogNorm

# -----------------------------
# Configuration
# -----------------------------
base_path = Path("../../build-cmake/appl/pnm-bubbles")
hist_csv = base_path / "bubble_hist.csv"

save_path = "/mnt/c/Users/Kristoffer/Pictures/paper2/bubble_hist_timeseries.png"

use_log_color = False
show_quantiles = True

xlim_ms = None       # e.g. (0, 2000)
radius_ylim_um = None  # e.g. (1, 60)

# -----------------------------
# Helpers
# -----------------------------
def compute_edges_from_centers(x):
    x = np.asarray(x, dtype=float)

    if len(x) == 1:
        return np.array([x[0] - 0.5, x[0] + 0.5])

    mids = 0.5 * (x[:-1] + x[1:])

    edges = np.empty(len(x) + 1, dtype=float)
    edges[1:-1] = mids
    edges[0] = x[0] - (mids[0] - x[0])
    edges[-1] = x[-1] + (x[-1] - mids[-1])

    return edges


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


# -----------------------------
# Load data
# -----------------------------
df = pd.read_csv(hist_csv)
df = df.sort_values("time").reset_index(drop=True)

bin_cols = [c for c in df.columns if c.startswith("bin[")]
bin_cols, radius_edges = parse_bin_edges(bin_cols)

# Use milliseconds everywhere on x-axis
df["time_ms"] = 1e3 * df["time"]
time_ms = df["time_ms"].to_numpy()
time_edges_ms = compute_edges_from_centers(time_ms)

radius_edges_um = 1e6 * radius_edges

# counts shape must be (nBins, nTimes)
counts = df[bin_cols].to_numpy(dtype=float).T

# -----------------------------
# Plot
# -----------------------------
fig, axes = plt.subplots(
    2, 1,
    figsize=(9, 6.4),
    sharex=True,
    gridspec_kw={"height_ratios": [0.9, 1.4]},
)

# -----------------------------
# 1) Number of active bubbles
# -----------------------------
ax = axes[0]

ax.plot(
    df["time_ms"],
    df["nActive"],
    color="C0",
    linestyle="-",
    marker="none",
    markersize=4.5,
    linewidth=1.7,
)

ax.set_ylabel("Active bubbles [-]")
ax.spines[["top", "right"]].set_visible(False)

# -----------------------------
# 2) Radius distribution heatmap
# -----------------------------
ax = axes[1]

counts_masked = np.ma.masked_where(counts <= 0, counts)

if use_log_color and np.nanmax(counts) > 1:
    mesh = ax.pcolormesh(
        time_edges_ms,
        radius_edges_um,
        counts_masked,
        shading="auto",
        cmap="viridis",
        norm=LogNorm(vmin=1, vmax=np.nanmax(counts)),
    )
else:
    mesh = ax.pcolormesh(
        time_edges_ms,
        radius_edges_um,
        counts,
        shading="auto",
        cmap="viridis",
    )

ax.set_yscale("log")
ax.set_ylabel(r"Bubble radius [$\mu$m]")
ax.set_xlabel(r"Time [$\mathrm{ms}$]")
ax.spines[["top", "right"]].set_visible(False)

# -----------------------------
# Quantile overlays
# -----------------------------
quantile_handles = []

if show_quantiles and {"p10", "p50", "p90"}.issubset(df.columns):
    ax.plot(
        df["time_ms"],
        1e6 * df["p10"],
        linestyle="--",
        linewidth=1.4,
        color="white",
        alpha=0.95,
    )

    ax.plot(
        df["time_ms"],
        1e6 * df["p50"],
        linestyle="-",
        linewidth=2.0,
        color="white",
        alpha=0.95,
    )

    ax.plot(
        df["time_ms"],
        1e6 * df["p90"],
        linestyle="--",
        linewidth=1.4,
        color="white",
        alpha=0.95,
    )

    quantile_handles = [
        Line2D([0], [0], color="white", linestyle="-", linewidth=2.0, label="p50"),
        Line2D([0], [0], color="white", linestyle="--", linewidth=1.5, label="p10 / p90"),
    ]

# -----------------------------
# Colorbar
# -----------------------------
cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
cbar.set_label("Bubble count per radius bin [-]")

# -----------------------------
# Formatting
# -----------------------------
axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:.0f}"))

if xlim_ms is not None:
    axes[-1].set_xlim(*xlim_ms)

if radius_ylim_um is not None:
    axes[1].set_ylim(*radius_ylim_um)

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)

axes[0].legend(
    handles=[
        Line2D(
            [0], [0],
            color="C0",
            linestyle="-",
            marker="o",
            markersize=5,
            linewidth=1.7,
            label="Active bubbles",
        )
    ],
    loc="upper right",
    fontsize=10,
    handlelength=2.5,
)

if quantile_handles:
    axes[1].legend(
        handles=quantile_handles,
        loc="upper right",
        fontsize=10,
        handlelength=2.5,
    )

plt.tight_layout()
plt.savefig(save_path, dpi=300, bbox_inches="tight")
plt.show()