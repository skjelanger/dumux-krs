import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

# -----------------------------
# Configuration
# -----------------------------
base_path = Path("../../build-cmake/appl/pnm-bubbles")
gas_exit_csv = base_path / "gas_exit_timeseries.csv"

save_path = "/mnt/c/Users/Kristoffer/Pictures/paper2/gas_exit_timeseries.png"

# Optional axis limits
xlim = None          # e.g. (0.0, 200e-3)
rate_ylim = None     # e.g. (0.0, 1e-10)
mass_ylim = None
cum_ylim = None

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
}

# -----------------------------
# Load and prepare data
# -----------------------------
df = pd.read_csv(gas_exit_csv)
df = df.sort_values("time").copy()

# Make sure numeric columns are numeric
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="ignore")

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

# Cumulative average rate: useful for seeing whether the outflow approaches a steady value
df["cumulativeAverageTotalGasExitRate"] = 0.0
mask = df["time"] > 0.0
df.loc[mask, "cumulativeAverageTotalGasExitRate"] = (
    df.loc[mask, "totalGasExitedTopMassCumulative"] / df.loc[mask, "time"]
)

# -----------------------------
# Plot
# -----------------------------
fig, axes = plt.subplots(
    3, 1,
    figsize=(9, 6),
    sharex=True,
    gridspec_kw={"height_ratios": [1.0, 0.8, 0.8]},
)

# -----------------------------
# 1) Instantaneous exit rates
# -----------------------------
ax = axes[0]

ax.plot(
    df["time"],
    df["continuumGasExitRateTop"],
    color=styles["continuum"]["color"],
    marker=styles["continuum"]["marker"],
    markersize=4.5,
    linestyle=styles["continuum"]["linestyle"],
    linewidth=1.4,
)

ax.plot(
    df["time"],
    df["bubbleGasExitRateTop"],
    color=styles["bubble"]["color"],
    marker=styles["bubble"]["marker"],
    markersize=4.5,
    linestyle=styles["bubble"]["linestyle"],
    linewidth=1.4,
)

ax.plot(
    df["time"],
    df["totalGasExitRateTop"],
    color=styles["total"]["color"],
    linestyle=styles["total"]["linestyle"],
    linewidth=2.0,
)

ax.set_ylabel(r"Gas exit rate [$\mathrm{kg}/\mathrm{s}$]")

if rate_ylim is not None:
    ax.set_ylim(*rate_ylim)

# -----------------------------
# 2) Cumulative exited mass
# -----------------------------
ax = axes[1]

ax.plot(
    df["time"],
    df["continuumGasExitedTopMassCumulative"],
    color=styles["continuum"]["color"],
    linestyle=styles["continuum"]["linestyle"],
    linewidth=1.7,
)

ax.plot(
    df["time"],
    df["bubbleGasExitedTopMassCumulative"],
    color=styles["bubble"]["color"],
    linestyle=styles["bubble"]["linestyle"],
    linewidth=1.7,
)

ax.plot(
    df["time"],
    df["totalGasExitedTopMassCumulative"],
    color=styles["total"]["color"],
    linestyle=styles["total"]["linestyle"],
    linewidth=2.0,
)

ax.set_ylabel(r"Cumulative exited [$\mathrm{kg}$]")

if cum_ylim is not None:
    ax.set_ylim(*cum_ylim)

# -----------------------------
# 3) Cumulative average total exit rate
# -----------------------------
ax = axes[2]

ax.plot(
    df["time"],
    df["cumulativeAverageTotalGasExitRate"],
    color=styles["total"]["color"],
    linestyle="-",
    linewidth=2.0,
)

ax.set_ylabel(r"Cumulative average [$\mathrm{kg}/\mathrm{s}$]")
ax.set_xlabel(r"Time [$\mathrm{ms}$]")

# -----------------------------
# Formatting
# -----------------------------
axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{1e3*x:.0f}"))

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0.0, color="0.75", linewidth=0.8, zorder=0)
    # ax.grid(True, alpha=0.25)

if xlim is not None:
    axes[-1].set_xlim(*xlim)

# Use scientific notation on y-axes
for ax in axes:
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))

# -----------------------------
# Legend
# -----------------------------
handles = [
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
    handles=handles,
    loc="upper right",
    bbox_to_anchor=(1.0, 1.05),
    fontsize=10,
    handlelength=3.0,
)

plt.tight_layout()
plt.savefig(save_path, dpi=300)
plt.show()