#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Plot and validate continuous bubble injection for test 6."""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import FuncFormatter

TEST_DIR = Path(__file__).resolve().parent
APP_DIR = TEST_DIR.parent
REPO_ROOT = APP_DIR.parents[1]
base_path = REPO_ROOT / "build-cmake/appl/pnm-bubbles"

# -----------------------------
# Configuration
# -----------------------------
pore_csv = base_path / "pore_body_timeseries.csv"
event_csv = base_path / "bubble_pore_events.csv"

selected_pores = [0, 1, 2, 3]

events_to_plot = [
    "merged",
]

time_min = 0.0
time_max = 50e-3
rho_g = 1.156

pore_styles = {
    0: {"label": "Pore 1", "color": "C0", "marker": "o"},
    1: {"label": "Pore 2", "color": "C1", "marker": "s"},
    2: {"label": "Pore 3", "color": "C2", "marker": "^"},
    3: {"label": "Pore 4", "color": "C4", "marker": "v"},
}

event_styles = {
    "created":        {"color": "k", "label": "Created bubble", "linestyle": ":",  "marker": "none", "alpha": 0.6},
    "changed_pore":   {"color": "k", "label": "Changed pore",   "linestyle": "-.", "marker": "none", "alpha": 0.6},
    "changed_throat": {"color": "k", "label": "Changed throat", "linestyle": "--", "marker": "none", "alpha": 0.6},
    "merged":         {"color": "k", "label": "Merged",         "linestyle": "-.", "marker": "none", "alpha": 0.15},
    "dissolved":      {"color": "k", "label": "Dissolved",      "linestyle": "--", "marker": "d",    "alpha": 0.6},
    "exited":         {"color": "k", "label": "Exited",         "linestyle": ":",  "marker": "none", "alpha": 0.6},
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


def valid_pore(value):
    return not pd.isna(value)


def find_bubble_count_column(df):
    candidates = [
        "bubbleCount",
        "numBubbles",
        "nBubbles",
        "bubbleCountInPore",
        "bubblesInPore",
        "numBubblesInPore",
    ]

    for col in candidates:
        if col in df.columns:
            return col

    return None


def reconstruct_bubble_count_from_events(df, events_all):
    """
    Fallback if pore_body_timeseries.csv does not already contain
    a bubble-count column.

    This is approximate for merged events if the merge event does not contain
    enough information about the killed bubble.
    """
    df = df.copy()
    df["bubbleCount_reconstructed"] = 0

    current_pore_by_bubble = {}
    plotted_steps = sorted(df["step"].unique())

    for step in plotted_steps:
        step_events = events_all[events_all["step"] == step].sort_values("time")

        for _, ev in step_events.iterrows():
            event = ev["event"]
            bubble_id = ev.get("bubbleId", None)

            if pd.isna(bubble_id):
                continue

            bubble_id = int(bubble_id)

            if event == "created":
                if valid_pore(ev["fromPore"]):
                    current_pore_by_bubble[bubble_id] = int(ev["fromPore"])

            elif event == "changed_pore":
                if valid_pore(ev["toPore"]):
                    current_pore_by_bubble[bubble_id] = int(ev["toPore"])

            elif event in ["dissolved", "exited"]:
                current_pore_by_bubble.pop(bubble_id, None)

            elif event == "merged":
                if valid_pore(ev["toPore"]):
                    current_pore_by_bubble[bubble_id] = int(ev["toPore"])

        counts = {pore: 0 for pore in selected_pores}

        for pore in current_pore_by_bubble.values():
            if pore in counts:
                counts[pore] += 1

        for pore, count in counts.items():
            mask = (df["step"] == step) & (df["poreDofIdx"] == pore)
            df.loc[mask, "bubbleCount_reconstructed"] = count

    return df, "bubbleCount_reconstructed"


def reconstruct_bubble_volume(df, events_all):
    """Reconstruct total pore volume from injection and inter-pore transfers."""
    df = df.copy()
    df["analyticalBubbleVolume"] = 0.0
    current_volume = {pore: 0.0 for pore in selected_pores}

    for step in sorted(df["step"].unique()):
        step_rows = df[df["step"] == step]

        # bubbleInjectedGasMass is a gas mass and must be converted to volume.
        for _, row in step_rows.iterrows():
            pore = int(row["poreDofIdx"])
            current_volume[pore] += row["bubbleInjectedGasMass"] / rho_g

        step_events = events_all[events_all["step"] == step].sort_values("time")
        for _, event in step_events.iterrows():
            event_type = event["event"]
            volume = event["volume"]
            from_pore = event["fromPore"]
            to_pore = event["toPore"]

            if event_type == "changed_pore":
                if valid_pore(from_pore) and int(from_pore) in current_volume:
                    current_volume[int(from_pore)] -= volume
                if valid_pore(to_pore) and int(to_pore) in current_volume:
                    current_volume[int(to_pore)] += volume
            elif event_type in ["dissolved", "exited"]:
                if valid_pore(from_pore) and int(from_pore) in current_volume:
                    current_volume[int(from_pore)] -= volume

            # Created, growth, detached, and merged events do not modify the
            # total pore volume: source injection or a transfer already accounts
            # for their mass. Merged events conserve total volume by definition.

        for pore, volume in current_volume.items():
            mask = (df["step"] == step) & (df["poreDofIdx"] == pore)
            df.loc[mask, "analyticalBubbleVolume"] = volume

    return df


def plot_events(ax, events):
    for _, ev in events.iterrows():
        style = event_styles.get(
            ev["event"],
            {
                "color": "k",
                "linestyle": ":",
                "marker": "none",
                "alpha": 0.5,
            },
        )

        ax.axvline(
            ev["time"],
            linewidth=1.2,
            alpha=style.get("alpha", 0.5),
            linestyle=style.get("linestyle", ":"),
            color=style.get("color", "k"),
            zorder=0,
        )


# -----------------------------
# Load data
# -----------------------------
if not pore_csv.exists():
    raise FileNotFoundError(f"Missing pore CSV: {pore_csv}")

if not event_csv.exists():
    raise FileNotFoundError(f"Missing event CSV: {event_csv}")

df = pd.read_csv(pore_csv)
events_all_raw = pd.read_csv(event_csv)

df = make_numeric(df)
events_all_raw = make_numeric(events_all_raw)

df = df.sort_values(["poreDofIdx", "time"]).copy()
events_all_raw = events_all_raw.sort_values("time").copy()

df = df[df["step"] > 0].copy()
events_all = events_all_raw[events_all_raw["step"] > 0].copy()

df = df[df["poreDofIdx"].isin(selected_pores)].copy()

events_all = events_all[
    events_all["fromPore"].isin(selected_pores)
    | events_all["toPore"].isin(selected_pores)
    | events_all["event"].isin(events_to_plot)
].copy()

events = events_all[events_all["event"].isin(events_to_plot)].copy()

bubble_count_col = find_bubble_count_column(df)

if bubble_count_col is None:
    print(
        f"No bubble-count column found in {pore_csv.name}. "
        "Using event-based reconstruction. This may be approximate for merged events."
    )
    df, bubble_count_col = reconstruct_bubble_count_from_events(df, events_all)
else:
    print(f"Using bubble-count column: {bubble_count_col}")

required_cols = ["time", "step", "poreDofIdx", "bubbleVolume", bubble_count_col]
missing = [col for col in required_cols if col not in df.columns]

if missing:
    raise RuntimeError(f"Missing columns in pore CSV: {missing}")

if "bubbleInjectedGasMass" not in df.columns:
    raise RuntimeError("Missing bubbleInjectedGasMass required for volume reconstruction")

df = reconstruct_bubble_volume(df, events_all_raw)

volume_tol = 1e-25
volume_rows = df[
    (df["bubbleVolume"].abs() > volume_tol)
    | (df["analyticalBubbleVolume"].abs() > volume_tol)
].copy()
volume_rows["volumeError"] = (
    volume_rows["bubbleVolume"] - volume_rows["analyticalBubbleVolume"]
)
volume_rows["volumeErrorPercent"] = np.where(
    volume_rows["bubbleVolume"].abs() > volume_tol,
    100.0 * volume_rows["volumeError"].abs() / volume_rows["bubbleVolume"].abs(),
    np.nan,
)

print("\nBubble-volume deviation summary:")
print(
    "pore | step | time [ms] | volume [m^3] | "
    "model volume [m^3] | Δvolume [m^3] | Δvolume [%]"
)
print("-" * 125)
for _, row in volume_rows.iterrows():
    error_percent = row["volumeErrorPercent"]
    error_percent_str = "n/a" if pd.isna(error_percent) else f"{error_percent:8.3f}"
    print(
        f"{int(row['poreDofIdx']):>4} | {int(row['step']):>4} | "
        f"{row['time']*1e3:>8.3f} | {row['bubbleVolume']:>13.6e} | "
        f"{row['analyticalBubbleVolume']:>19.6e} | {row['volumeError']:>14.6e} | "
        f"{error_percent_str:>12}"
    )

largest_volume_deviation = None
if not volume_rows.empty:
    worst_volume_row = volume_rows.loc[volume_rows["volumeError"].abs().idxmax()]
    worst_percent = worst_volume_row["volumeErrorPercent"]
    worst_percent_str = "n/a" if pd.isna(worst_percent) else f"{worst_percent:.6e}%"
    largest_volume_deviation = (
        "Largest bubble-volume deviation: "
        f"|Δvolume|={abs(worst_volume_row['volumeError']):.6e} "
        f"({worst_percent_str}) at pore {int(worst_volume_row['poreDofIdx'])}, "
        f"step {int(worst_volume_row['step'])}, "
        f"time {worst_volume_row['time']*1e3:.3f} ms"
    )

# -----------------------------
# Plot
# -----------------------------
fig, axes = plt.subplots(
    2,
    1,
    figsize=(8, 5),
    sharex=True,
    gridspec_kw={"height_ratios": [1.0, 0.8]},
)

ax_count = axes[0]
ax_volume = axes[1]

for pore in selected_pores:
    d = df[df["poreDofIdx"] == pore].copy()
    style = pore_styles[pore]

    color = style["color"]
    marker = style["marker"]

    ax_count.plot(
        d["time"],
        d[bubble_count_col],
        marker=marker,
        markersize=6,
        linestyle="--",
        linewidth=1.7,
        color=color,
        label=style["label"],
    )

    ax_volume.plot(
        d["time"],
        d["bubbleVolume"],
        marker=marker,
        markersize=6,
        linestyle="--",
        linewidth=1.7,
        color=color,
        label=style["label"],
    )

    ax_volume.plot(
        d["time"],
        d["analyticalBubbleVolume"],
        linestyle=":",
        linewidth=1.7,
        color=color,
    )

plot_events(ax_count, events)
plot_events(ax_volume, events)

ax_count.set_ylabel("Number of bubbles [-]", fontsize=12)
ax_count.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:.0f}"))
ax_count.set_yticks([0, 1, 2, 3, 4])
ax_count.set_ylim(0, 4)

ax_volume.set_ylabel(r"Bubble volume [$\mathrm{m}^3$]", fontsize=12)
ax_volume.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{1e3*x:.0f}"))
ax_volume.set_xlabel(r"Time [$\mathrm{ms}$]", fontsize=12)
ax_volume.set_yticks([0, 2.5e-13, 5e-13, 7.5e-13, 10e-13])

ax_count.set_xlim(time_min, time_max)
ax_volume.set_xlim(time_min, 40e-3)

# cleanup spines
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", which="minor", labelsize=12)

# -----------------------------
# Legends
# -----------------------------
combined_handles = []

for pore, style in pore_styles.items():
    if pore not in selected_pores:
        continue

    marker_handle = Line2D(
        [0], [0],
        color=style["color"],
        marker=style["marker"],
        linestyle="none",
        markersize=6.5,
    )

    line_handle = Line2D(
        [0], [0],
        color=style["color"],
        linestyle="--",
        linewidth=2.0,
    )

    combined_handles.append(
        ((marker_handle, line_handle), style["label"])
    )

handles = [h for h, _ in combined_handles]
labels = [l for _, l in combined_handles]

combined_legend = axes[0].legend(
    handles[::-1],
    labels[::-1],
    handler_map={tuple: HandlerTuple(ndivide=None)},
    loc="upper right",
    bbox_to_anchor=(1.0, 1.1),
    fontsize=12,
    title_fontsize=12,
    handlelength=4.0,
)

axes[0].add_artist(combined_legend)

plotted_event_types = [
    event for event in events_to_plot
    if event in set(events["event"])
]

event_handles = [
    Line2D(
        [0], [0],
        linestyle=event_styles[event]["linestyle"],
        marker=event_styles[event]["marker"],
        color=event_styles[event]["color"],
        alpha=event_styles[event]["alpha"],
        linewidth=1.4,
        label=event_styles[event]["label"],
    )
    for event in plotted_event_types
    if event in event_styles
]

if event_handles:
    events_legend = axes[0].legend(
        handles=event_handles,
        loc="lower right",
        bbox_to_anchor=(1.0, 0.01),
        ncol=1,
        fontsize=12,
        title_fontsize=12,
        handlelength=2.0,
    )

plt.tight_layout()
plt.savefig("/mnt/c/Users/Kristoffer/Pictures/paper2/plot_test6.png", dpi=300, bbox_inches="tight")
if largest_volume_deviation is not None:
    print(largest_volume_deviation)
plt.show()
