#!/usr/bin/env python3

import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import FuncFormatter

# -----------------------------
# Configuration
# -----------------------------
base_path = Path("../../build-cmake/appl/pnm-bubbles")

pore_csv = base_path / "pore_body_timeseries.csv"
event_csv = base_path / "bubble_pore_events.csv"

selected_pores = [0, 1, 2, 3]

events_to_plot = [
    "merged",
]

time_min = 0.0
time_max = 50e-3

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
plt.show()