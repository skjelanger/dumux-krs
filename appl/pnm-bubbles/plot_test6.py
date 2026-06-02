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
rho_g = 1.156
rho_w = 983.19

base_path = Path("../../build-cmake/appl/pnm-bubbles")

cases = {
    "1G": {
        "label": r"$1g$",
        "pore_csv": base_path / "pore_body_timeseries_test6_1G.csv",
        "event_csv": base_path / "bubble_pore_events_test6_1G.csv",
    },
    # "10G": {
    #     "label": r"$10g$",
    #     "pore_csv": base_path / "pore_body_timeseries_test6_10G.csv",
    #     "event_csv": base_path / "bubble_pore_events_test6_10G.csv",
    # },
    # "50G": {
    #     "label": r"$50g$",
    #     "pore_csv": base_path / "pore_body_timeseries_test6_50G.csv",
    #     "event_csv": base_path / "bubble_pore_events_test6_50G.csv",
    # },
}

selected_pores = [0, 1, 2, 3]

events_to_plot = [
    "merged",
]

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
    "merged":         {"color": "k", "label": "Merged",         "linestyle": "-.", "marker": "none", "alpha": 0.2},
    "dissolved":      {"color": "k", "label": "Dissolved",      "linestyle": "--", "marker": "d",    "alpha": 0.6},
    "exited":         {"color": "k", "label": "Exited",         "linestyle": ":",  "marker": "none", "alpha": 0.6},
}

time_min = 0.0
time_max = 50e-3

# -----------------------------
# Helpers
# -----------------------------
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
    Fallback if the pore-body timeseries file does not already contain
    a bubble-count column.

    This works well for created / changed_pore / dissolved / exited events.
    For merged events, it is only exact if the merge event has usable
    fromPore / toPore information. In your current C++ merged-event logger,
    merged often has invalid pores, so preferably write bubbleCount directly
    to pore_body_timeseries.csv.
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
                # Exact count update requires knowing the killed bubble id.
                # If merged has valid from/to pores, we at least keep the survivor
                # at the reported destination pore.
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


def load_case(case_name, case):
    pore_csv = case["pore_csv"]
    event_csv = case["event_csv"]

    if not pore_csv.exists():
        raise FileNotFoundError(f"Missing pore CSV for {case_name}: {pore_csv}")

    if not event_csv.exists():
        raise FileNotFoundError(f"Missing event CSV for {case_name}: {event_csv}")

    df = pd.read_csv(pore_csv)
    events_all_raw = pd.read_csv(event_csv)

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
            f"[{case_name}] No bubble-count column found in {pore_csv.name}. "
            "Using event-based reconstruction. This may be approximate for merged events."
        )
        df, bubble_count_col = reconstruct_bubble_count_from_events(df, events_all)
    else:
        print(f"[{case_name}] Using bubble-count column: {bubble_count_col}")

    required_cols = ["time", "step", "poreDofIdx", "bubbleVolume", bubble_count_col]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise RuntimeError(f"{case_name}: missing columns in pore CSV: {missing}")

    return df, events, bubble_count_col


def plot_events(ax, events):
    for _, ev in events.iterrows():
        style = event_styles.get(ev["event"], {"color": "black", "linestyle": ":", "marker": "none", "alpha": 0.5})
        ax.axvline(
            ev["time"],
            linewidth=1.2,
            alpha=style.get("alpha", 0.5),
            marker=style.get("marker", "none"),
            linestyle=style.get("linestyle", ":"),
            color=style.get("color", "k"),
        )


# -----------------------------
# Load all cases
# -----------------------------
loaded = {}

for case_name, case in cases.items():
    df, events, bubble_count_col = load_case(case_name, case)
    loaded[case_name] = {
        "df": df,
        "events": events,
        "bubble_count_col": bubble_count_col,
    }

# -----------------------------
# Plot
# -----------------------------
fig, axes = plt.subplots(
    2,
    len(cases),
    figsize=(9, 6),
    sharex=True,
    sharey="row",
    gridspec_kw={"height_ratios": [1.0, 0.8]},
)

if len(cases) == 1:
    axes = axes.reshape(2, 1)

for col_idx, (case_name, case) in enumerate(cases.items()):
    df = loaded[case_name]["df"]
    events = loaded[case_name]["events"]
    bubble_count_col = loaded[case_name]["bubble_count_col"]

    ax_count = axes[0, col_idx]
    ax_volume = axes[1, col_idx]

    for pore in selected_pores:
        d = df[df["poreDofIdx"] == pore].copy()
        style = pore_styles[pore]

        ax_count.plot(
            d["time"],
            d[bubble_count_col],
            marker=style["marker"],
            markersize=4.5,
            linestyle="-",
            linewidth=1.4,
            color=style["color"],
            label=style["label"],
        )

        ax_volume.plot(
            d["time"],
            d["bubbleVolume"],
            marker=style["marker"],
            markersize=4.5,
            linestyle="-",
            linewidth=1.4,
            color=style["color"],
            label=style["label"],
        )

    plot_events(ax_count, events)
    plot_events(ax_volume, events)

    #ax_count.set_title(case["label"])
    ax_count.set_ylabel("Number of bubbles [-]" if col_idx == 0 else "")
    ax_count.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:.0f}"))
    ax_count.set_yticks([0, 1, 2,])
    ax_volume.set_ylabel(r"Bubble volume [$\mathrm{m}^3$]" if col_idx == 0 else "")

    #ax_count.grid(True, alpha=0.25)
    #ax_volume.grid(True, alpha=0.25)

    ax_volume.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{1e3*x:.0f}"))
    ax_volume.set_xlabel(r"Time [$\mathrm{ms}$]")

    ax_count.set_xlim(time_min, time_max)
    ax_volume.set_xlim(time_min, time_max)

# cleanup spines
for ax in axes.ravel():
    ax.spines[["top", "right"]].set_visible(False)

# -----------------------------
# Legends
# -----------------------------
pore_handles = [
    Line2D(
        [0], [0],
        color=style["color"],
        linestyle="-",
        marker=style["marker"],
        markersize=6.5,
        linewidth=1.8,
        label=style["label"],
    )
    for pore, style in pore_styles.items()
    if pore in selected_pores
]

plotted_event_types = []
for case_name in cases:
    events = loaded[case_name]["events"]
    for event in events_to_plot:
        if event in set(events["event"]):
            plotted_event_types.append(event)

plotted_event_types = list(dict.fromkeys(plotted_event_types))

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

pore_legend = axes[0, -1].legend(
    handles=pore_handles,
    loc="upper right",
    bbox_to_anchor=(1.0, 0.98),
    fontsize=9,
    handlelength=2.5,
)

axes[0, -1].add_artist(pore_legend)

if event_handles:
    event_legend = axes[1, -1].legend(
        handles=event_handles,
        loc="upper right",
        bbox_to_anchor=(1.0, 0.98),
        fontsize=9,
        handlelength=2.5,
    )
    axes[1, -1].add_artist(event_legend)

plt.tight_layout()
plt.savefig("/mnt/c/Users/Kristoffer/Pictures/paper2/plot_test6.png", dpi=300)
plt.show()