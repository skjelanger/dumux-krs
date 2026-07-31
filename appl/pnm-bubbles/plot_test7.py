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
pore_csv = base_path / "pore_body_timeseries.csv"
event_csv = base_path / "bubble_pore_events.csv"

selected_pores = [0, 1, 2, 3, 4, 5]

events_to_plot = [
    #"created",
    #"changed_pore",
    #"changed_throat",
    #"merged",
    "dissolved",
    "exited",
]

pore_styles = {
    0: {"label": "Pore 1", "color": "C0", "marker": "o", "markersize": 6},
    1: {"label": "Pore 2", "color": "C1", "marker": "s", "markersize": 5},
    2: {"label": "Pore 2a", "color": "C5", "marker": "<", "markersize": 4},
    3: {"label": "Pore 3", "color": "C2", "marker": "^", "markersize": 6},
    4: {"label": "Pore 3a", "color": "C6", "marker": ">", "markersize": 4},
    5: {"label": "Pore 4", "color": "C4", "marker": "v", "markersize": 6},
}

event_styles = {
    "created":        {"color": "k", "label": "Created bubble", "linestyle": ":",  "marker": "none", "alpha": 0.6},
    "changed_pore":   {"color": "k", "label": "Changed pore",   "linestyle": "-.", "marker": "none", "alpha": 0.6},
    "changed_throat": {"color": "k", "label": "Changed throat", "linestyle": "--", "marker": "none", "alpha": 0.6},
    "merged":         {"color": "k", "label": "Merged",         "linestyle": "-.", "marker": "none", "alpha": 0.2},
    "dissolved":      {"color": "k", "label": "Invaded",      "linestyle": "--", "marker": "none",    "alpha": 0.6},
    "exited":         {"color": "k", "label": "Exited",         "linestyle": ":",  "marker": "none", "alpha": 0.6},
}

bubble_styles = {
    0: {"label": "Bubble 1", "color": "C0", "marker": "<", "linestyle": "--"},
    1: {"label": "Bubble 2", "color": "C1", "marker": "^", "linestyle": "--"},
    2: {"label": "Bubble 3", "color": "C3", "marker": ">", "linestyle": "--"},
    3: {"label": "Bubble 4", "color": "C4", "marker": "v", "linestyle": "--"},
    4: {"label": "Bubble 5", "color": "C5", "marker": "d", "linestyle": "--"},
    5: {"label": "Bubble 6", "color": "C6", "marker": "s", "linestyle": "--"},
    6: {"label": "Bubble 7", "color": "C7", "marker": "+", "linestyle": "--"},
    7: {"label": "Bubble 8", "color": "C8", "marker": "x", "linestyle": "--"},
}

fields = [
    ("flux", "Non-wetting volumetric flux [m³/s]"),
    ("bubbleVolume", "Bubble volume [m³]"),
    #("velocity", "Bubble velocity [m/s]"),
]

# -----------------------------
# Helpers
# -----------------------------
def valid_pore(value):
    return not pd.isna(value)


def add_to_pore(df, step, pore, column, value):
    if pore not in selected_pores:
        return

    mask = (df["step"] == step) & (df["poreDofIdx"] == pore)
    df.loc[mask, column] += value


def event_volume_flux(ev):
    if "dt" not in ev or ev["dt"] <= 0:
        return None
    return ev["volume"] / ev["dt"]


def plot_events(ax, events):
    for _, ev in events.iterrows():
        style = event_styles.get(ev["event"])
        ax.axvline(
            ev["time"],
            linewidth=1.4,
            alpha=0.8,
            marker=style["marker"],
            linestyle=style["linestyle"],
            color=style["color"],
        )


# -----------------------------
# Load and prepare data
# -----------------------------
df = pd.read_csv(pore_csv)
events_all_raw = pd.read_csv(event_csv)

df = df.sort_values(["poreDofIdx", "time"])
events_all_raw = events_all_raw.sort_values("time")

# Keep all events for reconstruction
events_for_state = events_all_raw.copy()

# Filter only the plotted data/events
df = df[df["step"] > 1].copy()
events_all = events_all_raw[events_all_raw["step"] > 1].copy()

df = df[df["poreDofIdx"].isin(selected_pores)].copy()

events_all = events_all[
    events_all["fromPore"].isin(selected_pores)
    | events_all["toPore"].isin(selected_pores)
    | (events_all["event"] == "merged")
    | (events_all["event"] == "dissolved")
].copy()

events = events_all[events_all["event"].isin(events_to_plot)].copy()

plotted_event_types = [
    event for event in events_to_plot
    if event in set(events["event"])
]

df["wettingFlux"] = df["wettingFluxIn"] - df["wettingFluxOut"]

# Existing wetting flux
df["wettingFlux"] = df["wettingFluxIn"] - df["wettingFluxOut"]

# Continuum non-wetting flux from PNM [m³/s or kg/s depending on logger units]
# If your logged advectiveFlux is volumetric, use directly:
df["continuumNonWettingFlux"] = df["nonWettingFluxNet"]

# Bubble-tracker contribution [m³/s]
df["bubbleFlux"] = 0.0

# Total plotted non-wetting flux
df["nonWettingFlux"] = df["continuumNonWettingFlux"]


bottom_pore = min(selected_pores)
top_pore = max(selected_pores)

# -----------------------------
# Bubble/non-wetting flux: gas source
# -----------------------------
# for _, row in df.iterrows():
#     if row["dt"] <= 0:
#         continue

#     source_volume_flux = row["bubbleInjectedGasMass"] / rho_g / row["dt"]

#     if source_volume_flux == 0.0:
#         continue

#     pore = int(row["poreDofIdx"])
#     step = row["step"]

#     if pore == bottom_pore:
#         add_to_pore(df, step, bottom_pore, "bubbleFlux", source_volume_flux)
#         add_to_pore(df, step, bottom_pore, "nonWettingFlux", source_volume_flux)

# -----------------------------
# Bubble/non-wetting flux: bubble motion
# -----------------------------
movement_events = events_all[events_all["event"] == "changed_pore"]

for _, ev in movement_events.iterrows():
    if not valid_pore(ev["fromPore"]) or not valid_pore(ev["toPore"]):
        continue

    bubble_flux = event_volume_flux(ev)
    if bubble_flux is None:
        continue

    from_pore = int(ev["fromPore"])
    to_pore = int(ev["toPore"])

    if from_pore == to_pore:
        continue

    step = ev["step"]

    # Net pore sign convention: positive = entering pore, negative = leaving pore
    add_to_pore(df, step, from_pore, "bubbleFlux", -bubble_flux)
    add_to_pore(df, step, to_pore, "bubbleFlux", bubble_flux)

    # add_to_pore(df, step, from_pore, "nonWettingFlux", -bubble_flux)
    # add_to_pore(df, step, to_pore, "nonWettingFlux", bubble_flux)

# -----------------------------
# Analytical bubble volume
# -----------------------------
first_step = df["step"].min()

current_volume = {}
for pore in selected_pores:
    d0 = df[(df["step"] == first_step) & (df["poreDofIdx"] == pore)]
    current_volume[pore] = 0.0 if d0.empty else float(d0["bubbleVolume"].iloc[0])

plotted_steps = sorted(df["step"].unique())
skip_source_steps = set(plotted_steps[:1])

for step in plotted_steps:
    step_rows = df[df["step"] == step]
    step_events = events_all[events_all["step"] == step]

    if step not in skip_source_steps:
        for _, row in step_rows.iterrows():
            pore = int(row["poreDofIdx"])
            if pore in current_volume:
                added = row["bubbleInjectedGasMass"] / rho_g
                current_volume[pore] += added

    for _, ev in step_events.iterrows():
        event = ev["event"]

        if event == "changed_pore":
            if not valid_pore(ev["fromPore"]) or not valid_pore(ev["toPore"]):
                continue

            from_pore = int(ev["fromPore"])
            to_pore = int(ev["toPore"])
            volume = ev["volume"]

            if from_pore in current_volume:
                current_volume[from_pore] -= volume
            if to_pore in current_volume:
                current_volume[to_pore] += volume

        elif event in ["dissolved", "exited"]:
            if not valid_pore(ev["fromPore"]):
                continue

            from_pore = int(ev["fromPore"])
            volume = ev["volume"]

            if from_pore in current_volume:
                current_volume[from_pore] -= volume

        elif event == "merged":
            if not valid_pore(ev["fromPore"]) or not valid_pore(ev["toPore"]):
                continue

            from_pore = int(ev["fromPore"])
            to_pore = int(ev["toPore"])
            volume = ev["volume"]

            if from_pore in current_volume:
                current_volume[from_pore] -= volume
            if to_pore in current_volume:
                current_volume[to_pore] += volume

    for pore in current_volume:
        if abs(current_volume[pore]) < 1e-30:
            current_volume[pore] = 0.0

    for pore, volume in current_volume.items():
        mask = (df["step"] == step) & (df["poreDofIdx"] == pore)
        df.loc[mask, "analyticalBubbleVolume"] = volume

# -----------------------------
# Plot
# -----------------------------
fig, axes = plt.subplots(
    2, 1,
    figsize=(8, 5),
    sharex=True,
    gridspec_kw={"height_ratios": [1.0, 0.8]},
)

for ax, (field, ylabel) in zip(axes, fields):
    for pore in selected_pores:
        d = df[df["poreDofIdx"] == pore]
        style = pore_styles[pore]
        color = style["color"]
        marker = style["marker"]

        if field == "flux":
            ax.plot(
                d["time"],
                d["continuumNonWettingFlux"],
                marker=marker,
                markersize=style["markersize"],
                linestyle="none",
                color=color,
            )

            ax.plot(
                d["time"],
                d["nonWettingFlux"],
                linestyle="--",
                linewidth=1.7,
                color=color,
            )

        elif field == "bubbleVolume":
            ax.plot(
                d["time"],
                d["bubbleVolume"],
                marker=marker,
                markersize=style["markersize"],
                linestyle="none",
                color=color,
            )

            ax.plot(
                d["time"],
                d["analyticalBubbleVolume"],
                linestyle="--",
                linewidth=1.7,
                color=color,
            )

        elif field == "velocity":
            velocity_events = events_all_raw[
                (events_all_raw["step"] > 1)
                & events_all_raw["velocity"].notna()
            ].copy()

            for bubble_id, dv in velocity_events.groupby("bubbleId"):
                bubble_id = int(bubble_id)

                style = bubble_styles.get(
                    bubble_id,
                    {
                        "label": f"Bubble {bubble_id + 1}",
                        "color": f"C{bubble_id % 10}",
                        "marker": "o",
                        "linestyle": "--",
                    },
                )

                ax.plot(
                    dv["time"],
                    dv["velocity"],
                    marker=style["marker"],
                    markersize=6,
                    linestyle=style["linestyle"],
                    linewidth=1.7,
                    color=style["color"],
                    label=style["label"],
                )

            break

    plot_events(ax, events)
    ax.set_ylabel(ylabel)
    #ax.grid(True, alpha=0.25)


axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{1e3*x:.0f}"))

axes[-1].set_xlabel(r"Time [$\mathrm{ms}$]", fontsize=12)
axes[0].set_ylabel(r"Non-wetting flux [$\mathrm{m}^3/\mathrm{s}$]", fontsize=12)
axes[1].set_ylabel(r"Bubble volume [$\mathrm{m^3}$]", fontsize=12)

axes[-1].set_xlim(0, 0.034)
axes[0].set_ylim(-1e-8, 1e-8)
axes[1].set_ylim(0.0, 1.8e-12)

# axes[0].set_yticks([
#     0,
#     2e-14,
#     4e-14,
#     6e-14,
# ])

# cleanup spines
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", which="minor", labelsize=12)


# -----------------------------
# Handles
# -----------------------------
pore_handles = [
    Line2D(
        [0], [0],
        color=style["color"],
        linestyle="none",
        marker=style["marker"],
        markersize=6.5,
        label=style["label"],
    )
    for pore, style in pore_styles.items()
    if pore in selected_pores
]

tracker_handles = [
    Line2D(
        [0], [0],
        color=style["color"],
        linestyle="--",
        marker="none",
        linewidth=2.0,
        label=style["label"],
    )
    for pore, style in pore_styles.items()
    if pore in selected_pores
]

event_types = [
    Line2D(
        [0], [0],
        linestyle=event_styles[event]["linestyle"],
        marker=event_styles[event]["marker"],
        color=event_styles[event]["color"],
        alpha=0.9,
        label=event_styles[event]["label"],
    )
    for event in plotted_event_types
    if event in event_styles
]

bubble_handles = []

if "velocity_events" in locals() and not velocity_events.empty:
    for bubble_id in sorted(velocity_events["bubbleId"].dropna().unique()):
        bubble_id = int(bubble_id)

        style = bubble_styles.get(
            bubble_id,
            {
                "label": f"Bubble {bubble_id + 1}",
                "color": f"C{bubble_id % 10}",
                "marker": "o",
                "linestyle": "--",
            },
        )

        bubble_handles.append(
            Line2D(
                [0], [0],
                marker=style["marker"],
                linestyle=style["linestyle"],
                color=style["color"],
                linewidth=1.7,
                markersize=6,
                label=style["label"],
            )
        )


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

combined_legend= axes[0].legend(
    handles[::-1],
    labels[::-1],
    handler_map={tuple: HandlerTuple(ndivide=None)},
    #title="Pores",
    loc="upper right",
    bbox_to_anchor=(1.0, 1.1),
    fontsize=12,
    title_fontsize=12,
    handlelength=4.0,   # default ~2
)
axes[0].add_artist(combined_legend)

events_legend = axes[1].legend(
    handles=event_types,
    #title="Events",
    loc="upper right",
    bbox_to_anchor=(1.0, 1.1),
    ncol=1,
    fontsize=12,
    title_fontsize=12,
    handlelength=2,   # default ~2
)
axes[1].add_artist(events_legend)

plt.tight_layout()
plt.savefig("/mnt/c/Users/Kristoffer/Pictures/paper2/plot_test7.png", dpi=300)
plt.show()