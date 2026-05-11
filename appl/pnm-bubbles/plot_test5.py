import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.lines import Line2D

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
    "created",
    "changed_pore",
    "changed_throat",
    "merged",
    "dissolved",
    "exited",
]

pore_labels = {
    0: "Pore 1a",
    1: "Pore 2a",
    2: "Pore 1b",
    3: "Pore 2b",
    4: "Pore 3",
    5: "Pore 4",
}

pore_colors = {
    0: "C0",
    1: "C1",
    2: "C3",
    3: "C5",
    5: "C2",
    4: "C4",
}

pore_markers = {
    0: "o",
    1: "s",
    2: "^",
    3: "<",
    4: ">",
    5: "v",
}

event_styles = {
    "created":        {"color": "C5", "label": "Created"},
    "changed_pore":   {"color": "C3", "label": "Changed pore"},
    "changed_throat": {"color": "C7", "label": "Changed throat"},
    "merged":         {"color": "C6", "label": "Merged"},
    "dissolved":      {"color": "C8", "label": "Dissolved"},
    "exited":         {"color": "C9", "label": "Exited"},
}

fields = [
    ("flux", "Wetting volumetric flux [m³/s]"),
    ("bubbleVolume", "Bubble volume [m³]"),
    ("velocity", "Bubble velocity [m/s]"),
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
        style = event_styles.get(ev["event"], {"color": "black"})
        ax.axvline(
            ev["time"],
            linestyle=":",
            linewidth=1.8,
            alpha=0.9,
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
].copy()

events = events_all[events_all["event"].isin(events_to_plot)].copy()

plotted_event_types = [
    event for event in events_to_plot
    if event in set(events["event"])
]

df["wettingFlux"] = df["wettingFluxIn"] - df["wettingFluxOut"]
df["analyticalFlux"] = 0.0
df["analyticalBubbleVolume"] = 0.0

bottom_pore = min(selected_pores)
top_pore = max(selected_pores)

# -----------------------------
# Analytical flux: gas source
# -----------------------------
for _, row in df.iterrows():
    if row["dt"] <= 0:
        continue

    source_volume_flux = (
        (row["bubbleInjectedGasMass"] / rho_g) - (row["liquidMassSource"] / rho_w)
    ) / row["dt"]

    if source_volume_flux == 0.0:
        continue

    pore = int(row["poreDofIdx"])
    step = row["step"]

    if pore == bottom_pore:
        add_to_pore(df, step, bottom_pore, "analyticalFlux", -source_volume_flux)
        add_to_pore(df, step, top_pore, "analyticalFlux", source_volume_flux)

# -----------------------------
# Analytical flux: bubble motion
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

    # Bubble A -> B means water B -> A.
    add_to_pore(df, step, from_pore, "analyticalFlux", bubble_flux)
    add_to_pore(df, step, to_pore, "analyticalFlux", -bubble_flux)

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
    3, 1,
    figsize=(10, 7),
    sharex=True,
    gridspec_kw={"height_ratios": [1.0, 0.5, 0.5]},
)

for ax, (field, ylabel) in zip(axes, fields):
    for pore in selected_pores:
        d = df[df["poreDofIdx"] == pore]
        color = pore_colors[pore]
        marker = pore_markers[pore]

        if field == "flux":
            ax.plot(
                d["time"],
                d["wettingFlux"],
                marker=marker,
                markersize=5,
                linestyle="none",
                color=color,
            )

            ax.plot(
                d["time"],
                d["analyticalFlux"],
                linestyle="--",
                linewidth=1.7,
                color=color,
            )

        elif field == "bubbleVolume":
            ax.plot(
                d["time"],
                d["bubbleVolume"],
                marker=marker,
                markersize=5,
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

            bubble_markers = ["<", "^", ">", "v", "D", "P", "X"]

            for i, (bubble_id, dv) in enumerate(velocity_events.groupby("bubbleId")):
                ax.plot(
                    dv["time"],
                    dv["velocity"],
                    marker=bubble_markers[i % len(bubble_markers)],
                    markersize=6,
                    linestyle="--",
                    linewidth=1.7,
                    label=f"Bubble {int(bubble_id)}",
                )

            ax.legend(
                title="Bubbles",
                loc="upper left",
                fontsize=8,
                title_fontsize=9,
            )

            break

    plot_events(ax, events)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)

axes[-1].set_xlabel("Time [s]")
axes[-1].set_xlim(0, 0.055)

axes[0].set_ylim(-2.5e-10, 2.5e-10)
axes[1].set_ylim(0, 1.5e-13)
axes[2].set_ylim(0, 0.03)

# -----------------------------
# Legends
# -----------------------------
pore_handles = []
event_handles = []

for pore in selected_pores:
    color = pore_colors[pore]
    marker = pore_markers[pore]

    pore_handles.append(
        Line2D(
            [0], [0],
            color=color,
            linestyle="none",
            marker=marker,
            markersize=5.5,
            label=pore_labels[pore],
        )
    )

    event_handles.append(
        Line2D(
            [0], [0],
            color=color,
            linestyle="--",
            marker="none",
            linewidth=2.2,
            label=pore_labels[pore],
        )
    )

event_types = [
    Line2D(
        [0], [0],
        linestyle=":",
        linewidth=2.2,
        color=event_styles[event]["color"],
        alpha=0.9,
        label=event_styles[event]["label"],
    )
    for event in plotted_event_types
    if event in event_styles
]

pore_legend = axes[0].legend(
    handles=pore_handles,
    title="Pore-network",
    loc="upper left",
    bbox_to_anchor=(0.01, 0.99),
    ncol=1,
    fontsize=8,
    title_fontsize=9,
)

axes[0].add_artist(pore_legend)

event_legend = axes[0].legend(
    handles=event_handles,
    title="Bubble-network",
    loc="upper right",
    bbox_to_anchor=(0.99, 0.99),
    ncol=1,
    fontsize=8,
    title_fontsize=9,
)
axes[0].add_artist(event_legend)


events_legend = axes[0].legend(
    handles=event_types,
    title="Events",
    loc="lower right",
    bbox_to_anchor=(0.99, 0.01),
    ncol=1,
    fontsize=8,
    title_fontsize=9,
)
axes[0].add_artist(events_legend)


axes[0].set_title("Throat fluxes, occupied bubble volume, and bubble velocity")
plt.tight_layout()
plt.savefig("/mnt/c/Users/Kristoffer/Pictures/paper2/plot_test5.png", dpi=300)
plt.show()