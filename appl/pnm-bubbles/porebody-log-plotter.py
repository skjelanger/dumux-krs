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

selected_pores = [0, 1, 2, 3]
xlim = (0.0, 0.01)

events_to_plot = [
    "created",
    "changed_pore",
    "changed_throat",
    "merged",
    "dissolved",
    "exited",
]

pore_labels = {
    0: "Pore 1",
    1: "Pore 2",
    2: "Pore 3",
    3: "Pore 4",
}

pore_colors = {
    0: "C0",
    1: "C1",
    2: "C2",
    3: "C4",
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
    ("bubbleCount", "Number of bubbles [-]"),
    ("pW", "Wetting pressure [Pa]"),
]

# -----------------------------
# Helpers
# -----------------------------
def valid_pore(value):
    return not pd.isna(value)


def event_volume_flux(ev):
    if ev["dt"] <= 0:
        return None
    return ev["volume"] / ev["dt"]


def add_to_pore(df, step, pore, column, value):
    if pore not in selected_pores:
        return

    mask = (df["step"] == step) & (df["poreDofIdx"] == pore)
    df.loc[mask, column] += value


def plot_events(ax, events):
    for _, ev in events.iterrows():
        style = event_styles.get(ev["event"], {"color": "black"})
        ax.axvline(
            ev["time"],
            linestyle=":",
            linewidth=1.5,
            alpha=0.75,
            color=style["color"],
        )


# -----------------------------
# Load and prepare data
# -----------------------------
df = pd.read_csv(pore_csv)
events_all = pd.read_csv(event_csv)

df = df.sort_values(["poreDofIdx", "time"])
events_all = events_all.sort_values("time")

df = df[df["poreDofIdx"].isin(selected_pores)].copy()

events_all = events_all[
    events_all["fromPore"].isin(selected_pores)
    | events_all["toPore"].isin(selected_pores)
].copy()

events = events_all[events_all["event"].isin(events_to_plot)].copy()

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

    bubble_volume_flux = row["bubbleInjectedGasMass"] / rho_g / row["dt"]
    if bubble_volume_flux == 0.0:
        continue

    pore = int(row["poreDofIdx"])
    step = row["step"]

    if pore == bottom_pore:
        add_to_pore(df, step, bottom_pore, "analyticalFlux", -bubble_volume_flux)
        add_to_pore(df, step, top_pore, "analyticalFlux", bubble_volume_flux)

# -----------------------------
# Analytical flux: bubble motion
# -----------------------------
movement_events = events_all[events_all["event"] == "changed_pore"]

for _, ev in movement_events.iterrows():
    if not valid_pore(ev["fromPore"]) or not valid_pore(ev["toPore"]):
        continue

    bubble_volume_flux = event_volume_flux(ev)
    if bubble_volume_flux is None:
        continue

    from_pore = int(ev["fromPore"])
    to_pore = int(ev["toPore"])

    if from_pore == to_pore:
        continue

    step = ev["step"]

    # Bubble A -> B means water B -> A
    add_to_pore(df, step, from_pore, "analyticalFlux", bubble_volume_flux)
    add_to_pore(df, step, to_pore, "analyticalFlux", -bubble_volume_flux)

# -----------------------------
# Analytical bubble volume
# -----------------------------
current_volume = {pore: 0.0 for pore in selected_pores}

for step in sorted(df["step"].unique()):
    step_rows = df[df["step"] == step]
    step_events = events_all[events_all["step"] == step]

    for _, row in step_rows.iterrows():
        pore = int(row["poreDofIdx"])
        current_volume[pore] += row["bubbleInjectedGasMass"] / rho_g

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

    for pore, volume in current_volume.items():
        mask = (df["step"] == step) & (df["poreDofIdx"] == pore)
        df.loc[mask, "analyticalBubbleVolume"] = volume

# -----------------------------
# Plot
# -----------------------------
fig, axes = plt.subplots(4, 1, figsize=(11, 12), sharex=True)

for ax, (field, ylabel) in zip(axes, fields):
    for pore in selected_pores:
        d = df[df["poreDofIdx"] == pore]
        color = pore_colors[pore]

        if field == "flux":
            ax.plot(
                d["time"], d["wettingFlux"],
                marker="d",
                markersize=5,
                linestyle="none",
                color=color,
            )
            ax.plot(
                d["time"], d["analyticalFlux"],
                linestyle="--",
                linewidth=1.7,
                color=color,
            )

        elif field == "bubbleVolume":
            ax.plot(
                d["time"], d["bubbleVolume"],
                marker="d",
                markersize=5,
                linestyle="none",
                color=color,
            )
            ax.plot(
                d["time"], d["analyticalBubbleVolume"],
                linestyle="--",
                linewidth=1.7,
                color=color,
            )

        else:
            ax.plot(
                d["time"], d[field],
                marker="o",
                markersize=2.2,
                linewidth=1.7,
                color=color,
            )

    plot_events(ax, events)

    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[-1].set_xlabel("Time [s]")
axes[-1].set_xlim(*xlim)

# -----------------------------
# Legends
# -----------------------------
pore_handles = []
for pore in selected_pores:
    color = pore_colors[pore]

    pore_handles.append(
        Line2D(
            [0], [0],
            color=color,
            linestyle="none",
            marker="d",
            markersize=5.5,
            label=f"{pore_labels[pore]} CSV",
        )
    )
    pore_handles.append(
        Line2D(
            [0], [0],
            color=color,
            linestyle="--",
            linewidth=1.7,
            label=f"{pore_labels[pore]} analytical",
        )
    )

event_handles = [
    Line2D(
        [0], [0],
        linestyle=":",
        linewidth=1.8,
        color=event_styles[event]["color"],
        alpha=0.9,
        label=event_styles[event]["label"],
    )
    for event in events_to_plot
    if event in event_styles
]

pore_legend = fig.legend(
    handles=pore_handles,
    title="Pore values",
    loc="upper center",
    bbox_to_anchor=(0.32, 0.965),
    ncol=4,
    fontsize=8,
    title_fontsize=9,
    frameon=False,
)

event_legend = fig.legend(
    handles=event_handles,
    title="Bubble events",
    loc="upper center",
    bbox_to_anchor=(0.82, 0.965),
    ncol=3,
    fontsize=8,
    title_fontsize=9,
    frameon=False,
)

fig.add_artist(pore_legend)
fig.add_artist(event_legend)

ax.set_title(f"Throat fluxes and occupied bubble volume")

fig.subplots_adjust(top=0.84, hspace=0.15)
plt.show()