import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.lines import Line2D

rho_w = 983.19
rho_g = 1.147

base_path = Path("../../build-cmake/appl/pnm-bubbles")

pore_csv = base_path / "pore_body_timeseries.csv"
event_csv = base_path / "bubble_pore_events.csv"

selected_pores = [0, 1, 2, 3]

events_to_plot = [
    "created",
    "changed_pore",
    "changed_throat",
    "merged",
    "dissolved",
    "exited",
]

xlim = (0.0, 0.01)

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

event_plot_styles = {
    "created":        {"color": "C5", "label": "Created"},
    "changed_pore":   {"color": "C3", "label": "Changed pore"},
    "changed_throat": {"color": "C7", "label": "Changed throat"},
    "dissolved":      {"color": "C8", "label": "Dissolved"},
    "exited":         {"color": "C9", "label": "Exited"},
}

downstream_neighbor = {
    0: 1,
    1: 2,
    2: 3,
}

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

# --- Analytical flux from source ---
bottom_pore = min(selected_pores)
top_pore = max(selected_pores)

for idx, row in df.iterrows():
    pore = int(row["poreDofIdx"])

    if row["dt"] <= 0:
        continue

    bubble_volume_flux = row["bubbleInjectedGasMass"] / rho_g / row["dt"]

    if bubble_volume_flux == 0.0:
        continue

    step = row["step"]

    # Source pore: liquid leaves the domain/pore-body upward
    if pore == bottom_pore:
        mask = (df["step"] == step) & (df["poreDofIdx"] == bottom_pore)
        df.loc[mask, "analyticalFlux"] -= bubble_volume_flux

    # Top pore: displaced liquid enters from below and exits domain/top boundary
    if top_pore in selected_pores:
        mask = (df["step"] == step) & (df["poreDofIdx"] == top_pore)
        df.loc[mask, "analyticalFlux"] += bubble_volume_flux

# --------------------------------------------
# --- Analytical flux from bubble movement ---
# --------------------------------------------
movement_events = events_all[events_all["event"].isin(["changed_pore"])]
for _, ev in movement_events.iterrows():
    if pd.isna(ev["fromPore"]) or pd.isna(ev["toPore"]) or ev["dt"] <= 0:
        continue

    from_pore = int(ev["fromPore"])
    to_pore = int(ev["toPore"])

    if from_pore == to_pore:
        continue

    bubble_volume_flux = ev["volume"] / ev["dt"]
    step = ev["step"]

    if from_pore in selected_pores:
        mask = (df["step"] == step) & (df["poreDofIdx"] == from_pore)
        df.loc[mask, "analyticalFlux"] += bubble_volume_flux

    if to_pore in selected_pores:
        mask = (df["step"] == step) & (df["poreDofIdx"] == to_pore)
        df.loc[mask, "analyticalFlux"] -= bubble_volume_flux

# --------------------------------
# --- Analytical volume from bubble movement ---
# --------------------------------
current_volume = {pore: 0.0 for pore in selected_pores}

for step in sorted(df["step"].unique()):
    step_rows = df[df["step"] == step]

    # Source/injected gas adds bubble volume to the pore
    for idx, row in step_rows.iterrows():
        pore = int(row["poreDofIdx"])
        if pore in current_volume:
            current_volume[pore] += row["bubbleInjectedGasMass"] / rho_g

    # Bubble motion moves existing volume between pores
    step_events = events_all[events_all["step"] == step]

    for _, ev in step_events.iterrows():
        event = ev["event"]

        if event in ["changed_pore"]:
            if pd.isna(ev["fromPore"]) or pd.isna(ev["toPore"]):
                continue

            from_pore = int(ev["fromPore"])
            to_pore = int(ev["toPore"])
            volume = ev["volume"]

            if from_pore in current_volume:
                current_volume[from_pore] -= volume
            if to_pore in current_volume:
                current_volume[to_pore] += volume

        elif event in ["dissolved", "exited"]:
            if pd.isna(ev["fromPore"]):
                continue

            from_pore = int(ev["fromPore"])
            volume = ev["volume"]

            if from_pore in current_volume:
                current_volume[from_pore] -= volume

        elif event == "merged":
            from_pore = int(ev["fromPore"])
            to_pore = int(ev["toPore"])
            volume = ev["volume"]

            if from_pore in current_volume:
                current_volume[from_pore] -= volume
            if to_pore in current_volume:
                current_volume[to_pore] += volume

    # Store analytical volume for this logged step
    for pore, volume in current_volume.items():
        mask = (df["step"] == step) & (df["poreDofIdx"] == pore)
        df.loc[mask, "analyticalBubbleVolume"] = volume

# --- Plot ---
fig, axes = plt.subplots(4, 1, figsize=(11, 12), sharex=True)

fields = [
    ("flux", "Wetting volumetric flux [m³/s]"),
    ("bubbleVolume", "Bubble volume [m³]"),
    ("bubbleCount", "Number of bubbles [-]"),
    ("pW", "Wetting pressure [Pa]"),
]

for ax, (field, ylabel) in zip(axes, fields):
    for pore in selected_pores:
        d = df[df["poreDofIdx"] == pore]

        if field == "flux":
            ax.plot(d["time"], d["wettingFlux"],
                    marker="d", markersize=5, linewidth=1.3,
                    color=pore_colors[pore], linestyle="none")
            ax.plot(d["time"], d["analyticalFlux"],
                    color=pore_colors[pore], linestyle="--", linewidth=1.7)

        elif field == "bubbleVolume":
            ax.plot(d["time"], d["bubbleVolume"],
                    marker="d", markersize=5, linewidth=1.3,
                    color=pore_colors[pore], linestyle="none")
            ax.plot(d["time"], d["analyticalBubbleVolume"],
                    color=pore_colors[pore], linestyle="--", linewidth=1.7)

        else:
            ax.plot(d["time"], d[field],
                    marker="o", markersize=2.2, linewidth=1.7,
                    color=pore_colors[pore])

    for _, ev in events.iterrows():
        style = event_plot_styles.get(ev["event"], {"color": "black"})
        ax.axvline(ev["time"], linestyle=":", linewidth=1.5,
                   alpha=0.75, color=style["color"])

    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[-1].set_xlabel("Time [s]")
axes[-1].set_xlim(*xlim)

pore_handles = []
for pore in selected_pores:
    pore_handles.append(Line2D([0], [0], color=pore_colors[pore],
                               linestyle="none", marker="d", markersize=5.5,
                               label=f"{pore_labels[pore]} CSV"))
    pore_handles.append(Line2D([0], [0], color=pore_colors[pore],
                               linestyle="--", linewidth=1.7,
                               label=f"{pore_labels[pore]} analytical"))

event_handles = [
    Line2D([0], [0], linestyle=":", linewidth=1.8,
           color=event_plot_styles[event]["color"], alpha=0.9,
           label=event_plot_styles[event]["label"])
    for event in events_to_plot
    if event in event_plot_styles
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

fig.suptitle(
    "Pore-body diagnostics with CSV and analytical volumetric flux",
    fontsize=14,
    y=0.90,
)

fig.subplots_adjust(top=0.84, hspace=0.15)
plt.show()