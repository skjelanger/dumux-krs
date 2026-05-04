import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.lines import Line2D

rho_w = 983.19
rho_g = 1.147

base_path = Path("../../build-cmake/appl/pnm-bubbles")

pore_csv = base_path / "pore_body_timeseries.csv"
event_csv = base_path / "bubble_pore_events.csv"

df = pd.read_csv(pore_csv)
events = pd.read_csv(event_csv)

df = df.sort_values(["poreDofIdx", "time"])
events = events.sort_values("time")

selected_pores = [0, 1, 2, 3]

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

# Pore column connectivity, bottom -> top
downstream_neighbor = {
    0: 1,
    1: 2,
    2: 3,
}

df = df[df["poreDofIdx"].isin(selected_pores)].copy()
df["wettingFlux"] = df["wettingFluxIn"] - df["wettingFluxOut"]
df["analyticalFlux"] = 0.0

# --- Analytical source contribution ---
# Bubble gas creation displaces liquid upward.
# Source pore: negative wetting flux, in - out < 0.
# Downstream pore: positive wetting flux, in - out > 0.
for idx, row in df.iterrows():
    pore = int(row["poreDofIdx"])

    if row["dt"] <= 0:
        continue

    bubble_volume_flux = row["bubbleInjectedGasMass"] / rho_g / row["dt"]  # [m³/s]

    df.loc[idx, "analyticalFlux"] -= bubble_volume_flux

    nbr = downstream_neighbor.get(pore)
    if nbr in selected_pores:
        mask = (df["step"] == row["step"]) & (df["poreDofIdx"] == nbr)
        df.loc[mask, "analyticalFlux"] += bubble_volume_flux

# --- Keep only relevant events ---
events = events[
    events["fromPore"].isin(selected_pores)
    | events["toPore"].isin(selected_pores)
].copy()

# --- Analytical bubble-movement contribution ---
# If bubble moves from A to B, water is displaced from B to A.
movement_events = events[
    events["event"].isin(["changed_pore", "changed_throat"])
].copy()

for _, ev in movement_events.iterrows():
    from_pore = ev["fromPore"]
    to_pore = ev["toPore"]

    if pd.isna(from_pore) or pd.isna(to_pore) or ev["dt"] <= 0:
        continue

    from_pore = int(from_pore)
    to_pore = int(to_pore)

    if from_pore == to_pore:
        continue

    bubble_volume_flux = ev["volume"] / ev["dt"]  # [m³/s]
    step = ev["step"]

    if from_pore in selected_pores:
        mask = (df["step"] == step) & (df["poreDofIdx"] == from_pore)
        df.loc[mask, "analyticalFlux"] += bubble_volume_flux

    if to_pore in selected_pores:
        mask = (df["step"] == step) & (df["poreDofIdx"] == to_pore)
        df.loc[mask, "analyticalFlux"] -= bubble_volume_flux

# --- Analytical bubble-exit contribution ---
# Bubble exits from pore A: water enters pore A from outside.
exit_events = events[events["event"] == "exited"].copy()

for _, ev in exit_events.iterrows():
    from_pore = ev["fromPore"]

    if pd.isna(from_pore) or ev["dt"] <= 0:
        continue

    from_pore = int(from_pore)
    bubble_volume_flux = ev["volume"] / ev["dt"]  # [m³/s]
    step = ev["step"]

    if from_pore in selected_pores:
        mask = (df["step"] == step) & (df["poreDofIdx"] == from_pore)
        df.loc[mask, "analyticalFlux"] += bubble_volume_flux

event_styles = {
    "created":        {"linestyle": "-",  "label": "Created"},
    "changed_pore":   {"linestyle": "--", "label": "Changed pore"},
    "changed_throat": {"linestyle": ":",  "label": "Changed throat"},
    "dissolved":      {"linestyle": "-.", "label": "Dissolved"},
    "exited":         {"linestyle": "-",  "label": "Exited"},
}

fig, axes = plt.subplots(
    4, 1,
    figsize=(11, 12),
    sharex=True,
)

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
            ax.plot(
                d["time"],
                d["wettingFlux"],
                marker="o",
                markersize=2,
                color=pore_colors[pore],
                linestyle="-",
                label=f"{pore_labels[pore]} CSV",
            )
            ax.plot(
                d["time"],
                d["analyticalFlux"],
                color=pore_colors[pore],
                linestyle="--",
                linewidth=1.5,
                label=f"{pore_labels[pore]} analytical",
            )
        else:
            ax.plot(
                d["time"],
                d[field],
                marker="o",
                markersize=2,
                color=pore_colors[pore],
                label=pore_labels[pore],
            )

    for _, ev in events.iterrows():
        style = event_styles.get(ev["event"], {"linestyle": "--", "label": ev["event"]})
        ax.axvline(
            ev["time"],
            linestyle=style["linestyle"],
            linewidth=0.9,
            alpha=0.35,
            color="black",
        )

    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Time [s]")
axes[-1].set_xlim(0, 0.02)

# --- Legend above plots ---
pore_handles = []
for pore in selected_pores:
    pore_handles.append(
        Line2D([0], [0],
               color=pore_colors[pore],
               linestyle="-",
               marker="o",
               markersize=3,
               linewidth=1.5,
               label=f"{pore_labels[pore]} CSV")
    )
    pore_handles.append(
        Line2D([0], [0],
               color=pore_colors[pore],
               linestyle="--",
               linewidth=1.5,
               label=f"{pore_labels[pore]} analytical")
    )

event_handles = [
    Line2D([0], [0],
           linestyle=style["linestyle"],
           linewidth=1.2,
           color="black",
           alpha=0.8,
           label=style["label"])
    for style in event_styles.values()
]

fig.legend(
    handles=pore_handles + event_handles,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.96),
    ncol=5,
    fontsize=8,
)

fig.subplots_adjust(top=0.9)
fig.suptitle("Pore-body diagnostics with CSV and analytical volumetric flux", fontsize=14)
plt.show()