import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import FuncFormatter
import math

# -----------------------------
# Configuration
# -----------------------------
rho_g = 1.156
rho_w = 983.19

# -----------------------------
# Throat properties
# -----------------------------
mu_w = 4.656e-4
r_t = 70e-6
L_t = 100e-6
A_t = (2.0 * r_t) * (2.0 * r_t)
gij = (0.5623 / 16.0) * (A_t * A_t / (mu_w * L_t))

selected_pores = [0, 1, 2, 3]

base_path = Path("../../build-cmake/appl/pnm-bubbles")
pore_csv = base_path / "pore_body_timeseries.csv"
event_csv = base_path / "bubble_pore_events.csv"

events_to_plot = [
    "detached",
    #"changed_pore",
    "changed_throat",
    "merged",
    "dissolved",
    "exited",
    #"moving",
]

pore_styles = {
    0: {"label": "Pore 1", "color": "C0", "marker": "o"},
    1: {"label": "Pore 2", "color": "C1", "marker": "s"},
    2: {"label": "Pore 3", "color": "C2", "marker": "^"},
    3: {"label": "Pore 4", "color": "C4", "marker": "v"},
}

event_styles = {
    "detached":        {"color": "k", "label": "Detached", "linestyle": "-", "marker": "none"},
    "changed_pore":   {"color": "k", "label": "Changed pore", "linestyle": "-.", "marker": "none"},
    "changed_throat": {"color": "k", "label": "Changed throat", "linestyle": "--", "marker": "none"},
    #"merged":         {"color": "k", "label": "Merged", "linestyle": "-.", "marker": ">"},
    #"dissolved":      {"color": "k", "label": "Dissolved", "linestyle": "--", "marker": "d"},
    "exited":         {"color": "k", "label": "Exited", "linestyle": ":", "marker": "none"},
    "moving":         {"color": "k", "label": "Moving", "linestyle": ":", "marker": "none"},
}

bubble_styles = {
    0: {"color": "dimgrey", "linestyle": "none", "marker": "o"},
    1: {"color": "dimgrey", "linestyle": "none", "marker": "s"},
    2: {"color": "dimgrey", "linestyle": "none", "marker": "^"},
    3: {"color": "dimgrey", "linestyle": "none", "marker": "<"},
    4: {"color": "dimgrey", "linestyle": "none", "marker": "d"},
}

fields = [
    ("flux", "Wetting flux [m³/s]"),
    #("bubbleVolume", "Bubble volume [m³]"),
    ("pressure", "Pore pressure [Pa]"),
    #("velocity", "Bubble velocity [m/s]"),
]


import numpy as np

def bubble_length(bubble_radius, throat_radius):
    if bubble_radius <= 0.0 or throat_radius <= 0.0:
        return 0.0

    if bubble_radius < throat_radius * 0.99:
        return 2.0 * bubble_radius

    x = bubble_radius / throat_radius
    factor = 1.72997102 - 2.9692941*x + 2.24028309*x*x
    return 2.0 * factor * throat_radius


def bubble_curvature_radius(bubble_radius, throat_radius):
    if bubble_radius <= 0.0 or throat_radius <= 0.0:
        return 0.0

    if bubble_radius < throat_radius * 0.99:
        return bubble_radius

    Lb = bubble_length(bubble_radius, throat_radius)
    LbRt = 0.5 * Lb / throat_radius

    factor = 0.4718388 * LbRt**(-3.48675645) + 0.49909267
    return factor * throat_radius

USE_NO_SLIP = True  # True = no slip, False = free slip
XCUT = 0.99
def conductance_ratio(bubble_radius, throat_radius, throat_length, no_slip=None):
    if no_slip is None:
        no_slip = USE_NO_SLIP
    if bubble_radius <= 0.0 or throat_radius <= 0.0 or throat_length <= 0.0:
        return 1.0

    Lb = bubble_length(bubble_radius, throat_radius)
    Rc = bubble_curvature_radius(bubble_radius, throat_radius)
    if Rc <= 0.0 or Lb <= 0.0:
        return 1.0

    x = 0.5*Lb/throat_radius
    xxc = x/XCUT

    if no_slip:
        y_cut, delta_y, p_low = 0.24466195, 0.33900457, 9.5200908
        B, n_high = 241.461, 0.31676054
        if x < XCUT:
            normalized_conductance = y_cut + delta_y*(1.0 - xxc**p_low)
        else:
            base = 1.0 + B*(xxc - 1.0)
            if base <= 0.0:
                return 1.0
            normalized_conductance = y_cut/base**n_high
        aspect_scale = (throat_radius/throat_length)**(-1.0/3.0)
        result = aspect_scale*normalized_conductance
    else:
        y_cut, delta_y, p_low = 0.4461962, 0.16240896, 35.903491
        B, n_high = 17.757112, 0.53133349
        if x < XCUT:
            normalized_conductance = y_cut + delta_y*(1.0 - xxc**p_low)
        else:
            base = 1.0 + B*(xxc - 1.0)
            if base <= 0.0:
                return 1.0
            normalized_conductance = y_cut/base**n_high
        curvature_scale = (Rc/(0.5*Lb))**(-1.0)
        aspect_scale = (throat_radius/throat_length)**(-1.0/3.0)
        result = curvature_scale*aspect_scale*normalized_conductance

    if not math.isfinite(result) or result <= 0.0:
        return 1.0
    return result

def viscous_pressure(bubble_radius, throat_radius, bubble_velocity, mu_l, no_slip=None):
    if no_slip is None:
        no_slip = USE_NO_SLIP
    if bubble_radius <= 0.0 or throat_radius <= 0.0 or mu_l <= 0.0:
        return 0.0
    if bubble_velocity == 0.0:
        return 0.0

    Lb = bubble_length(bubble_radius, throat_radius)
    Rc = bubble_curvature_radius(bubble_radius, throat_radius)
    if Rc <= 0.0 or Lb <= 0.0:
        return 0.0

    x = 0.5*Lb/throat_radius
    xxc = x/XCUT

    if no_slip:
        y_cut, a = 347.36793, 8.7186719
        A, p_high = 1062.2212, 0.76092319
    else:
        y_cut, a = 116.97786, 8.1119664
        A, p_high = 348.57471, 0.63959519

    if x < XCUT:
        pressure_factor = y_cut*math.exp(a*(xxc - 1.0))
    else:
        pressure_factor = y_cut + A*(xxc - 1.0)**p_high

    scale = Lb*bubble_velocity*mu_l/(Rc*Rc)
    result = pressure_factor*scale
    return result if math.isfinite(result) else 0.0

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

# pressurer correction
df["pW_corrected"] = df["pW"].copy()
df["pW_reconstructed"] = df["pW"].copy()

changed_throat_steps = set(
    events_all_raw.loc[events_all_raw["event"] == "changed_throat", "step"]
)

moving_events = (
    events_all_raw[
        (events_all_raw["event"].isin(["moving", "changed_throat"]))
        & (
            events_all_raw["velocity"].notna()
            | (events_all_raw["event"] == "changed_throat")
        )
    ]
    .sort_values(["step", "time"])
    .copy()
)

moving_events2 = (
    events_all_raw[
        (events_all_raw["event"].isin(["moving", "changed_throat"]))
        & (
            events_all_raw["velocity"].notna()
            | (events_all_raw["event"] == "changed_throat")
        )
    ]
    .sort_values(["step", "time"])
    .groupby(["step", "bubbleId"], as_index=False)
    .tail(1)
    .copy()
)

exit_keys = set(
    events_all_raw.loc[
        events_all_raw["event"] == "exited",
        ["step", "bubbleId"]
    ].itertuples(index=False, name=None)
)

moving_events2 = moving_events2[
    ~moving_events2[["step", "bubbleId"]]
    .apply(tuple, axis=1)
    .isin(exit_keys)
].copy()

for _, ev in moving_events2.iterrows():
    if ev["velocity"] <= 0.0:
        continue

    step = ev["step"]
    throat = int(ev["fromThroat"])
    rb = ev["radius"]
    ub = ev["velocity"]

    dp_visc = viscous_pressure(
        bubble_radius=rb,
        throat_radius=r_t,
        bubble_velocity=ub,
        mu_l=mu_w,
    )

    # For your simple chain: throat i connects pore i -> pore i+1
    p0 = throat
    p1 = throat + 1

    # subtract viscous drop from this throat and all downstream pores
    for pore in selected_pores:
        if pore > p0:
            add_to_pore(df, step, pore, "pW_corrected", -dp_visc)

# -----------------------------
# Conductance ratios per throat and step
# -----------------------------
n_throats = len(selected_pores) - 1
throat_pairs = list(zip(selected_pores[:-1], selected_pores[1:]))

throat_conductance_ratio_by_step = {
    step: np.ones(n_throats)
    for step in sorted(df["step"].unique())
}

def event_current_throat(ev):
    """
    Return the throat where the bubble should affect conductance
    at the end of this logged event.
    """
    if ev["event"] == "changed_throat" and not pd.isna(ev["toThroat"]):
        return int(ev["toThroat"])

    if not pd.isna(ev["fromThroat"]):
        return int(ev["fromThroat"])

    return None


for _, ev in moving_events2.iterrows():
    step = ev["step"]

    if step not in throat_conductance_ratio_by_step:
        continue

    throat = event_current_throat(ev)
    if throat is None:
        continue

    if throat < 0 or throat >= n_throats:
        continue

    if pd.isna(ev["radius"]):
        if pd.isna(ev["volume"]):
            continue
        rb = (3.0 * ev["volume"] / (4.0 * np.pi))**(1.0 / 3.0)
    else:
        rb = ev["radius"]

    cr = conductance_ratio(
        bubble_radius=rb,
        throat_radius=r_t,
        throat_length=L_t,
    )

    throat_conductance_ratio_by_step[step][throat] *= cr

# -----------------------------
# Reconstructed pressure profile
# -----------------------------
bottom_pore = min(selected_pores)
top_pore = max(selected_pores)

P_bottom = 10.0
P_top = 0.0
base_drop = (P_bottom - P_top) / 3
print("base drop: ", base_drop)

df["pW_reconstructed"] = 0.0

# base linear profile: pore 0 = 10 Pa, pore 3 = 0 Pa
for step in sorted(df["step"].unique()):
    for pore in selected_pores:
        P = P_bottom - base_drop * pore 
        mask = (df["step"] == step) & (df["poreDofIdx"] == pore)
        df.loc[mask, "pW_reconstructed"] = P

# add local viscous pressure jumps caused by bubbles
for _, ev in moving_events2.iterrows():
    if ev["velocity"] <= 0.0:
        continue

    if pd.isna(ev["velocity"]) or ev["velocity"] <= 0.0:
        continue

    step = ev["step"]
    throat = int(ev["fromThroat"])
    rb = ev["radius"]
    ub = ev["velocity"]

    dp_visc = viscous_pressure(
        bubble_radius=rb,
        throat_radius=r_t,
        bubble_velocity=ub,
        mu_l=mu_w,
    )

    p0 = throat
    p1 = throat + 1

    # throat connected to bottom: bottom pressure is fixed,
    # so move the pore above downward
    if p0 == bottom_pore:
        for pore in selected_pores:
            dpMax = min(2*dp_visc/3, base_drop)
            dpRest = dp_visc - dpMax
            if pore == bottom_pore+1:
                add_to_pore(df, step, pore, "pW_reconstructed", dpMax)
            elif pore == bottom_pore+2:
                add_to_pore(df, step, pore, "pW_reconstructed", dpRest)

    # throat connected to top: top pressure is fixed,
    # so move the pore below upward
    elif p1 == top_pore:
        for pore in selected_pores:
            dpMax = min(2*dp_visc/3, base_drop)
            dpRest = dp_visc - dpMax
            if pore == top_pore-1:
                add_to_pore(df, step, pore, "pW_reconstructed", -dpMax)
            elif pore == top_pore-2:
                add_to_pore(df, step, pore, "pW_reconstructed", -dpRest)

    # internal throat: split correction around the bubble
    elif p0 == 1 and p1 == 2:
        dpMax = min(2*dp_visc/3, base_drop)
        dpRest = dp_visc - dpMax
        add_to_pore(df, step, 2, "pW_reconstructed", dpRest)
        add_to_pore(df, step, 1, "pW_reconstructed", -dpRest)
    else:
        raise ValueError(f"Unexpected throat connecting pores {p0} and {p1}")

# -----------------------------
# Reconstructed pressure profile
# using series conductance redistribution
# -----------------------------
P_bottom = 10.0
P_top = 0.0

df["pW_reconstructed"] = 0.0
df["analyticalPressureFlux"] = 0.0

n_throats = len(selected_pores) - 1
throat_pairs = list(zip(selected_pores[:-1], selected_pores[1:]))

for step in sorted(df["step"].unique()):
    conductance_ratios = throat_conductance_ratio_by_step.get(
        step,
        np.ones(n_throats)
    )

    # Effective throat conductances
    g_eff = np.array([
        gij * conductance_ratios[i]
        for i in range(n_throats)
    ], dtype=float)

    # Avoid division by zero
    if np.any(g_eff <= 0.0):
        raise ValueError(f"Non-positive conductance at step {step}: {g_eff}")

    # Series resistances
    R = 1.0 / g_eff
    R_total = np.sum(R)

    # Same pressure-driven flux through all throats
    Q_pressure = (P_bottom - P_top) / R_total

    # Pressure drop over each throat
    dP = Q_pressure * R

    # Reconstruct pore pressures
    pore_pressures = {selected_pores[0]: P_bottom}

    P = P_bottom
    for i, (p0, p1) in enumerate(throat_pairs):
        P -= dP[i]
        pore_pressures[p1] = P

    # Write reconstructed pressure to dataframe
    for pore, Ppore in pore_pressures.items():
        mask = (df["step"] == step) & (df["poreDofIdx"] == pore)
        df.loc[mask, "pW_reconstructed"] = Ppore

    # Write analytical pressure-driven pore fluxes
    # Positive Q means flow from pore i -> pore i+1
    for i, (p0, p1) in enumerate(throat_pairs):
        add_to_pore(df, step, p0, "analyticalPressureFlux", -Q_pressure)
        add_to_pore(df, step, p1, "analyticalPressureFlux",  Q_pressure)

# -----------------------------
# Analytical flux: gas source
# -----------------------------
# for _, row in df.iterrows():
#     if row["dt"] <= 0:
#         continue

#     source_volume_flux = (
#         (row["bubbleInjectedGasMass"] / rho_g) + (row["liquidMassSource"] / rho_w)
#     ) / row["dt"]

#     if source_volume_flux == 0.0:
#         continue

#     pore = int(row["poreDofIdx"])
#     step = row["step"]

#     if pore == bottom_pore:
#         add_to_pore(df, step, bottom_pore, "analyticalFlux", -source_volume_flux)
#         add_to_pore(df, step, top_pore, "analyticalFlux", source_volume_flux)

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


df["analyticalFluxTotal"] = ( df["analyticalFlux"] + df["analyticalPressureFlux"] )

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
                d["wettingFlux"],
                marker=marker,
                markersize=6,
                linestyle="none",
                color=color,
            )

            ax.plot(
                d["time"],
                d["analyticalFluxTotal"],
                linestyle="--",
                linewidth=1.7,
                color=color,
            )

        elif field == "bubbleVolume":
            ax.plot(
                d["time"],
                d["bubbleVolume"],
                marker=marker,
                markersize=6,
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

        elif field == "pressure":
            ax.plot(
                d["time"],
                d["pW"],
                marker=marker,
                markersize=6,
                linestyle="none",
                color=color,
                label=f"{style['label']} raw",
            )

            ax.plot(
                d["time"],
                d["pW_reconstructed"],
                linestyle="--",
                linewidth=1.7,
                color=color,
                label=f"{style['label']} corrected",
                marker="+",
            )

        elif field == "velocity":
            velocity_events = events_all_raw[
                (events_all_raw["step"] > 1)
                & events_all_raw["velocity"].notna()
            ].copy()

            # Optional: ignore meaningless zeros from created/growth events before velocity is updated
            # velocity_events = velocity_events[velocity_events["event"].isin(["grew", "changed_pore", "changed_throat", "exited"])]

            velocity_handles = []

            for bubble_id, dv in velocity_events.groupby("bubbleId"):

                style = bubble_styles.get(
                    int(bubble_id),
                    {"color": "k", "linestyle": "--"}
                )

                line, = ax.plot(
                    dv["time"],
                    dv["velocity"],
                    color=style["color"],
                    linestyle=style["linestyle"],
                    linewidth=1.7,
                    alpha=1.0,
                    marker=style["marker"],
                    label=f"{int(bubble_id)}",
                )

                velocity_handles.append(line)

            break

    plot_events(ax, events)
    ax.set_ylabel(ylabel)
    #ax.grid(True, alpha=0.25)

# x-axis: s -> ms
axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{1e3*x:.0f}"))

# # flux axis: m³/s -> mm³/s
# axes[0].yaxis.set_major_formatter(FuncFormatter(lambda y, pos: f"{1e9*y:.2f}"))

# # volume axis: m³ -> mm³
# axes[1].yaxis.set_major_formatter(FuncFormatter(lambda y, pos: f"{1e9*y:.4f}"))

axes[-1].set_xlabel(r"Time [$\mathrm{ms}$]", fontsize=12)
axes[0].set_ylabel(r"Wetting flux [$\mathrm{m}^3/\mathrm{s}$]", fontsize=12)
axes[1].set_ylabel(r"Pressure [$\mathrm{Pa}$]", fontsize=12)

# axes[-1].set_xlim(0, 12e-3)
axes[-1].set_xlim(0, 160e-3)
axes[0].set_ylim(-1.2e-9, 1.2e-9)
axes[1].set_ylim(0, 11)

# axes[0].set_yticks([
#     -1e-10,
#     -5e-11,
#     0.0,
#     5e-11,
#     1e-10,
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
        label=event_styles[event]["label"],
    )
    for event in plotted_event_types
    if event in event_styles
]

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

events_legend = axes[0].legend(
    handles=event_types,
    #title="Events",
    loc="lower right",
    bbox_to_anchor=(1.0, 0.01),
    ncol=1,
    fontsize=12,
    title_fontsize=12,
    handlelength=2,   # default ~2
)
#axes[0].add_artist(events_legend)

# velocity_legend = axes[2].legend(
#     handles=velocity_handles,
#     title="Bubble ID",
#     loc="upper right",
#     bbox_to_anchor=(1.0, 0.99),
#     ncol=1,
#     fontsize=12,
#     title_fontsize=12,
# )
# #axes[2].add_artist(velocity_legend)

plt.tight_layout()
plt.savefig("/mnt/c/Users/Kristoffer/Pictures/paper2/plot_test3.png", dpi=300)
plt.show()