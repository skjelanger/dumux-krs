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

# -----------------------------
# Throat properties
# -----------------------------
mu_w = 4.656e-4
mu_g = 2.253e-5 # Pa*s
r_t = 70e-6
L_t = 300e-6
A_t = (2.0 * r_t) * (2.0 * r_t)
gij = (0.5623 / 16.0) * (A_t * A_t / (mu_w * L_t))

g = 9.81 * 50
dz = 300e-6  # pore spacing / pore-to-pore distance

hydrostatic = rho_w * g * dz

base_path = Path("../../build-cmake/appl/pnm-bubbles")
pore_csv = base_path / "pore_body_timeseries.csv"
event_csv = base_path / "bubble_pore_events.csv"

selected_pores = [0, 1, 2, 3, 4, 5]

events_to_plot = [
    #"created",
    "detached",
    #"changed_pore",
    "changed_throat",
    "merged",
    "dissolved",
    "exited",
]

pore_styles = {
    0: {"label": "Pore 1", "color": "C0", "marker": "o"},
    1: {"label": "Pore 2", "color": "C1", "marker": "s"},
    2: {"label": "Pore 2a", "color": "C5", "marker": "<"},
    3: {"label": "Pore 3", "color": "C2", "marker": "^"},
    4: {"label": "Pore 3a", "color": "C6", "marker": ">"},
    5: {"label": "Pore 4", "color": "C4", "marker": "v"},
}

event_styles = {
    "created":        {"color": "k", "label": "Created bubble", "linestyle": "-", "marker": "none"},
    "detached":        {"color": "k", "label": "Detached", "linestyle": "-", "marker": "none"},
    "changed_pore":   {"color": "k", "label": "Changed pore", "linestyle": "-.", "marker": "none"},
    "changed_throat": {"color": "k", "label": "Changed throat", "linestyle": "--", "marker": "none"},
    #"merged":         {"color": "k", "label": "Merged", "linestyle": "-.", "marker": ">"},
    #"dissolved":      {"color": "k", "label": "Dissolved", "linestyle": "--", "marker": "d"},
    "exited":         {"color": "k", "label": "Exited", "linestyle": ":", "marker": "none"},
}

fields = [
    #("flux", "Wetting flux [m³/s]"),
    #("bubbleVolume", "Bubble volume [m³]"),
    ("pressure", "Pore pressure [Pa]"),
    ("velocity", "Bubble velocity [m/s]"),
]

import numpy as np


def throat_radius_from_area(area):
    if pd.isna(area) or area <= 0.0:
        return r_t
    return 0.5 * np.sqrt(float(area))

def event_wetting_velocity(ev):
    """
    Return the actual average wetting-phase velocity used by the bubble model.

    Preferred:
        event csv contains uW / wettingVelocity / wettingPhaseVelocity

    Alternative:
        event csv contains qW / wettingFlux / wettingVolumeFlux,
        then uW = qW / throat area.
    """
    velocity_columns = [
        "uW",
        "wettingVelocity",
        "wettingPhaseVelocity",
        "averageWettingVelocity",
    ]

    for col in velocity_columns:
        if col in ev and pd.notna(ev[col]):
            return float(ev[col])

    flux_columns = [
        "qW",
        "wettingFlux",
        "wettingVolumeFlux",
        "throatWettingFlux",
    ]

    for col in flux_columns:
        if col in ev and pd.notna(ev[col]):
            return float(ev[col]) / throat_area(ev["fromThroat"])

    raise KeyError(
        "Could not find actual wetting velocity/flux in event CSV. "
        "Add one of: uW, wettingVelocity, wettingPhaseVelocity, qW, "
        "wettingFlux, wettingVolumeFlux, throatWettingFlux."
    )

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
        y_cut, a, A, p = 347.36793, 8.7186719, 1062.2212, 0.76092319
    else:
        y_cut, a, A, p = 116.97786, 8.1119664, 348.57471, 0.63959519

    if x < XCUT:
        pressure_factor = y_cut*np.exp(a*(xxc - 1.0))
    else:
        pressure_factor = y_cut + A*(xxc - 1.0)**p

    result = pressure_factor*Lb*bubble_velocity*mu_l/(Rc*Rc)
    return result if np.isfinite(result) else 0.0


def advection_velocity(bubble_radius, throat_radius, u_w, no_slip=None):
    if no_slip is None:
        no_slip = USE_NO_SLIP
    if bubble_radius <= 0.0 or throat_radius <= 0.0:
        return 0.0

    Lb = bubble_length(bubble_radius, throat_radius)
    x = 0.5*Lb/throat_radius
    xxc = x/XCUT

    if no_slip:
        if x < XCUT:
            y_cut, delta_y, p = 1.1507108, 0.93724439, 1.6378074
            factor = y_cut + delta_y*(1.0 - xxc**p)
        else:
            y_cut, alpha, lam, n = 1.1507108, 0.89853444, 0.016519054, 0.66209047
            z = (xxc - 1.0)/lam
            factor = y_cut*(alpha + (1.0 - alpha)*np.exp(-(z**n)))
    else:
        if x < XCUT:
            y0, A, p, q = 2.0791701, 0.17565628, 4.8053138, 2.9126067
            factor = y0/(1.0 + A*xxc**p)**q
        else:
            y_cut, alpha, lam, n = 1.2977497, 0.83460405, 0.235722, 0.59071347
            z = (xxc - 1.0)/lam
            factor = y_cut*(alpha + (1.0 - alpha)*np.exp(-(z**n)))

    return factor*u_w


def buoyancy_velocity(bubble_radius, throat_radius, reference_velocity, no_slip=None):
    if no_slip is None:
        no_slip = USE_NO_SLIP
    if bubble_radius <= 0.0 or throat_radius <= 0.0:
        return 0.0

    Lb = bubble_length(bubble_radius, throat_radius)
    x = 0.5*Lb/throat_radius
    xxc = x/XCUT

    if no_slip:
        if x < XCUT:
            y0, A, D = 0.97985902, 2.2296298, 2.7798801
            factor = y0*np.exp(-A*xxc - D*xxc**3)
        else:
            y_cut, B, n = 0.0065397489, 5.9207832, 1.4865528
            base = 1.0 + B*(xxc - 1.0)
            if base <= 0.0:
                return 0.0
            factor = y_cut/base**n
    else:
        if x < XCUT:
            y0, A, D = 0.9212512, 0.64044215, 3.543404
            factor = y0*np.exp(-A*xxc - D*xxc**3)
        else:
            y_cut, B, n = 0.014039665, 5.9714757, 1.4731309
            base = 1.0 + B*(xxc - 1.0)
            if base <= 0.0:
                return 0.0
            factor = y_cut/base**n

    return factor*reference_velocity


def buoyancy_reference_velocity(rb, no_slip=None):
    if no_slip is None:
        no_slip = USE_NO_SLIP

    if no_slip:
        return (2.0/9.0) * (rb*rb*g*(rho_w - rho_g)/mu_w)

    viscosity_ratio = (mu_w + mu_g)/(2.0*mu_w + 3.0*mu_g)
    return (2.0/3.0) * (rb*rb*g*(rho_w - rho_g)/mu_w) * viscosity_ratio


def expected_bubble_velocity(rb, throat_radius, u_w_actual, no_slip=None):
    if no_slip is None:
        no_slip = USE_NO_SLIP

    reference_velocity = buoyancy_reference_velocity(rb, no_slip)

    u_buoy = buoyancy_velocity(rb, throat_radius, reference_velocity, no_slip)
    u_adv = advection_velocity(rb, throat_radius, u_w_actual, no_slip)
    return u_adv + u_buoy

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

changed_throat_steps = set(events_all_raw.loc[events_all_raw["event"] == "changed_throat", "step"])

# network resistance
# 0 -> 1 : R
# 1 -> 3 : 3R/4
# 1 -> 2 -> 4 -> 3 : 3R
# 3 -> 5 : R

# Rtot = 2R + 1/(1/R + 1/3R)  = 2.75R
Rtot = 2.75

df["pW_reconstructed"] = 0.0

# -----------------------------
# Reconstructed pressure: source-driven flow
# -----------------------------
for _, row in df.iterrows():
    if row["dt"] <= 0:
        continue

    source_volume_flux = (
        (row["bubbleInjectedGasMass"] / rho_g)
        - abs(row["liquidMassSource"] / rho_w)
    ) / row["dt"]

    if source_volume_flux == 0.0:
        continue

    step = row["step"]
    pore = int(row["poreDofIdx"])

    if pore != bottom_pore:
        continue

    dp_source = (source_volume_flux / gij) # dp pr throat
    print("dp source: ", dp_source)

    # top pore fixed at 0 Pa.
    # Source at pore 0 pushes liquid upward, so lower pores need higher pressure.
    add_to_pore(df, step, 0, "pW_reconstructed", 3*dp_source * (2.75/3))
    add_to_pore(df, step, 1, "pW_reconstructed", 2*dp_source * (1.75/2))
    add_to_pore(df, step, 3, "pW_reconstructed", 1*dp_source)
    add_to_pore(df, step, 2, "pW_reconstructed", (-1 * dp_source/3 + 2*dp_source)* (2.75/3 ))
    add_to_pore(df, step, 4, "pW_reconstructed", (-2 * dp_source/3 + 2*dp_source)* (2.75/3 ))
    add_to_pore(df, step, 5, "pW_reconstructed", 0.0)
    # pore 5 remains fixed at 0

# -----------------------------
# Reconstructed pressure profile
# -----------------------------
P_bottom = 0.0
P_top = 0.0

unique_z = sorted(df["z"].unique())
base_drop = (P_bottom - P_top) / 3
z_to_level = {z: i for i, z in enumerate(unique_z)}

df["pW_no_hydro"] = df["pW"] + rho_w * g * (df["z"] - 0.0009)

base_drop = hydrostatic

moving_pressure_events = (
    events_all_raw[
        (events_all_raw["event"] == "moving")
        & events_all_raw["velocity"].notna()
        & (events_all_raw["velocity"] > 0.0)
        & events_all_raw["fromThroat"].notna()
    ]
    .sort_values(["step", "time"])
    .groupby("step", sort=False)
    .tail(1)  # keep only the last moving event per step
)

for _, ev in moving_pressure_events.iterrows():
    step = ev["step"]
    throat = int(ev["fromThroat"])
    p0 = throat

    reference_velocity = buoyancy_reference_velocity(ev["radius"])
    buoyancy_only_velocity = buoyancy_velocity(
        bubble_radius=ev["radius"],
        throat_radius=r_t,
        reference_velocity=reference_velocity,
    )

    dp_visc = viscous_pressure(
        bubble_radius=ev["radius"],
        throat_radius=r_t,
        bubble_velocity=buoyancy_only_velocity,
        mu_l=mu_w,
    )

    dpMax = min(2*dp_visc/3, base_drop)
    dpRest = dp_visc - dpMax

    # throat connected to bottom: bottom pressure is fixed,
    # so move the pore above downward
    if p0 == 0:
        add_to_pore(df, step, 0, "pW_reconstructed", -dp_visc)
        
    # internal throat: split correction around the bubble
    elif p0 == 2:
        dp_visc = dp_visc * 0.75 # 0.75 is the effective throat resistance?
        add_to_pore(df, step, 0, "pW_reconstructed", -dp_visc)
        add_to_pore(df, step, 1, "pW_reconstructed", -dp_visc)
        add_to_pore(df, step, 2, "pW_reconstructed", -2*dp_visc/3)
        add_to_pore(df, step, 4, "pW_reconstructed", -dp_visc/3)

    # throat connected to top: top pressure is fixed
    elif p0 == 5:
        add_to_pore(df, step, 0, "pW_reconstructed", -dp_visc)
        add_to_pore(df, step, 1, "pW_reconstructed", -dp_visc)
        add_to_pore(df, step, 3, "pW_reconstructed", -dp_visc)
        add_to_pore(df, step, 2, "pW_reconstructed", -dp_visc)
        add_to_pore(df, step, 4, "pW_reconstructed", -dp_visc)

    else:
        raise ValueError(f"Unexpected moving event in throat {throat} connecting pore {p0}")

# -----------------------------
# Analytical flux: pressure difference
# -----------------------------
df["analyticalPressureFlux"] = 0.0

pressure_col = "pW_corrected"
for step in sorted(df["step"].unique()):
    dstep = df[df["step"] == step]

    for p0, p1 in zip(selected_pores[:-1], selected_pores[1:]):
        r0 = dstep[dstep["poreDofIdx"] == p0]
        r1 = dstep[dstep["poreDofIdx"] == p1]

        if r0.empty or r1.empty:
            continue

        P0 = float(r0[pressure_col].iloc[0])
        P1 = float(r1[pressure_col].iloc[0])

        # positive Q means wetting phase flows p0 -> p1
        Q = gij * ((P0 - P1) - hydrostatic)

        add_to_pore(df, step, p0, "analyticalPressureFlux", -Q)
        add_to_pore(df, step, p1, "analyticalPressureFlux",  Q)

# -----------------------------
# Analytical flux: gas source
# -----------------------------
# for _, row in df.iterrows():
#     if row["dt"] <= 0:
#         continue

#     source_volume_flux = (
#         (row["bubbleInjectedGasMass"] / rho_g) - (row["liquidMassSource"] / rho_w)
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
                d["pW_no_hydro"],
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
                label=f"{style['label']} reconstructed",
                marker="+",
            )

        elif field == "velocity":
            velocity_events = events_all_raw[
                (events_all_raw["step"] > 1)
                & events_all_raw["velocity"].notna()
                & events_all_raw["radius"].notna()
                & events_all_raw["fromThroat"].notna()
            ].copy()

            throat_df = pd.read_csv(base_path / "throat_flux_timeseries.csv")
            particle_flux = throat_df[throat_df["state"] == "particle"].copy()

            # Match one particle-flux row per event step/throat.
            # Your CSV currently has no couplingIter column, so if duplicates exist,
            # keep the last row written for that step/throat.
            particle_flux = (
                particle_flux
                .sort_values(["step", "throatIdx"])
                .groupby(["step", "throatIdx"], as_index=False)
                .tail(1)
            )

            velocity_events = velocity_events.merge(
                particle_flux[
                    [
                        "step",
                        "throatIdx",
                        "wettingVelocityS0ToS1",
                        "wettingFluxS0ToS1",
                        "throatArea",
                    ]
                ],
                left_on=["step", "fromThroat"],
                right_on=["step", "throatIdx"],
                how="left",
            )

            velocity_events["uW_actual"] = velocity_events["wettingVelocityS0ToS1"]
            missing_u = velocity_events["uW_actual"].isna()
            if missing_u.any():
                velocity_events.loc[missing_u, "uW_actual"] = (
                    velocity_events.loc[missing_u, "wettingFluxS0ToS1"]
                    / velocity_events.loc[missing_u, "throatArea"]
                )

            velocity_events["throatRadius"] = velocity_events["throatArea"].apply(throat_radius_from_area)

            missing = velocity_events["uW_actual"].isna()
            if missing.any():
                print(
                    "Warning: missing throat-flux rows for",
                    missing.sum(),
                    "velocity events."
                )

            velocity_events["expectedVelocity"] = velocity_events.apply(
                lambda ev: expected_bubble_velocity(
                    rb=ev["radius"],
                    throat_radius=ev["throatRadius"],
                    u_w_actual=ev["uW_actual"] if pd.notna(ev["uW_actual"]) else 0.0,
                ),
                axis=1,
            )

            for bubble_id, dv in velocity_events.groupby("bubbleId"):
                ax.plot(
                    dv["time"],
                    dv["velocity"],
                    marker="+",
                    markersize=6,
                    linestyle="none",
                    linewidth=1.7,
                    color="C9",
                    label=f"Bubble {int(bubble_id)}",
                )

                ax.plot(
                    dv["time"],
                    dv["expectedVelocity"],
                    linestyle="--",
                    linewidth=1.7,
                    color="C9",
                    label=f"Model bubble {int(bubble_id)}",
                )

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
axes[0].set_ylabel(r"Viscous pressure [$\mathrm{Pa}$]", fontsize=12)
axes[1].set_ylabel(r"Bubble velocity [$\mathrm{m/s}$]", fontsize=12)

axes[-1].set_xlim(0, 40e-3)
axes[0].set_ylim(-0.6, 1.1)
axes[1].set_ylim(0.023, 0.03)

axes[0].set_yticks([
    -0.5,
    0.0,
    0.5,
    1.0,
])

axes[1].set_yticks([
    0.024,
    0.026,
    0.028,
    0.03,
])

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
bubble_labels = []
for bubble_id in sorted(velocity_events["bubbleId"].unique()):
    measured_handle = Line2D(
        [0], [0],
        color="C9",
        marker="+",
        linestyle="none",
        markersize=7,
        markeredgewidth=1.5,
    )

    model_handle = Line2D(
        [0], [0],
        color="C9",
        marker="none",
        linestyle="--",
        linewidth=1.7,
    )

    bubble_handles.append((measured_handle, model_handle))
    bubble_labels.append(f"Bubble {int(bubble_id) + 1}")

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

bubble_legend = axes[1].legend(
    handles=bubble_handles,
    labels=bubble_labels,
    handler_map={
        tuple: HandlerTuple(
            ndivide=None,
            pad=0.3,
        )
    },
    # title="Bubbles",
    loc="upper right",
    bbox_to_anchor=(1.0, 0.6),
    fontsize=12,
    title_fontsize=12,
    handlelength=4.0,
)
#axes[1].add_artist(bubble_legend)

plt.tight_layout()
plt.savefig("/mnt/c/Users/Kristoffer/Pictures/paper2/plot_test4.png", dpi=300)
plt.show()