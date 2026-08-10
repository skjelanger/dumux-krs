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

    effective_throat_radius = 0.99 * throat_radius
    if bubble_radius <= effective_throat_radius:
        return 2.0 * bubble_radius

    x = bubble_radius / effective_throat_radius
    factor = 1.74744542 - 2.96929401*x + 2.21788023*x*x
    return 2.0 * factor * effective_throat_radius


def bubble_curvature_radius(bubble_radius, throat_radius):
    if bubble_radius <= 0.0 or throat_radius <= 0.0:
        return 0.0

    effective_throat_radius = 0.99 * throat_radius
    if bubble_radius <= effective_throat_radius:
        return bubble_radius

    Lb = bubble_length(bubble_radius, throat_radius)
    relative_length = 0.5 * Lb / effective_throat_radius

    factor = 0.49360264 * relative_length**(-3.48675645) + 0.50413401
    return factor * effective_throat_radius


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
        y_cut, a, A, p = 347.3679, 8.7187, 1062.2212, 0.7609
    else:
        y_cut, a, A, p = 116.97786, 8.1119664, 348.57471, 0.63959519

    if x <= XCUT:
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
        if x <= XCUT:
            y_cut, delta_y, p = 1.1507, 0.9372, 1.6378
            factor = y_cut + delta_y*(1.0 - xxc**p)
        else:
            y_cut, alpha, lam, n = 1.1507, 0.8985, 0.01651, 0.6620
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
        if x <= XCUT:
            y0, A, D = 0.9798, 2.2296, 2.7798
            factor = y0*np.exp(-A*xxc - D*xxc**3)
        else:
            y_cut, B, n = 0.006539, 5.9207, 1.4865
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


def no_slip_conductance_ratio(bubble_radius, throat_radius, throat_length):
    if bubble_radius <= 0.0 or throat_radius <= 0.0 or throat_length <= 0.0:
        return 1.0

    film_factor = 0.99
    c1 = 0.9964733
    c2 = 0.10827083
    c3 = 0.052515181
    l_inf = 0.21523426
    lam = 0.14373535
    eps = 1e-12

    r_star = film_factor * throat_radius
    bubble_length_value = bubble_length(bubble_radius, throat_radius)
    x = 0.5 * bubble_length_value / r_star

    if not np.isfinite(x) or x <= 0.0:
        return 1.0

    def spherical_excess_over_r_star(x_star):
        x_geom = film_factor * x_star
        one_minus_x = max(1.0 - x_geom, eps)
        return (c1 * np.pi / 3.0) * x_geom**3 * (
            1.0 + c2 * x_geom / one_minus_x
        ) / film_factor

    spherical_excess_at_transition = spherical_excess_over_r_star(1.0)
    kappa_c = 1.0 / (1.0 + spherical_excess_at_transition / 2.0)

    if x <= 1.0:
        excess_over_r_star = spherical_excess_over_r_star(x)
    else:
        exponent = -min(50.0, max(-50.0, (x - 1.0) / lam))
        cap_length = l_inf + (1.0 - l_inf) * np.exp(exponent)
        weight = min(1.0, max(0.0, cap_length / max(x, eps)))
        excess_over_r_star = 2.0 * x * (
            weight / kappa_c + (1.0 - weight) / c3 - 1.0
        )

    ratio = 1.0 / (1.0 + (r_star / throat_length) * excess_over_r_star)
    return ratio if np.isfinite(ratio) and 0.0 < ratio <= 1.0 else 1.0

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
# 1 -> 3 : R
# 1 -> 2 -> 4 -> 3 : 3R
# 3 -> 5 : R

df["pW_reconstructed"] = 0.0

# -----------------------------
# Reconstructed pressure: source, bubble resistance, and buoyant viscous drop
# -----------------------------
exited_bubble_steps = set(
    events_all_raw.loc[
        events_all_raw["event"] == "exited",
        ["step", "bubbleId"],
    ].itertuples(index=False, name=None)
)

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

moving_pressure_events = moving_pressure_events.loc[
    ~moving_pressure_events.apply(
        lambda event: (event["step"], event["bubbleId"]) in exited_bubble_steps,
        axis=1,
    )
]

network_throats = [(0, 1), (1, 2), (1, 3), (2, 4), (3, 4), (3, 5)]

for step, step_rows in df.groupby("step", sort=False):
    conductances = np.full(len(network_throats), gij)
    viscous_pressure_drops = np.zeros(len(network_throats))

    for _, event in moving_pressure_events[
        moving_pressure_events["step"] == step
    ].iterrows():
        throat = int(event["fromThroat"])
        conductances[throat] *= no_slip_conductance_ratio(event["radius"], r_t, L_t)

        reference_velocity = buoyancy_reference_velocity(event["radius"])
        buoyancy_only_velocity = buoyancy_velocity(
            bubble_radius=event["radius"],
            throat_radius=r_t,
            reference_velocity=reference_velocity,
        )
        viscous_pressure_drops[throat] += viscous_pressure(
            bubble_radius=event["radius"],
            throat_radius=r_t,
            bubble_velocity=buoyancy_only_velocity,
            mu_l=mu_w,
        )

    matrix = np.zeros((len(selected_pores), len(selected_pores)))
    rhs = np.zeros(len(selected_pores))

    source_row = step_rows[step_rows["poreDofIdx"] == bottom_pore]
    if not source_row.empty:
        source_row = source_row.iloc[0]
        source_volume_flux = (
            (source_row["bubbleInjectedGasMass"] / rho_g)
            - abs(source_row["liquidMassSource"] / rho_w)
        ) / source_row["dt"]
        rhs[bottom_pore] += source_volume_flux

    for throat, (pore_s0, pore_s1) in enumerate(network_throats):
        conductance = conductances[throat]
        matrix[pore_s0, pore_s0] += conductance
        matrix[pore_s0, pore_s1] -= conductance
        matrix[pore_s1, pore_s1] += conductance
        matrix[pore_s1, pore_s0] -= conductance
        rhs[pore_s0] -= conductance * viscous_pressure_drops[throat]
        rhs[pore_s1] += conductance * viscous_pressure_drops[throat]

    pressure = np.zeros(len(selected_pores))
    pressure[:-1] = np.linalg.solve(matrix[:-1, :-1], rhs[:-1])

    for pore, pressure_value in enumerate(pressure):
        add_to_pore(df, step, pore, "pW_reconstructed", pressure_value)

df["pW_no_hydro"] = df["pW"] + rho_w * g * (df["z"] - 0.0009)

# -----------------------------
# Pressure-model deviation summary
# -----------------------------
pressure_tol = 1e-15
largest_pressure_deviation = None
largest_velocity_deviation = None
valid_pressure_rows = df[
    df["pW_no_hydro"].notna()
    & df["pW_reconstructed"].notna()
    & (
        (df["pW_no_hydro"].abs() > pressure_tol)
        | (df["pW_reconstructed"].abs() > pressure_tol)
    )
].copy()

valid_pressure_rows["pressureError"] = (
    valid_pressure_rows["pW_no_hydro"]
    - valid_pressure_rows["pW_reconstructed"]
)
valid_pressure_rows["pressureErrorPercent"] = np.where(
    valid_pressure_rows["pW_no_hydro"].abs() > pressure_tol,
    100.0 * valid_pressure_rows["pressureError"].abs()
    / valid_pressure_rows["pW_no_hydro"].abs(),
    np.nan,
)

print("\nPressure-model deviation summary:")
print(
    "pore | step | time [ms] | pressure [Pa] | "
    "model pressure [Pa] | Δpressure [Pa] | Δpressure [%]"
)
print("-" * 120)

for _, row in valid_pressure_rows.iterrows():
    error_percent = row["pressureErrorPercent"]
    error_percent_str = "n/a" if pd.isna(error_percent) else f"{error_percent:8.3f}"
    print(
        f"{int(row['poreDofIdx']):>4} | {int(row['step']):>4} | "
        f"{row['time']*1e3:>8.3f} | {row['pW_no_hydro']:>13.6e} | "
        f"{row['pW_reconstructed']:>19.6e} | {row['pressureError']:>14.6e} | "
        f"{error_percent_str:>13}"
    )

if not valid_pressure_rows.empty:
    worst_pressure_row = valid_pressure_rows.loc[
        valid_pressure_rows["pressureError"].abs().idxmax()
    ]
    worst_percent = worst_pressure_row["pressureErrorPercent"]
    worst_percent_str = "n/a" if pd.isna(worst_percent) else f"{worst_percent:.3f}%"
    largest_pressure_deviation = (
        "Largest pressure-model deviation: "
        f"|Δpressure|={abs(worst_pressure_row['pressureError']):.6e} "
        f"({worst_percent_str}) at pore {int(worst_pressure_row['poreDofIdx'])}, "
        f"step {int(worst_pressure_row['step'])}, "
        f"time {worst_pressure_row['time']*1e3:.3f} ms"
    )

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
            ].sort_values(["step", "bubbleId", "time"]).groupby(
                ["step", "bubbleId"], sort=False
            ).tail(1).copy()

            throat_df = pd.read_csv(base_path / "throat_flux_timeseries.csv")
            particle_flux = throat_df[throat_df["state"] == "particle"].copy()

            # Match one particle-flux row per event step/throat.
            # A throat transition produces one moving event in the old throat
            # and one in the new throat; each is matched by fromThroat.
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

            velocity_tol = 1e-15
            valid_velocity_events = velocity_events[
                velocity_events["velocity"].notna()
                & velocity_events["expectedVelocity"].notna()
            ].copy()

            valid_velocity_events["velocityError"] = (
                valid_velocity_events["velocity"]
                - valid_velocity_events["expectedVelocity"]
            )
            valid_velocity_events["velocityErrorPercent"] = np.where(
                valid_velocity_events["velocity"].abs() > velocity_tol,
                100.0 * valid_velocity_events["velocityError"].abs()
                / valid_velocity_events["velocity"].abs(),
                np.nan,
            )

            print("\nVelocity-model deviation summary:")
            print(
                "bubble | step | time [ms] | velocity [m/s] | "
                "model velocity [m/s] | Δvelocity [m/s] | Δvelocity [%]"
            )
            print("-" * 130)

            for _, event in valid_velocity_events.iterrows():
                error_percent = event["velocityErrorPercent"]
                error_percent_str = "n/a" if pd.isna(error_percent) else f"{error_percent:8.3f}"
                print(
                    f"{int(event['bubbleId']):>6} | {int(event['step']):>4} | "
                    f"{event['time']*1e3:>8.3f} | {event['velocity']:>14.6e} | "
                    f"{event['expectedVelocity']:>20.6e} | {event['velocityError']:>14.6e} | "
                    f"{error_percent_str:>13}"
                )

            if not valid_velocity_events.empty:
                worst_velocity_event = valid_velocity_events.loc[
                    valid_velocity_events["velocityError"].abs().idxmax()
                ]
                worst_percent = worst_velocity_event["velocityErrorPercent"]
                worst_percent_str = "n/a" if pd.isna(worst_percent) else f"{worst_percent:.3f}%"
                largest_velocity_deviation = (
                    "Largest velocity-model deviation: "
                    f"|Δvelocity|={abs(worst_velocity_event['velocityError']):.6e} "
                    f"({worst_percent_str}) for bubble {int(worst_velocity_event['bubbleId'])}, "
                    f"step {int(worst_velocity_event['step'])}, "
                    f"time {worst_velocity_event['time']*1e3:.3f} ms"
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
if largest_pressure_deviation is not None:
    print(largest_pressure_deviation)
if largest_velocity_deviation is not None:
    print(largest_velocity_deviation)
plt.show()