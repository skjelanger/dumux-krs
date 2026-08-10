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

USE_NO_SLIP = True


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

    effective_throat_radius = 0.99 * throat_radius
    if bubble_radius <= effective_throat_radius:
        return 2.0 * bubble_radius

    x = bubble_radius / effective_throat_radius
    factor = 1.74744542 - 2.96929401 * x + 2.21788023 * x * x
    return 2.0 * factor * effective_throat_radius


def bubble_curvature_radius(bubble_radius, throat_radius):
    if bubble_radius <= 0.0 or throat_radius <= 0.0:
        return 0.0

    effective_throat_radius = 0.99 * throat_radius
    if bubble_radius <= effective_throat_radius:
        return bubble_radius

    bubble_length_value = bubble_length(bubble_radius, throat_radius)
    relative_length = 0.5 * bubble_length_value / effective_throat_radius
    factor = 0.49360264 * (relative_length ** -3.48675645) + 0.50413401
    return factor * effective_throat_radius

def conductance_ratio(bubble_radius, throat_radius, throat_length, no_slip=None):
    if no_slip is None:
        no_slip = USE_NO_SLIP
    if bubble_radius <= 0.0 or throat_radius <= 0.0 or throat_length <= 0.0:
        return 1.0

    # Match the no-slip implementation in bubblemodel-noslip.hh.
    constexpr_c1 = 0.9964733
    constexpr_c2 = 0.10827083
    constexpr_c3 = 0.052515181
    constexpr_l_inf = 0.21523426
    constexpr_lambda = 0.14373535
    film_factor = 0.99
    pi = math.pi
    eps = 1e-12

    r = throat_radius
    r_star = film_factor * r
    bubble_length_value = bubble_length(bubble_radius, throat_radius)
    x = 0.5 * bubble_length_value / r_star

    if not math.isfinite(x) or x <= 0.0:
        return 1.0

    def clamp01(value):
        return max(0.0, min(1.0, value))

    def spherical_excess_over_r_star(x_star):
        x_geom = film_factor * x_star
        one_minus_x = max(1.0 - x_geom, eps)
        return (constexpr_c1 * pi / 3.0) * (x_geom ** 3) * (1.0 + constexpr_c2 * x_geom / one_minus_x) / film_factor

    spherical_excess_at_transition = spherical_excess_over_r_star(1.0)
    kappa_c = 1.0 / (1.0 + spherical_excess_at_transition / 2.0)

    if not math.isfinite(kappa_c) or kappa_c <= 0.0:
        return 1.0

    excess_over_r_star = 0.0
    if x <= 1.0:
        excess_over_r_star = spherical_excess_over_r_star(x)
    else:
        exponent = -min(50.0, max(-50.0, (x - 1.0) / constexpr_lambda))
        cap_length = constexpr_l_inf + (1.0 - constexpr_l_inf) * math.exp(exponent)
        w = clamp01(cap_length / max(x, eps))
        excess_over_r_star = 2.0 * x * (w / kappa_c + (1.0 - w) / constexpr_c3 - 1.0)

    if not math.isfinite(excess_over_r_star) or excess_over_r_star < 0.0:
        return 1.0

    aspect = r_star / throat_length
    result = 1.0 / (1.0 + aspect * excess_over_r_star)

    if not math.isfinite(result) or result <= 0.0 or result > 1.0:
        return 1.0
    return result


def buoyancy_velocity(bubble_radius, throat_radius, g, drho, mu_l, mu_g=None, no_slip=None):
    if no_slip is None:
        no_slip = USE_NO_SLIP
    if bubble_radius <= 0.0 or throat_radius <= 0.0 or mu_l <= 0.0:
        return 0.0

    bubble_length_value = bubble_length(bubble_radius, throat_radius)
    x = 0.5 * bubble_length_value / throat_radius
    xxc = x / 0.99

    if x <= 0.99:
        factor = 0.9798 * math.exp(-(2.2296 * xxc) - 2.7798 * xxc * xxc * xxc)
    else:
        base = 1.0 + 5.9207 * (xxc - 1.0)
        if base <= 0.0:
            return 0.0
        factor = 0.006539 / (base ** 1.4865)

    stokes_velocity = (2.0 / 9.0) * (bubble_radius * bubble_radius * g * drho / mu_l)
    return factor * stokes_velocity


def viscous_pressure(bubble_radius, throat_radius, bubble_velocity, mu_l, no_slip=None):
    if no_slip is None:
        no_slip = USE_NO_SLIP
    if bubble_radius <= 0.0 or throat_radius <= 0.0 or mu_l <= 0.0:
        return 0.0
    if bubble_velocity == 0.0:
        return 0.0

    bubble_length_value = bubble_length(bubble_radius, throat_radius)
    bubble_curvature_radius_value = bubble_curvature_radius(bubble_radius, throat_radius)
    if bubble_curvature_radius_value <= 0.0 or bubble_length_value <= 0.0:
        return 0.0

    x = 0.5 * bubble_length_value / throat_radius
    xxc = x / 0.99

    if x <= 0.99:
        pressure_factor = 347.3679 * math.exp(8.7187 * (xxc - 1.0))
    else:
        pressure_factor = 347.3679 + 1062.2212 * (xxc - 1.0) ** 0.7609

    scale = bubble_length_value * bubble_velocity * mu_l / (bubble_curvature_radius_value * bubble_curvature_radius_value)
    result = pressure_factor * scale
    return result if math.isfinite(result) else 0.0

# -----------------------------
# Helpers
# -----------------------------
def valid_pore(value):
    return not pd.isna(value)


def pore_index(value):
    return int(value) if valid_pore(value) else -1


def source_dt_for_step(step_rows, events_all, bottom_pore):
    if step_rows.empty:
        return 0.0

    dt = float(step_rows.iloc[0]["dt"])
    if "remainingTime" not in events_all.columns:
        return dt

    step = int(step_rows.iloc[0]["step"])
    detachment_rows = events_all[
        (events_all["step"] == step)
        & (events_all["event"] == "detached")
        & (events_all["fromPore"].apply(pore_index) == bottom_pore)
    ]

    if detachment_rows.empty:
        return dt

    remaining_time = pd.to_numeric(detachment_rows.iloc[0]["remainingTime"], errors="coerce")
    if pd.isna(remaining_time):
        return dt

    return max(0.0, dt - float(remaining_time))


def conductance_active_fraction(step_rows, events_all, bottom_pore):
    if step_rows.empty:
        return 0.0

    dt = float(step_rows.iloc[0]["dt"])
    if dt <= 0.0:
        return 1.0

    step = int(step_rows.iloc[0]["step"])
    detachment_rows = events_all[
        (events_all["step"] == step)
        & (events_all["event"] == "detached")
        & (events_all["fromPore"].apply(pore_index) == bottom_pore)
    ]

    if not detachment_rows.empty:
        return 1.0

    return max(0.0, min(1.0, source_dt_for_step(step_rows, events_all, bottom_pore) / dt))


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

throat_indices = set(range(len(selected_pores) - 1))

def event_uses_selected_network(ev):
    from_pore = ev.get("fromPore")
    to_pore = ev.get("toPore")
    from_throat = ev.get("fromThroat")
    to_throat = ev.get("toThroat")

    from_pore_ok = valid_pore(from_pore) and int(from_pore) in selected_pores
    to_pore_ok = valid_pore(to_pore) and int(to_pore) in selected_pores

    def throat_ok(value):
        if pd.isna(value):
            return False
        try:
            return int(float(value)) in throat_indices
        except (TypeError, ValueError):
            return False

    return from_pore_ok or to_pore_ok or throat_ok(from_throat) or throat_ok(to_throat)


events_all = events_all[events_all.apply(event_uses_selected_network, axis=1)].copy()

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

conductance_events = []
for _, group in moving_events2.groupby(["step", "bubbleId"], sort=False):
    changed_rows = group[group["event"] == "changed_throat"]
    if not changed_rows.empty:
        conductance_events.append(changed_rows.iloc[-1])
    else:
        moving_rows = group[group["event"] == "moving"]
        if not moving_rows.empty:
            conductance_events.append(moving_rows.iloc[-1])

conductance_events = pd.DataFrame(conductance_events).reset_index(drop=True)

for _, ev in moving_events2.iterrows():
    if ev["velocity"] <= 0.0:
        continue

    step = ev["step"]
    throat = int(ev["fromThroat"])
    rb = ev["radius"]
    ub = ev["velocity"]

    pressure_velocity = buoyancy_velocity(
        bubble_radius=rb,
        throat_radius=r_t,
        g=0.0,
        drho=rho_w - rho_g,
        mu_l=mu_w,
    )
    dp_visc = viscous_pressure(
        bubble_radius=rb,
        throat_radius=r_t,
        bubble_velocity=pressure_velocity,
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

    if ev["event"] == "changed_throat" and not pd.isna(ev["fromThroat"]):
        return int(ev["fromThroat"])

    if not pd.isna(ev["fromThroat"]):
        return int(ev["fromThroat"])

    return None


for _, ev in conductance_events.iterrows():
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

    step_rows = df[df["step"] == step]
    step_dt = float(step_rows.iloc[0]["dt"]) if not step_rows.empty else 0.0
    active_fraction = conductance_active_fraction(step_rows, events_all, bottom_pore)
    effective_ratio = 1.0 + (cr - 1.0) * active_fraction

    throat_conductance_ratio_by_step[step][throat] *= effective_ratio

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

    pressure_velocity = buoyancy_velocity(
        bubble_radius=rb,
        throat_radius=r_t,
        g=0.0,
        drho=rho_w - rho_g,
        mu_l=mu_w,
    )
    dp_visc = viscous_pressure(
        bubble_radius=rb,
        throat_radius=r_t,
        bubble_velocity=pressure_velocity,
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


df["analyticalFluxTotal"] = (df["analyticalFlux"] + df["analyticalPressureFlux"])

# -----------------------------
# Print deviations for flux and pressure
# -----------------------------
flux_tol = 1e-20
pressure_tol = 1e-15
print("\nDeviation summary for pressure/flux comparison:")
print("pore | step | time [ms] | wettingFlux [m^3/s] | analyticalFluxTotal [m^3/s] | Δflux [m^3/s] | Δflux [%] | pW [Pa] | pW_reconstructed [Pa] | Δp [Pa] | Δp [%]")
print("-" * 240)

max_abs_flux_diff = None
max_abs_pressure_diff = None
max_abs_flux_pct_diff = None
max_abs_pressure_pct_diff = None
max_abs_flux_diff_row = None
max_abs_pressure_diff_row = None

for pore in selected_pores:
    pore_rows = df[
        (df["poreDofIdx"] == pore)
        & ((df["wettingFlux"].abs() > flux_tol) | (df["analyticalFluxTotal"].abs() > flux_tol) | (df["pW"].abs() > pressure_tol) | (df["pW_reconstructed"].abs() > pressure_tol))
    ].copy()

    for _, row in pore_rows.iterrows():
        flux_diff = row["wettingFlux"] - row["analyticalFluxTotal"]
        pressure_diff = row["pW"] - row["pW_reconstructed"]

        flux_ref = abs(row["wettingFlux"])
        pressure_ref = abs(row["pW"])

        flux_pct = None if flux_ref <= flux_tol else 100.0 * abs(flux_diff) / flux_ref
        pressure_pct = None if pressure_ref <= pressure_tol else 100.0 * abs(pressure_diff) / pressure_ref

        flux_pct_str = "n/a" if flux_pct is None else f"{flux_pct:8.3f}"
        pressure_pct_str = "n/a" if pressure_pct is None else f"{pressure_pct:8.3f}"

        if max_abs_flux_diff is None or abs(flux_diff) > max_abs_flux_diff:
            max_abs_flux_diff = abs(flux_diff)
            max_abs_flux_diff_row = row

        if max_abs_pressure_diff is None or abs(pressure_diff) > max_abs_pressure_diff:
            max_abs_pressure_diff = abs(pressure_diff)
            max_abs_pressure_diff_row = row

        if max_abs_flux_pct_diff is None or (flux_pct is not None and flux_pct > max_abs_flux_pct_diff):
            max_abs_flux_pct_diff = flux_pct

        if max_abs_pressure_pct_diff is None or (pressure_pct is not None and pressure_pct > max_abs_pressure_pct_diff):
            max_abs_pressure_pct_diff = pressure_pct

        print(
            f"{int(pore):>4} | {int(row['step']):>4} | {row['time']*1e3:>8.3f} | "
            f"{row['wettingFlux']:>16.6e} | {row['analyticalFluxTotal']:>16.6e} | {flux_diff:>11.6e} | {flux_pct_str:>8} | "
            f"{row['pW']:>10.6e} | {row['pW_reconstructed']:>16.6e} | {pressure_diff:>11.6e} | {pressure_pct_str:>8}"
        )

print("\nLargest deviations:")
if max_abs_flux_diff_row is not None:
    flux_pct_str = "n/a" if max_abs_flux_pct_diff is None else f"{max_abs_flux_pct_diff:.3f}%"
    print(
        f"  max |Δflux| = {max_abs_flux_diff:.6e} ({flux_pct_str}) at pore {int(max_abs_flux_diff_row['poreDofIdx'])}, "
        f"step {int(max_abs_flux_diff_row['step'])}, time {max_abs_flux_diff_row['time']*1e3:.3f} ms"
    )
else:
    print("  max |Δflux| = none")

if max_abs_pressure_diff_row is not None:
    pressure_pct_str = "n/a" if max_abs_pressure_pct_diff is None else f"{max_abs_pressure_pct_diff:.3f}%"
    print(
        f"  max |Δpressure| = {max_abs_pressure_diff:.6e} ({pressure_pct_str}) at pore {int(max_abs_pressure_diff_row['poreDofIdx'])}, "
        f"step {int(max_abs_pressure_diff_row['step'])}, time {max_abs_pressure_diff_row['time']*1e3:.3f} ms"
    )
else:
    print("  max |Δpressure| = none")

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

axes[-1].set_xlim(0, 220e-3)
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