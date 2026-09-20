# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Plot and validate bubble transport through constricted throats for test 8."""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys
from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import FuncFormatter

TEST_DIR = Path(__file__).resolve().parent
APP_DIR = TEST_DIR.parent
REPO_ROOT = APP_DIR.parents[1]
base_path = REPO_ROOT / "build-cmake/appl/pnm-bubbles"

sys.path.insert(0, str(APP_DIR / "python"))
import bubblemodel_noslip

# -----------------------------
# Configuration
# -----------------------------
rho_g = 1.156
rho_w = 983.19

mu_w = 4.656e-4
mu_g = 2.253e-5

g = 9.81 * 20.0  # TEST 8: gForce = 10

# -----------------------------
# Hydraulic/throat properties for TEST 8
# -----------------------------
import numpy as np

mu_w = 4.656e-4

# Test 8 throat constriction:
# throat 0: pore 0 -> pore 1
# throat 1: pore 1 -> pore 2
# throat 2: pore 2 -> pore 3
throat_radii = np.array([70e-6, 60e-6, 50e-6])
throat_lengths = np.array([3e-4, 3e-4, 3e-4])

P_bottom = 10.0
P_top = 0.0

def throat_conductance_square(r, L, mu):
    A = (2.0 * r) * (2.0 * r)
    return (0.5623 / 16.0) * (A * A / (mu * L))

throat_base_conductance = np.array([
    throat_conductance_square(r, L, mu_w)
    for r, L in zip(throat_radii, throat_lengths)
])

pore_csv = base_path / "pore_body_timeseries.csv"
event_csv = base_path / "bubble_pore_events.csv"

selected_pores = [0, 1, 2, 3]

events_to_plot = [
    #"created",
    "detached",
    "changed_pore",
    #"changed_throat",
    "merged",
    "dissolved",
    "exited",
    "stuck",
]

pore_styles = {
    0: {"label": "Pore 1", "color": "C0", "marker": "o", "markersize": 6},
    1: {"label": "Pore 2", "color": "C1", "marker": "s", "markersize": 5},
    2: {"label": "Pore 3", "color": "C2", "marker": "^", "markersize": 6},
    3: {"label": "Pore 4", "color": "C4", "marker": "v", "markersize": 6},

}

event_styles = {
    "created":        {"color": "k", "label": "Created bubble", "linestyle": "-", "marker": "none"},
    "detached":        {"color": "k", "label": "Detached", "linestyle": "-", "marker": "none"},
    "changed_pore":   {"color": "k", "label": "Changed pore", "linestyle": "-.", "marker": "none"},
    "changed_throat": {"color": "k", "label": "Changed throat", "linestyle": "--", "marker": "none"},
    "merged":         {"color": "k", "label": "Merged", "linestyle": "-.", "marker": "none"},
    "dissolved":      {"color": "k", "label": "Dissolved", "linestyle": ":", "marker": "none"},
    "exited":         {"color": "k", "label": "Exited", "linestyle": ":", "marker": "none"},
    "stuck":         {"color": "k", "label": "Stuck", "linestyle": "--", "marker": "none"},
}

bubble_styles = {
    0: {"label": "Bubble 1", "color": "C8", "marker": "<", "linestyle": "--"},
    1: {"label": "Bubble 2", "color": "C9", "marker": "^", "linestyle": "--"},
    2: {"label": "Bubble 3", "color": "C7", "marker": ">", "linestyle": "--"},
    3: {"label": "Bubble 4", "color": "C10", "marker": "v", "linestyle": "--"},
}

fields = [
    ("flux", "Wetting volumetric flux [m³/s]"),
    ("velocity", "Bubble velocity [m/s]"),
]


# -----------------------------
# Helpers
# -----------------------------
def event_current_throat(ev):
    # A changed-throat or stuck event stores the bubble in toThroat.
    if ev["event"] in ["changed_throat", "stuck"] and not pd.isna(ev["toThroat"]):
        return int(ev["toThroat"])

    # For cross-throat merges, toThroat is the surviving throat.
    if ev["event"] == "merged" and not pd.isna(ev["toThroat"]):
        return int(ev["toThroat"])

    if not pd.isna(ev["fromThroat"]):
        return int(ev["fromThroat"])

    return None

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

events_all_raw["_eventOrder"] = np.arange(len(events_all_raw))

df = df.sort_values(["poreDofIdx", "time"])
events_all_raw = events_all_raw.sort_values(
    ["time", "_eventOrder"],
    kind="mergesort",
)

df = df.sort_values(["poreDofIdx", "time"])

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
# Bubble hydraulic state per throat and step
#
# Match ParticleAlgorithm::constructBubbleThroatState_():
#
#   all detached bubbles:
#       -> contribute excess length / conductance reduction
#
#   moving detached bubbles:
#       -> additionally contribute viscous pressure
#
#   stuck detached bubbles:
#       -> NO viscous pressure
#
# A stuck state persists until the bubble becomes mobile, dissolves,
# exits, etc.
# -----------------------------
df["analyticalPressureFlux"] = 0.0

throat_pairs = list(zip(selected_pores[:-1], selected_pores[1:]))
n_throats = len(throat_pairs)
plotted_steps = sorted(df["step"].unique())


# -----------------------------
# Final freely-moving state in each step
# -----------------------------
moving_events2 = (
    events_all_raw[
        events_all_raw["event"].isin([
            "detached",
            "moving",
            "changed_throat",
            "changed_pore",
        ])
    ]
    .assign(
        _statePriority=lambda d: d["event"].map({
            "detached": 0,
            "changed_throat": 1,
            "moving": 2,
            "changed_pore": 3,
        }).fillna(-1)
    )
    .sort_values(
        ["step", "bubbleId", "_statePriority", "time", "_eventOrder"],
        kind="mergesort",
    )
    .groupby(["step", "bubbleId"], as_index=False)
    .tail(1)
    .drop(columns=["_statePriority"])
    .copy()
)


# Terminal bubbles must not contribute to the final hydraulic state.
terminal_keys = set(
    events_all_raw.loc[
        events_all_raw["event"].isin(["dissolved", "exited"]),
        ["step", "bubbleId"],
    ].itertuples(index=False, name=None)
)

moving_events2 = moving_events2[
    ~moving_events2[["step", "bubbleId"]]
    .apply(tuple, axis=1)
    .isin(terminal_keys)
].copy()


# -----------------------------
# Persistent stuck states
# -----------------------------
#
# A stuck event is only emitted when the Stuck event is applied.
# If the bubble remains stuck in subsequent physical timesteps,
# ParticleAlgorithm does not emit another Stuck event.
#
# Therefore the Python reconstruction must explicitly carry the
# stuck state forward.
# -----------------------------
active_stuck = {}
stuck_state_by_step = {}

state_events = (
    events_all_raw[
        events_all_raw["event"].isin([
            "created",
            "detached",
            "moving",
            "changed_throat",
            "changed_pore",
            "merged",
            "stuck",
            "dissolved",
            "exited",
        ])
    ]
    .sort_values(
        ["step", "time", "_eventOrder"],
        kind="mergesort",
    )
    .copy()
)

all_state_steps = sorted(
    set(state_events["step"].dropna().unique())
    | set(plotted_steps)
)

for step in all_state_steps:
    step_events = state_events[state_events["step"] == step]

    for _, ev in step_events.iterrows():
        if pd.isna(ev["bubbleId"]):
            continue

        bubble_id = int(ev["bubbleId"])
        event = ev["event"]

        if event == "stuck":
            throat = event_current_throat(ev)

            if throat is None:
                continue

            active_stuck[bubble_id] = {
                "bubbleId": bubble_id,
                "throat": throat,
                "volume": ev["volume"],
                "radius": ev["radius"],
            }

        elif event in [
            "created",
            "detached",
            "moving",
            "changed_throat",
            "changed_pore",
        ]:
            # If a previously-stuck bubble starts moving again,
            # ParticleAlgorithm sets pd.stuck = false and then emits
            # a Moving event.
            active_stuck.pop(bubble_id, None)

        elif event == "merged":
            # In the C++ merge logic, an existing stuck bubble wins
            # as the survivor/anchor. Therefore if this survivor was
            # already stuck, it remains stuck but its volume changes.
            if bubble_id in active_stuck:
                state = active_stuck[bubble_id]

                throat = event_current_throat(ev)
                if throat is not None:
                    state["throat"] = throat

                if not pd.isna(ev["volume"]):
                    state["volume"] = ev["volume"]

                if "radius" in ev and not pd.isna(ev["radius"]):
                    state["radius"] = ev["radius"]

        elif event in ["dissolved", "exited"]:
            active_stuck.pop(bubble_id, None)

    if step in plotted_steps:
        stuck_state_by_step[step] = {
            bubble_id: state.copy()
            for bubble_id, state in active_stuck.items()
        }


# If a bubble finishes this step stuck, discard any earlier Moving
# state from that same step.
stuck_keys = {
    (step, bubble_id)
    for step, states in stuck_state_by_step.items()
    for bubble_id in states
}

if not moving_events2.empty:
    moving_events2 = moving_events2[
        ~moving_events2[["step", "bubbleId"]]
        .apply(tuple, axis=1)
        .isin(stuck_keys)
    ].copy()


# -----------------------------
# Excess length / conductance reduction
# -----------------------------
#
# IMPORTANT:
# This follows the actual C++ implementation:
#
#     E_total = sum(E_i)
#     conductanceRatio = L / (L + E_total)
#
# Do NOT multiply individual conductance ratios.
# -----------------------------
throat_excess_length_by_step = {
    step: np.zeros(n_throats)
    for step in plotted_steps
}

throat_conductance_ratio_by_step = {
    step: np.ones(n_throats)
    for step in plotted_steps
}


def radius_from_values(radius, volume):
    if not pd.isna(radius):
        return float(radius)

    if pd.isna(volume):
        return None

    return (3.0 * float(volume) / (4.0 * np.pi))**(1.0 / 3.0)


def add_bubble_conductance_reduction(step, throat, rb):
    if step not in throat_excess_length_by_step:
        return

    if throat < 0 or throat >= n_throats:
        return

    L = throat_lengths[throat]

    # We can recover excess length exactly from the single-bubble
    # conductance ratio:
    #
    #     cr = L/(L + E)
    #  => E = L*(1/cr - 1)
    cr_single = bubblemodel_noslip.conductance_ratio(
        bubble_radius=rb,
        throat_radius=throat_radii[throat],
        throat_length=L,
    )

    if (
        not np.isfinite(cr_single)
        or cr_single <= 0.0
        or cr_single > 1.0
    ):
        raise ValueError(
            f"Invalid single-bubble conductance ratio "
            f"at step={step}, throat={throat}: {cr_single}"
        )

    excess_length = L * (1.0 / cr_single - 1.0)

    throat_excess_length_by_step[step][throat] += excess_length


# Moving bubbles reduce conductance.
for _, ev in moving_events2.iterrows():
    step = ev["step"]

    throat = event_current_throat(ev)
    if throat is None:
        continue

    rb = radius_from_values(ev["radius"], ev["volume"])
    if rb is None:
        continue

    add_bubble_conductance_reduction(
        step,
        throat,
        rb,
    )


# Stuck bubbles reduce conductance in exactly the same way.
for step, states in stuck_state_by_step.items():
    for bubble_id, state in states.items():
        throat = state["throat"]

        rb = radius_from_values(
            state["radius"],
            state["volume"],
        )

        if rb is None:
            continue

        add_bubble_conductance_reduction(
            step,
            throat,
            rb,
        )


# Convert accumulated excess lengths to the combined throat ratio.
for step in plotted_steps:
    for throat in range(n_throats):
        L = throat_lengths[throat]
        E = throat_excess_length_by_step[step][throat]

        cr = L / (L + E)

        if (
            not np.isfinite(cr)
            or cr <= 0.0
            or cr > 1.0
        ):
            raise ValueError(
                f"Invalid combined conductance ratio "
                f"at step={step}, throat={throat}: {cr}"
            )

        throat_conductance_ratio_by_step[step][throat] = cr


# -----------------------------
# Viscous pressure drops
#
# Match:
#
#     if (!pd.stuck)
#         viscousPressureDrop += ...
#
# Therefore ONLY freely-moving bubbles contribute here.
# -----------------------------
throat_viscous_pressure_by_step = {
    step: np.zeros(n_throats)
    for step in plotted_steps
}

for _, ev in moving_events2.iterrows():
    step = ev["step"]

    if step not in throat_viscous_pressure_by_step:
        continue

    throat = event_current_throat(ev)
    if throat is None:
        continue

    if throat < 0 or throat >= n_throats:
        continue

    rb = radius_from_values(
        ev["radius"],
        ev["volume"],
    )

    if rb is None:
        continue

    dp_visc = bubblemodel_noslip.viscous_pressure(
        bubble_radius=rb,
        throat_radius=throat_radii[throat],
        gravity_along_throat=g,
        density_difference=rho_w - rho_g,
    )

    throat_viscous_pressure_by_step[step][throat] += dp_visc

# -----------------------------
# Analytical flux: pressure-driven background
# with fixed boundary pressures and buoyancy-viscous pressure boost
# -----------------------------
df["pW_dynamic_reconstructed"] = 0.0

for step in sorted(df["step"].unique()):
    conductance_ratios = throat_conductance_ratio_by_step.get(
        step,
        np.ones(n_throats)
    )

    g_eff = throat_base_conductance * conductance_ratios

    if np.any(g_eff <= 0.0):
        raise ValueError(f"Non-positive conductance at step {step}: {g_eff}")

    R = 1.0 / g_eff
    R_total = np.sum(R)

    dp_visc = throat_viscous_pressure_by_step.get(
        step,
        np.zeros(n_throats)
    )

    # Bubble buoyancy-viscous pressure is an internal driving pressure.
    # Boundaries remain fixed: pore 0 = 10 Pa, pore 3 = 0 Pa.
    Q_pressure = (P_bottom - P_top + np.sum(dp_visc)) / R_total

    # Reconstruct internal dynamic pressures.
    # For throat i:
    # Q = g_i * ((P_i - P_{i+1}) + dp_visc_i)
    # so:
    # P_{i+1} = P_i - Q/g_i + dp_visc_i
    P_dynamic = {selected_pores[0]: P_bottom}

    P = P_bottom
    for i, (p0, p1) in enumerate(throat_pairs):
        P = P - Q_pressure * R[i] + dp_visc[i]
        P_dynamic[p1] = P

    # Enforce fixed top boundary exactly
    P_dynamic[selected_pores[-1]] = P_top

    for pore, Pdyn in P_dynamic.items():
        mask = (df["step"] == step) & (df["poreDofIdx"] == pore)
        df.loc[mask, "pW_dynamic_reconstructed"] = Pdyn

    for p0, p1 in throat_pairs:
        add_to_pore(df, step, p0, "analyticalPressureFlux", -Q_pressure)
        add_to_pore(df, step, p1, "analyticalPressureFlux",  Q_pressure)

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


# Total reconstructed wetting flux:
# pressure-driven through-network contribution
# + local bubble counterflux from changed_pore events.
df["analyticalFluxTotal"] = (
    df["analyticalPressureFlux"] + df["analyticalFlux"]
)

# -----------------------------
# Reconstructed-data deviation summaries
# -----------------------------
volume_tol = 1e-25
flux_tol = 1e-20

volume_rows = df[
    (df["bubbleVolume"].abs() > volume_tol)
    | (df["analyticalBubbleVolume"].abs() > volume_tol)
].copy()
volume_rows["volumeError"] = (
    volume_rows["bubbleVolume"] - volume_rows["analyticalBubbleVolume"]
)
volume_rows["volumeErrorPercent"] = np.where(
    volume_rows["bubbleVolume"].abs() > volume_tol,
    100.0 * volume_rows["volumeError"].abs() / volume_rows["bubbleVolume"].abs(),
    np.nan,
)

print("\nBubble-volume deviation summary:")
print(
    "pore | step | time [ms] | volume [m^3] | "
    "reconstructed volume [m^3] | Delta volume [m^3] | Delta volume [%]"
)
print("-" * 130)
for _, row in volume_rows.iterrows():
    error_percent = row["volumeErrorPercent"]
    error_percent_str = "n/a" if pd.isna(error_percent) else f"{error_percent:8.3f}"
    print(
        f"{int(row['poreDofIdx']):>4} | {int(row['step']):>4} | "
        f"{row['time']*1e3:>8.3f} | {row['bubbleVolume']:>13.6e} | "
        f"{row['analyticalBubbleVolume']:>23.6e} | {row['volumeError']:>17.6e} | "
        f"{error_percent_str:>14}"
    )

flux_rows = df[
    (df["wettingFlux"].abs() > flux_tol)
    | (df["analyticalFluxTotal"].abs() > flux_tol)
].copy()
flux_rows["fluxError"] = flux_rows["wettingFlux"] - flux_rows["analyticalFluxTotal"]
flux_rows["fluxErrorPercent"] = np.where(
    flux_rows["wettingFlux"].abs() > flux_tol,
    100.0 * flux_rows["fluxError"].abs() / flux_rows["wettingFlux"].abs(),
    np.nan,
)

print("\nWetting-flux deviation summary:")
print(
    "pore | step | time [ms] | flux [m^3/s] | "
    "reconstructed flux [m^3/s] | Delta flux [m^3/s] | Delta flux [%]"
)
print("-" * 130)
for _, row in flux_rows.iterrows():
    error_percent = row["fluxErrorPercent"]
    error_percent_str = "n/a" if pd.isna(error_percent) else f"{error_percent:8.3f}"
    print(
        f"{int(row['poreDofIdx']):>4} | {int(row['step']):>4} | "
        f"{row['time']*1e3:>8.3f} | {row['wettingFlux']:>13.6e} | "
        f"{row['analyticalFluxTotal']:>22.6e} | {row['fluxError']:>18.6e} | "
        f"{error_percent_str:>12}"
    )

largest_volume_deviation = None
if not volume_rows.empty:
    worst_volume_row = volume_rows.loc[volume_rows["volumeError"].abs().idxmax()]
    error_percent = worst_volume_row["volumeErrorPercent"]
    error_percent_str = "n/a" if pd.isna(error_percent) else f"{error_percent:.6e}%"
    largest_volume_deviation = (
        "Largest bubble-volume deviation: "
        f"|Delta volume|={abs(worst_volume_row['volumeError']):.6e} "
        f"({error_percent_str}) at pore {int(worst_volume_row['poreDofIdx'])}, "
        f"step {int(worst_volume_row['step'])}, "
        f"time {worst_volume_row['time']*1e3:.3f} ms"
    )

largest_flux_deviation = None
if not flux_rows.empty:
    worst_flux_row = flux_rows.loc[flux_rows["fluxError"].abs().idxmax()]
    error_percent = worst_flux_row["fluxErrorPercent"]
    error_percent_str = "n/a" if pd.isna(error_percent) else f"{error_percent:.6e}%"
    largest_flux_deviation = (
        "Largest wetting-flux deviation: "
        f"|Delta flux|={abs(worst_flux_row['fluxError']):.6e} "
        f"({error_percent_str}) at pore {int(worst_flux_row['poreDofIdx'])}, "
        f"step {int(worst_flux_row['step'])}, "
        f"time {worst_flux_row['time']*1e3:.3f} ms"
    )

# -----------------------------
# Velocity events for plotting
# Keep only the last velocity-bearing event per bubble per timestep
# -----------------------------
velocity_events = (
    events_all_raw[
        (events_all_raw["step"] > 1)
        & events_all_raw["velocity"].notna()
        & (events_all_raw["event"].isin(["detached", "moving", "changed_throat"]))
    ]
    .sort_values(["step", "bubbleId", "time", "_eventOrder"], kind="mergesort")
    .groupby(["step", "bubbleId"], as_index=False, sort=False)
    .tail(1)
    .copy()
)

# Drop terminal velocity points for bubbles that exit in the same step.
if not velocity_events.empty:
    velocity_events = velocity_events[
        ~velocity_events[["step", "bubbleId"]]
        .apply(tuple, axis=1)
        .isin(terminal_keys)
    ].copy()

# -----------------------------
# Add persistent stuck bubbles to velocity plot at u = 0
# -----------------------------
step_time = (
    df.groupby("step")["time"]
    .first()
    .to_dict()
)

stuck_velocity_rows = []

for step, states in stuck_state_by_step.items():
    if step not in step_time:
        continue

    for bubble_id in states:
        stuck_velocity_rows.append({
            "step": step,
            "bubbleId": bubble_id,
            "time": step_time[step],
            "velocity": 0.0,
        })

if stuck_velocity_rows:
    stuck_velocity_events = pd.DataFrame(stuck_velocity_rows)

    velocity_events = pd.concat(
        [
            velocity_events,
            stuck_velocity_events,
        ],
        ignore_index=True,
        sort=False,
    )

    velocity_events = velocity_events.sort_values(
        ["bubbleId", "time"],
        kind="mergesort",
    )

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
                markersize=style["markersize"],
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
    # ax.grid(True, alpha=0.25)

# x-axis: s -> ms
axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{1e3*x:.0f}"))

axes[-1].set_xlabel(r"Time [$\mathrm{ms}$]", fontsize=12)
axes[0].set_ylabel(r"Flux in/out [$\mathrm{m}^3/\mathrm{s}$]", fontsize=12)
axes[1].set_ylabel(r"Bubble velocity [$\mathrm{m/s}$]", fontsize=12)

axes[-1].set_xlim(0, 0.06)
axes[0].set_ylim(-3.3e-10, 3.3e-10)
axes[1].set_ylim(0.0, 0.03)

axes[0].set_yticks([
    -3e-10,
    -2e-10,
    -1e-10,
    0.0,
    1e-10,
    2e-10,
    3e-10,
])

axes[1].set_yticks([
    0.0,
    0.01,
    0.02,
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
if "velocity_events" in locals() and not velocity_events.empty:
    for bubble_id in sorted(
        velocity_events["bubbleId"].dropna().unique()
    ):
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

        marker_handle = Line2D(
            [0], [0],
            color=style["color"],
            marker=style["marker"],
            linestyle="none",
            markersize=6,
        )

        line_handle = Line2D(
            [0], [0],
            color=style["color"],
            marker="none",
            linestyle=style["linestyle"],
            linewidth=1.7,
        )

        bubble_handles.append((marker_handle, line_handle))
        bubble_labels.append(style["label"])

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
    bbox_to_anchor=(1.0, 1.05),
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
    bbox_to_anchor=(1.0, 0.5),
    fontsize=12,
    title_fontsize=12,
    handlelength=4.0,
)

if largest_volume_deviation is not None:
    print(largest_volume_deviation)
if largest_flux_deviation is not None:
    print(largest_flux_deviation)

plt.tight_layout()
plt.savefig("/mnt/c/Users/Kristoffer/Pictures/paper2/plot_test8.png", dpi=300)
plt.show()
