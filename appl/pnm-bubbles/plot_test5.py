import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import FuncFormatter

# -----------------------------
# Configuration
# -----------------------------
rho_g = 1.156
rho_w = 983.19
mu_w = 4.656e-4
r_t = 70e-6
g = 9.81 * 50.0

base_path = Path("../../build-cmake/appl/pnm-bubbles")
pore_csv = base_path / "pore_body_timeseries.csv"
event_csv = base_path / "bubble_pore_events.csv"

selected_pores = [0, 1, 2, 3, 4, 5]

events_to_plot = [
    #"created",
    "detached",
    #"changed_pore",
    #"changed_throat",
    "merged",
    "dissolved",
    "exited",
]

pore_styles = {
    0: {"label": "Pore 1", "color": "C0", "marker": "o", "markersize": 7},
    1: {"label": "Pore 2", "color": "C1", "marker": "s", "markersize": 4},
    2: {"label": "Pore 1a", "color": "C5", "marker": "<", "markersize": 6},
    3: {"label": "Pore 2a", "color": "C6", "marker": "^", "markersize": 6},
    4: {"label": "Pore 3", "color": "C2", "marker": ">", "markersize": 6},
    5: {"label": "Pore 4", "color": "C4", "marker": "v", "markersize": 6},
}

event_styles = {
    "created":        {"color": "k", "label": "Created bubble", "linestyle": "-", "marker": "none"},
    "detached":        {"color": "k", "label": "Detached", "linestyle": "-", "marker": "none"},
    "changed_pore":   {"color": "k", "label": "Changed pore", "linestyle": "-.", "marker": "none"},
    "changed_throat": {"color": "k", "label": "Changed throat", "linestyle": "--", "marker": "none"},
    "merged":         {"color": "k", "label": "Merged", "linestyle": "-.", "marker": "none"},
    #"dissolved":      {"color": "k", "label": "Dissolved", "linestyle": "--", "marker": "d"},
    "exited":         {"color": "k", "label": "Exited", "linestyle": ":", "marker": "none"},
}

bubble_styles = {
    0: {"label": "Bubble 1", "color": "C8", "marker": "<", "linestyle": "--"},
    1: {"label": "Bubble 2", "color": "C9", "marker": "^", "linestyle": "--"},
    2: {"label": "Bubble 3", "color": "C7", "marker": ">", "linestyle": "--"},
    3: {"label": "Bubble 4", "color": "C10", "marker": "v", "linestyle": "--"},
}

fields = [
    #("flux", "Wetting volumetric flux [m³/s]"),
    ("bubbleVolume", "Bubble volume [m³]"),
    ("velocity", "Bubble velocity [m/s]"),
]

network_vertices = np.array([
    (-2.12132e-4, 0.0, 0.0),
    ( 2.12132e-4, 0.0, 0.0),
    (-2.12132e-4, 0.0, 3e-4),
    ( 2.12132e-4, 0.0, 3e-4),
    (0.0,         0.0, 5.12132e-4),
    (0.0,         0.0, 8.12132e-4),
])
network_throats = [(0, 2), (1, 3), (2, 4), (3, 4), (4, 5)]

def throat_radius_from_area(area):
    if pd.isna(area) or area <= 0.0:
        return r_t
    return 0.5 * np.sqrt(float(area))


def throat_gravity_alignment(throat):
    pore_s0, pore_s1 = network_throats[throat]
    direction = network_vertices[pore_s1] - network_vertices[pore_s0]
    return g * abs(direction[2]) / np.linalg.norm(direction)


def bubble_length(bubble_radius, throat_radius):
    effective_throat_radius = 0.99 * throat_radius
    if bubble_radius <= effective_throat_radius:
        return 2.0 * bubble_radius

    x = bubble_radius / effective_throat_radius
    factor = 1.74744542 - 2.96929401*x + 2.21788023*x*x
    return 2.0 * factor * effective_throat_radius


def advection_velocity(bubble_radius, throat_radius, wetting_velocity):
    bubble_length_value = bubble_length(bubble_radius, throat_radius)
    x = 0.5 * bubble_length_value / throat_radius
    xxc = x / 0.99

    if x <= 0.99:
        factor = 1.1507 + 0.9372 * (1.0 - xxc**1.6378)
    else:
        shifted_coordinate = (xxc - 1.0) / 0.01651
        factor = 1.1507 * (
            0.8985 + (1.0 - 0.8985) * np.exp(-(shifted_coordinate**0.6620))
        )

    return factor * wetting_velocity


def buoyancy_velocity(bubble_radius, throat_radius, gravity_alignment):
    bubble_length_value = bubble_length(bubble_radius, throat_radius)
    x = 0.5 * bubble_length_value / throat_radius
    xxc = x / 0.99

    if x <= 0.99:
        factor = 0.9798 * np.exp(-2.2296 * xxc - 2.7798 * xxc**3)
    else:
        factor = 0.006539 / (1.0 + 5.9207 * (xxc - 1.0))**1.4865

    stokes_velocity = (
        (2.0 / 9.0) * bubble_radius**2 * gravity_alignment * (rho_w - rho_g) / mu_w
    )
    return factor * stokes_velocity


def expected_bubble_velocity(bubble_radius, throat_radius, wetting_velocity, gravity_alignment):
    return (
        advection_velocity(bubble_radius, throat_radius, wetting_velocity)
        + buoyancy_velocity(bubble_radius, throat_radius, gravity_alignment)
    )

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
movement_events = (events_all[events_all["event"] == "changed_pore"
    ].sort_values(["step", "time"])
)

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
# Bubble-volume deviation summary
# -----------------------------
volume_tol = 1e-25
largest_volume_deviation = None
largest_velocity_deviation = None
valid_volume_rows = df[
    (df["bubbleVolume"].abs() > volume_tol)
    | (df["analyticalBubbleVolume"].abs() > volume_tol)
].copy()
valid_volume_rows["volumeError"] = (
    valid_volume_rows["bubbleVolume"]
    - valid_volume_rows["analyticalBubbleVolume"]
)
valid_volume_rows["volumeErrorPercent"] = np.where(
    valid_volume_rows["bubbleVolume"].abs() > volume_tol,
    100.0 * valid_volume_rows["volumeError"].abs()
    / valid_volume_rows["bubbleVolume"].abs(),
    np.nan,
)

print("\nBubble-volume deviation summary:")
print(
    "pore | step | time [ms] | volume [m^3] | "
    "model volume [m^3] | Δvolume [m^3] | Δvolume [%]"
)
print("-" * 125)
for _, row in valid_volume_rows.iterrows():
    error_percent = row["volumeErrorPercent"]
    error_percent_str = "n/a" if pd.isna(error_percent) else f"{error_percent:8.3f}"
    print(
        f"{int(row['poreDofIdx']):>4} | {int(row['step']):>4} | "
        f"{row['time']*1e3:>8.3f} | {row['bubbleVolume']:>13.6e} | "
        f"{row['analyticalBubbleVolume']:>19.6e} | {row['volumeError']:>14.6e} | "
        f"{error_percent_str:>12}"
    )

if not valid_volume_rows.empty:
    worst_volume_row = valid_volume_rows.loc[
        valid_volume_rows["volumeError"].abs().idxmax()
    ]
    worst_percent = worst_volume_row["volumeErrorPercent"]
    worst_percent_str = "n/a" if pd.isna(worst_percent) else f"{worst_percent:.3f}%"
    largest_volume_deviation = (
        "Largest bubble-volume deviation: "
        f"|Δvolume|={abs(worst_volume_row['volumeError']):.6e} "
        f"({worst_percent_str}) at pore {int(worst_volume_row['poreDofIdx'])}, "
        f"step {int(worst_volume_row['step'])}, "
        f"time {worst_volume_row['time']*1e3:.3f} ms"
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
        markersize = style["markersize"]

        if field == "flux":
            ax.plot(
                d["time"],
                d["wettingFlux"],
                marker=marker,
                markersize=markersize,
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
                markersize=markersize,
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
                & events_all_raw["radius"].notna()
                & events_all_raw["fromThroat"].notna()
            ].sort_values(["step", "bubbleId", "time"]).groupby(
                ["step", "bubbleId"], sort=False
            ).tail(1).copy()

            throat_df = pd.read_csv(base_path / "throat_flux_timeseries.csv")
            particle_flux = (
                throat_df[throat_df["state"] == "particle"]
                .sort_values(["step", "throatIdx"])
                .groupby(["step", "throatIdx"], as_index=False)
                .tail(1)
            )

            velocity_events = velocity_events.merge(
                particle_flux[
                    ["step", "throatIdx", "wettingVelocityS0ToS1", "throatArea"]
                ],
                left_on=["step", "fromThroat"],
                right_on=["step", "throatIdx"],
                how="left",
            )
            velocity_events["throatRadius"] = velocity_events["throatArea"].apply(
                throat_radius_from_area
            )
            velocity_events["expectedVelocity"] = velocity_events.apply(
                lambda event: expected_bubble_velocity(
                    bubble_radius=event["radius"],
                    throat_radius=event["throatRadius"],
                    wetting_velocity=event["wettingVelocityS0ToS1"],
                    gravity_alignment=throat_gravity_alignment(int(event["fromThroat"])),
                ) if pd.notna(event["wettingVelocityS0ToS1"]) else np.nan,
                axis=1,
            )

            velocity_tol = 1e-15
            valid_velocity_events = velocity_events[
                velocity_events["expectedVelocity"].notna()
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

                ax.plot(
                    dv["time"],
                    dv["expectedVelocity"],
                    linestyle="--",
                    linewidth=1.7,
                    color=style["color"],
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
axes[0].set_ylabel(r"Bubble volume [$\mathrm{m^3}$]", fontsize=12)
axes[1].set_ylabel(r"Bubble velocity [$\mathrm{m/s}$]", fontsize=12)

axes[-1].set_xlim(0, 30e-3)
axes[0].set_ylim(0, 7e-14)
axes[1].set_ylim(0.03, 0.06)

axes[0].set_yticks([
    0,
    2e-14,
    4e-14,
    6e-14,
])

axes[1].set_yticks([
    0.03,
    0.04,
    0.05,
    0.06,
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
    bbox_to_anchor=(1.0, 0.5),
    fontsize=12,
    title_fontsize=12,
    handlelength=4.0,
)
#axes[1].add_artist(bubble_legend)

plt.tight_layout()
plt.savefig("/mnt/c/Users/Kristoffer/Pictures/paper2/plot_test5.png", dpi=300)
if largest_volume_deviation is not None:
    print(largest_volume_deviation)
if largest_velocity_deviation is not None:
    print(largest_velocity_deviation)
plt.show()