# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Plot and validate fixed-velocity bubble transport for test 1."""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import FuncFormatter

TEST_DIR = Path(__file__).resolve().parent
APP_DIR = TEST_DIR.parent
REPO_ROOT = APP_DIR.parents[1]
base_path = REPO_ROOT / "build-cmake/appl/pnm-bubbles"

# -----------------------------
# Configuration
# -----------------------------
rho_g = 1.156
rho_w = 983.19

pore_csv = base_path / "pore_body_timeseries.csv"
event_csv = base_path / "bubble_pore_events.csv"

selected_pores = [0, 1, 2, 3]

events_to_plot = [
    "created",
    "changed_pore",
    #"changed_throat",
    "merged",
    "dissolved",
    "exited",
]

pore_styles = {
    0: {"label": "Pore 1", "color": "C0", "marker": "o"},
    1: {"label": "Pore 2", "color": "C1", "marker": "s"},
    2: {"label": "Pore 3", "color": "C2", "marker": "^"},
    3: {"label": "Pore 4", "color": "C4", "marker": "v"},
}

event_styles = {
    "created":        {"color": "k", "label": "Created bubble", "linestyle": "-", "marker": "none"},
    "changed_pore":   {"color": "k", "label": "Changed pore", "linestyle": "-.", "marker": "none"},
    "changed_throat": {"color": "k", "label": "Changed throat", "linestyle": "--", "marker": "none"},
    #"merged":         {"color": "k", "label": "Merged", "linestyle": "-.", "marker": ">"},
    #"dissolved":      {"color": "k", "label": "Dissolved", "linestyle": "--", "marker": "d"},
    "exited":         {"color": "k", "label": "Exited", "linestyle": ":", "marker": "none"},
}

fields = [
    ("flux", "Wetting flux in/out of pore [m³/s]"),
    ("bubbleVolume", "Bubble volume in pore [m³]")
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
df_all = pd.read_csv(pore_csv)
events_all_raw = pd.read_csv(event_csv)

df_all = df_all.sort_values(["poreDofIdx", "time"])
events_all_raw = events_all_raw.sort_values("time")

# Keep all events for reconstruction
events_for_state = events_all_raw.copy()

# Filter only the plotted data/events
df = df_all[df_all["step"] > 1].copy()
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
        (row["bubbleInjectedGasMass"] / rho_g)
        + (row["liquidMassSource"] / rho_w)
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
previous_rows = df_all[df_all["step"] < first_step]

current_volume = {}
for pore in selected_pores:
    pore_previous_rows = previous_rows[previous_rows["poreDofIdx"] == pore]
    current_volume[pore] = 0.0 if pore_previous_rows.empty else float(pore_previous_rows["bubbleVolume"].iloc[-1])

for step in sorted(df["step"].unique()):
    step_rows = df[df["step"] == step]
    step_events = events_all[events_all["step"] == step]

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
# Print deviations at flux-active time steps
# -----------------------------
flux_tol = 1e-15
volume_tol = 1e-25
print("\nDeviation summary for flux-active time steps:")
print("pore | step | time [ms] | wettingFlux [m^3/s] | analyticalFlux [m^3/s] | Δflux [m^3/s] | Δflux [%] | bubbleVolume [m^3] | analyticalVolume [m^3] | Δvolume [m^3]")
print("-" * 180)

max_abs_flux_diff = None
max_abs_flux_pct_diff = None
max_abs_volume_diff = None
max_abs_volume_pct_diff = None
max_abs_flux_diff_row = None
max_abs_volume_diff_row = None

for pore in selected_pores:
    pore_rows = df[
        (df["poreDofIdx"] == pore)
        & ((df["wettingFlux"].abs() > flux_tol) | (df["analyticalFlux"].abs() > flux_tol))
    ].copy()

    for _, row in pore_rows.iterrows():
        flux_diff = row["wettingFlux"] - row["analyticalFlux"]
        volume_diff = row["bubbleVolume"] - row["analyticalBubbleVolume"]

        abs_flux_diff = abs(flux_diff)
        abs_volume_diff = abs(volume_diff)
        flux_ref = abs(row["wettingFlux"])
        volume_ref = abs(row["bubbleVolume"])
        flux_pct = None if flux_ref <= flux_tol else 100.0 * abs_flux_diff / flux_ref
        volume_pct = None if volume_ref <= volume_tol else 100.0 * abs_volume_diff / volume_ref

        if max_abs_flux_diff is None or abs_flux_diff > max_abs_flux_diff:
            max_abs_flux_diff = abs_flux_diff
            max_abs_flux_diff_row = row

        if max_abs_flux_pct_diff is None or (flux_pct is not None and flux_pct > max_abs_flux_pct_diff):
            max_abs_flux_pct_diff = flux_pct

        if max_abs_volume_diff is None or abs_volume_diff > max_abs_volume_diff:
            max_abs_volume_diff = abs_volume_diff
            max_abs_volume_diff_row = row

        if max_abs_volume_pct_diff is None or (volume_pct is not None and volume_pct > max_abs_volume_pct_diff):
            max_abs_volume_pct_diff = volume_pct

        flux_pct_str = "n/a" if flux_pct is None else f"{flux_pct:8.3f}"

        print(
            f"{pore:>4} | {int(row['step']):>4} | {row['time']*1e3:>8.3f} | "
            f"{row['wettingFlux']:>14.6e} | {row['analyticalFlux']:>16.6e} | {flux_diff:>11.6e} | {flux_pct_str:>8} | "
            f"{row['bubbleVolume']:>14.6e} | {row['analyticalBubbleVolume']:>16.6e} | {volume_diff:>11.6e}"
        )

print("\nLargest deviations:")
if max_abs_flux_diff_row is not None:
    flux_pct_str = "n/a" if max_abs_flux_pct_diff is None else f"{max_abs_flux_pct_diff:.6e}%"
    print(
        f"  max |Δflux| = {max_abs_flux_diff:.6e} ({flux_pct_str}) at pore {int(max_abs_flux_diff_row['poreDofIdx'])}, "
        f"step {int(max_abs_flux_diff_row['step'])}, time {max_abs_flux_diff_row['time']*1e3:.3f} ms"
    )
else:
    print("  max |Δflux| = none")

if max_abs_volume_diff_row is not None:
    volume_pct_str = "n/a" if max_abs_volume_pct_diff is None else f"{max_abs_volume_pct_diff:.6e}%"
    print(
        f"  max |Δvolume| = {max_abs_volume_diff:.6e} ({volume_pct_str}) at pore {int(max_abs_volume_diff_row['poreDofIdx'])}, "
        f"step {int(max_abs_volume_diff_row['step'])}, time {max_abs_volume_diff_row['time']*1e3:.3f} ms"
    )
else:
    print("  max |Δvolume| = none")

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
axes[0].set_ylabel(r"Flux in/out [$\mathrm{m}^3/\mathrm{s}$]", fontsize=12)
axes[1].set_ylabel(r"Bubble volume [$\mathrm{m}^3$]", fontsize=12)

axes[-1].set_xlim(0, 22e-3)
axes[0].set_ylim(-1.2e-9, 1.2e-9)
axes[1].set_ylim(0, 6e-13)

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
        linewidth=2.2,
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
        linewidth=2.0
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

plt.tight_layout()
plt.savefig("/mnt/c/Users/Kristoffer/Pictures/paper2/plot_test1.png", dpi=300)
plt.show()
