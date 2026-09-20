#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Plot the force-balance detachment radius over contact radius.

Curves are evaluated for the configured gravity multipliers using buoyancy
and surface-tension forces, with optional reference contact and pore radii.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

GRAVITY_MULTIPLIERS = [1, 10, 20, 50, 200]

# Contact-radius range: 1 nm to 1 µm
CONTACT_RADIUS_MIN = 1e-9
CONTACT_RADIUS_MAX = 1e-6
NUM_POINTS = 500

# Fluid properties
RHO_L = 983.19       # Liquid density [kg/m³]
RHO_G = 1.156        # Gas density [kg/m³]
SIGMA = 0.0662       # Surface tension [N/m]

GRAVITY_EARTH = 9.81
DELTA_RHO = RHO_L - RHO_G

SHOW_REFERENCE_CONTACT_RADIUS = False
REFERENCE_CONTACT_RADIUS = 0.1e-6

SHOW_REFERENCE_PORE_RADIUS = False
REFERENCE_PORE_RADIUS = 70e-6

LEGEND_FONTSIZE = 12
AXIS_LABEL_FONTSIZE = 14
TICK_FONTSIZE = 12

# ---------------------------------------------------------------------
# Detachment-radius model
# ---------------------------------------------------------------------

def detachment_radius(contact_radius, gravity_multiplier):
    gravity = GRAVITY_EARTH * gravity_multiplier
    return (3.0 * contact_radius * SIGMA / (2.0 * gravity * DELTA_RHO)) ** (1.0 / 3.0)


# ---------------------------------------------------------------------
# Plot styling
# ---------------------------------------------------------------------

def style_axes(ax):
    # ax.spines["top"].set_visible(False)
    # ax.spines["right"].set_visible(False)

    ax.tick_params(
        axis="both",
        which="both",
        labelsize=TICK_FONTSIZE,
        top=False,
        right=False,
    )

    ax.grid(
        True,
        which="major",
        alpha=0.25,
    )


# ---------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------

contact_radius = np.logspace(
    np.log10(CONTACT_RADIUS_MIN),
    np.log10(CONTACT_RADIUS_MAX),
    NUM_POINTS,
)

linestyles = ["-", "--", "-.", "-", "--", "-."]
markers = ["o", "s", "^", "<", "v", ">", "d"]
colors = ["C0", "C1", "C2", "C4", "C5", "C6", "C8"]

fig, ax = plt.subplots(figsize=(6,5))

for i, gravity_multiplier in enumerate(GRAVITY_MULTIPLIERS):
    radius = detachment_radius(contact_radius, gravity_multiplier)

    ax.plot(
        contact_radius * 1e6,
        radius * 1e6,
        linestyle=linestyles[i % len(linestyles)],
        marker=markers[i % len(markers)],
        color=colors[i % len(colors)],
        markevery=55,
        markersize=5.5,
        linewidth=1.8,
        label=fr"$\Gamma={gravity_multiplier:g}$",
    )

ax.set_xscale("log")
ax.set_yscale("log")

if SHOW_REFERENCE_CONTACT_RADIUS:
    ax.axvline(
        REFERENCE_CONTACT_RADIUS * 1e6,
        color="C3",
        linestyle=":",
        linewidth=1.7,
        alpha=0.9,
    )

    ax.text(
        REFERENCE_CONTACT_RADIUS * 1e6 * 0.7,
        ax.get_ylim()[0] * 1.15,
        "",
        #"$R_{{\mathrm{{contact}}}}={REFERENCE_CONTACT_RADIUS * 1e6:g}\,\mathrm{{\mu m}}$",
        rotation=90,
        verticalalignment="bottom",
        horizontalalignment="left",
        fontsize=12,
    )

if SHOW_REFERENCE_PORE_RADIUS:
    ax.axhline(
        REFERENCE_PORE_RADIUS * 1e6,
        color="C3",
        linestyle=":",
        linewidth=1.7,
        alpha=0.9,
    )

    ax.text(
        ax.get_xlim()[0] * 2.0,
        REFERENCE_PORE_RADIUS * 1e6 * 1.05,
        "",
        #fr"$\bar{{R}}_{{\mathrm{{pore}}}}={REFERENCE_PORE_RADIUS * 1e6:g}\,\mathrm{{\mu m}}$",
        rotation=0,
        verticalalignment="bottom",
        horizontalalignment="left",
        fontsize=12,
    )

ax.set_xlim(
    CONTACT_RADIUS_MIN * 1e6,
    CONTACT_RADIUS_MAX * 1e6,
)

ax.tick_params(axis="both", which="major", labelsize=12)
ax.tick_params(axis="both", which="minor", labelsize=12)

ax.set_ylim(3, 200)

ax.set_xlabel(r"Contact radius $r_c$ [$\mathrm{\mu m}$]", fontsize=AXIS_LABEL_FONTSIZE)
ax.set_ylabel(r"Detachment radius $r_d$ [$\mathrm{\mu m}$]", fontsize=AXIS_LABEL_FONTSIZE)

ax.xaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:g}"))
ax.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:g}"))

style_axes(ax)

ax.legend(
    fontsize=LEGEND_FONTSIZE,
    frameon=True,
    loc="lower right",
    ncol=1,
)

fig.tight_layout()

plt.savefig(
    "/mnt/c/Users/Kristoffer/Pictures/paper2/detachment_radius.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()
