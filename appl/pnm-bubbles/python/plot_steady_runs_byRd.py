#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Plot one fixed-detachment-radius subset of a steady-run campaign.

All data processing and figures are identical to plot_steady_runs_byG.py.
This entry point additionally filters the campaign summary to one explicitly
configured fixed detachment radius and writes to a radius-specific directory.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import plot_steady_runs_byG as plots_by_g

SCRIPT_DIR = Path(__file__).resolve().parent
APP_DIR = SCRIPT_DIR.parent
DATA_DIR = APP_DIR / "data"


# ---------------------------------------------------------------------
# User setting
# ---------------------------------------------------------------------

FIXED_DETACHMENT_RADIUS_M = 50e-6


def fixed_radius_output_directory(radius_m: float) -> Path:
    radius_um = radius_m * 1e6
    radius_tag = f"{radius_um:g}".replace(".", "p")
    return (
        DATA_DIR
        / "campaign_steady_runs_noslip"
        / f"plots_steady_collapsed_vs_g_fixed_rd_{radius_tag}um"
    )


def load_fixed_detachment_radius_data() -> pd.DataFrame:
    """Load accepted runs and retain only the configured fixed radius."""
    data = ORIGINAL_LOAD_DATA()

    if "detachment_radius" not in data.columns:
        raise RuntimeError(
            "campaign_summary.csv has no 'detachment_radius' column."
        )

    detachment_radius = pd.to_numeric(
        data["detachment_radius"],
        errors="coerce",
    )
    tolerance = max(abs(FIXED_DETACHMENT_RADIUS_M) * 1e-9, 1e-15)
    selected = np.isclose(
        detachment_radius,
        FIXED_DETACHMENT_RADIUS_M,
        rtol=1e-9,
        atol=tolerance,
    )

    filtered = data.loc[selected].copy()
    if filtered.empty:
        available = sorted(detachment_radius.dropna().unique().tolist())
        raise RuntimeError(
            "No accepted runs have the requested fixed detachment radius "
            f"{FIXED_DETACHMENT_RADIUS_M:.6g} m. "
            f"Available fixed radii: {available}"
        )

    print(
        "Fixed detachment-radius filter: "
        f"{FIXED_DETACHMENT_RADIUS_M:.6g} m "
        f"({FIXED_DETACHMENT_RADIUS_M * 1e6:g} um)"
    )
    print(f"Selected runs: {len(filtered)}/{len(data)}")
    ORIGINAL_UNIQUENESS_CHECK(filtered)
    ORIGINAL_FIXED_PARAMETER_CHECK(filtered)
    return filtered


ORIGINAL_LOAD_DATA = plots_by_g.load_data
ORIGINAL_UNIQUENESS_CHECK = plots_by_g.check_unique_simulations
ORIGINAL_FIXED_PARAMETER_CHECK = plots_by_g.check_fixed_campaign_parameters

# A campaign containing several fixed radii can legitimately repeat the
# remaining simulation coordinates. Defer this check until after selecting
# the requested radius.
plots_by_g.check_unique_simulations = lambda data: None
plots_by_g.check_fixed_campaign_parameters = lambda data: None
plots_by_g.DETACHMENT_RADIUS_SELECTION = "all"
plots_by_g.COMBINED_GAS_RATES_LEGEND_LOC = "center right"
plots_by_g.DETACHMENT_DEVIATION_REFERENCE_RADIUS_M = (FIXED_DETACHMENT_RADIUS_M)
plots_by_g.load_data = load_fixed_detachment_radius_data
plots_by_g.OUT_DIR = fixed_radius_output_directory(
    FIXED_DETACHMENT_RADIUS_M
)


if __name__ == "__main__":
    plots_by_g.main()
