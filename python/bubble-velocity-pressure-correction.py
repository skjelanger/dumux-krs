# ============================================================
# Plot pressureCorrection vs bubble radius
#
# VALID ONLY FOR DATASETS WITH P = 0
#
# Loads datasets from:
#   bubble-velocity-data/run{RUN}_{mesh_quality}/result_{mesh_quality}_{G}G_0Pa.csv
#
# Plots:
#   pressureCorrection vs bubble radius
#
# Different colors represent mesh type.
# Different line styles represent gravity strength.
# ============================================================

import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ----------------------------
# Configuration
# ----------------------------
RUN = "G14"
MESH_QUALITIES = ["normal50_quart", 
                "normal25_quart", 
                "pillnormal25_quart", 
                "pillnormal50_quart",
                "pillokay25_quart", 
                "pillokay50_quart"
                ]

# Gravity strengths to plot
G_list = [1, 50, 100]

# This script is ONLY for P = 0 datasets
P_REQUIRED = 0

# ----------------------------
# Plot styles
# ----------------------------
mesh_styles = {
    "normal50_quart": dict(color="C1"),
    "normal25_quart": dict(color="C4"),
    "pillnormal50_quart": dict(color="C6"),
    "pillnormal25_quart": dict(color="C7"),
    "pillugly25_quart": dict(color="C8"),
    "pillugly50_quart": dict(color="C9"),
    "pillokay25_quart": dict(color="C5"),
    "pillokay50_quart": dict(color="C3"),
}

g_linestyles = {
    1:   ":",
    50:  "-",
    100: "--",
    200: "-.",
}

# ----------------------------
# Paths
# ----------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()
MESH_BASE_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh").resolve()

# ----------------------------
# Helper
# ----------------------------
def throat_xy_um_for_mesh(mesh_quality: str) -> float:
    if "pillnormal25" in mesh_quality:
        return 26.0
    elif "pillnormal50" in mesh_quality:
        return 51.0
    elif "normal25" in mesh_quality:
        return 26.0
    elif "normal50" in mesh_quality:
        return 51.0
    elif "ugly25" in mesh_quality:
        return 25.0
    elif "ugly50" in mesh_quality:
        return 50.0
    elif "okay25" in mesh_quality:
        return 25.0
    elif "okay50" in mesh_quality:
        return 50.0
    else:
        raise RuntimeError(f"Throat radius not found for mesh '{mesh_quality}'")

def load_mesh_summary(mesh_quality: str) -> dict[int, dict]:
    """
    Returns:
        radius_um -> {
            "bubble_length_um": ...,
            "curvature_radius_um": ...,
            "wetting_area_um2": ...
        }
    """
    summary_path = (
        MESH_BASE_DIR
        / mesh_quality
        / f"mesh_summary_{mesh_quality}.csv"
    ).resolve()

    if not summary_path.exists():
        raise FileNotFoundError(f"Mesh summary not found: {summary_path}")

    out = {}

    with open(summary_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                r_key = int(round(float(row["R_um"])))
            except Exception:
                continue

            try:
                L_um = float(row["bubble_length_um"])
            except Exception:
                L_um = float(2 * r_key)

            try:
                Rc_um = float(row["curvature_radius_um"])
            except Exception:
                Rc_um = float(r_key)

            try:
                Aw_um2 = float(row["cross_section_area_z0"]) * 4.0 * 1e12
            except Exception:
                Aw_um2 = float(row["wetting_area_z0"]) * 4.0 * 1e12

            out[r_key] = {
                "bubble_length_um": L_um,
                "curvature_radius_um": Rc_um,
                "wetting_area_um2": Aw_um2,
            }

    if not out:
        raise RuntimeError(f"No valid mesh summary data found in: {summary_path}")

    return out

def load_pressure_dataset(mesh_quality: str, G: int):
    """
    Load radius and pressureCorrection from CSV.
    Only keeps rows where:
        returncode == 0
        drivingPressure ≈ 0
    """

    csv_path = (
        DATA_DIR
        / f"run{RUN}_{mesh_quality}"
        / f"result_{mesh_quality}_{G}G_0Pa.csv"
    ).resolve()

    if not csv_path.exists():
        return None, csv_path

    r, pcorr, vb = [], [], []

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            if str(row.get("returncode", "")).strip() != "0":
                continue

            try:
                dp = float(row.get("drivingPressure", 0))
                if abs(dp) > 1e-9:
                    continue
            except Exception:
                continue

            try:
                r_val = float(row["radius_um"])
                p_val = float(row["pressureCorrection"])
            except Exception:
                continue

            try:
                vb_val = float(row["bubbleVolume"]) * (1e+6)**3
            except Exception:
                vb_val = (4/3) * np.pi * (r_val**3)

            if not np.isfinite(r_val) or not np.isfinite(p_val):
                continue

            rcode = int(row["returncode"])
            if rcode != 0:
                print(f"rcode: {rcode}, type: {type(rcode)}")
                continue

            r.append(r_val)
            pcorr.append(p_val)
            vb.append(vb_val)

    if len(r) == 0:
        return None, csv_path

    order = np.argsort(r)
    R = np.asarray(r)[order]
    Pcorr = np.asarray(pcorr)[order]
    Vb = np.asarray(vb)[order]

    return (R, Pcorr, Vb), csv_path

def wetting_fraction_from_summary(
    R_um: np.ndarray,
    summary_lookup: dict[int, dict],
    throat_xy_um: float
) -> np.ndarray:
    """
    Returns:
        A_w / A_t
    """
    R_um = np.asarray(R_um, dtype=float)
    phi = np.full_like(R_um, np.nan, dtype=float)

    At = (2.0 * throat_xy_um) ** 2
    Rt = throat_xy_um
    for i, r in enumerate(R_um):
        row = summary_lookup[int(round(float(r)))]
        Aw = row["wetting_area_um2"]
        Lb = row["bubble_length_um"]
        phi[i] = (At-Aw) / At

    return phi

# ----------------------------
# Plot
# ----------------------------
fig, ax = plt.subplots(figsize=(7, 5))

plotted_g = set()
plotted_meshes = set()
export_rows = []

for mesh_quality in MESH_QUALITIES:
    base_style = mesh_styles.get(mesh_quality, dict(color="C0"))
    summary_lookup = load_mesh_summary(mesh_quality)
    throat_xy_um = throat_xy_um_for_mesh(mesh_quality)

    for G in G_list:
        data, csv_path = load_pressure_dataset(mesh_quality, G)

        if data is None:
            print(f"No valid P=0 data: mesh={mesh_quality}, G={G} -> {csv_path}")
            continue

        R, Pcorr, Vb = data

        x = wetting_fraction_from_summary(R, summary_lookup, throat_xy_um)

        Aw = np.array([
            summary_lookup[int(round(float(r)))]["wetting_area_um2"]
            for r in R
        ], dtype=float)

        Lb = np.array([
            summary_lookup[int(round(float(r)))]["bubble_length_um"]
            for r in R
        ], dtype=float)

        for r, p in zip(R, Pcorr):
            export_rows.append({
                "mesh_quality": mesh_quality,
                "gravity": G,
                "radius_um": float(r),
                "pressureCorrection": float(p),
            })

        ls = g_linestyles.get(G, "-")

        At = (2*throat_xy_um)**2
        Ab = At - Aw

        Vt = At * Lb

        rho = 1.156 #kg/m^3
        L = 200e-6
        g = -9.81*G

        x = Ab/At
        y = (Pcorr) / (rho*L*g)

        ax.plot(
            x,
            y,
            linestyle=ls,
            marker="o",
            lw=1.6,
            ms=5,
            **base_style
        )

        plotted_g.add(G)
        plotted_meshes.add(mesh_quality)


# ----------------------------
# Export combined dataset
# ----------------------------
export_path = DATA_DIR / f"pressure_correction_summary_run{RUN}.csv"

with open(export_path, "w", newline="") as f:
    fieldnames = ["mesh_quality", "gravity", "radius_um", "pressureCorrection"]
    writer = csv.DictWriter(f, fieldnames=fieldnames)

    writer.writeheader()
    writer.writerows(export_rows)

print(f"\nExported combined dataset to:\n{export_path}")

# ----------------------------
# Labels / layout
# ----------------------------
mesh_label_str = ", ".join(MESH_QUALITIES)
ax.set_title(f"Pressure correction vs bubble radius (run {RUN}, P=0)")
ax.set_xlabel(r"Occupied volume fraction $\phi = A_b/A_t$")
ax.set_ylabel(r"Pressure correction $ P / \rho g L $")

ax.set_xlim(left=0)
ax.grid(True)

# ----------------------------
# Legend
# ----------------------------
mesh_legend = [
    Line2D([0], [0],
           color=mesh_styles.get(mesh, {}).get("color", "C0"),
           lw=2,
           label=mesh)
    for mesh in MESH_QUALITIES if mesh in plotted_meshes
]

g_legend = [
    Line2D([0], [0],
           color="k",
           linestyle=g_linestyles.get(g, "-"),
           lw=2,
           label=f"{g}G")
    for g in sorted(plotted_g)
]

if mesh_legend:
    leg1 = ax.legend(handles=mesh_legend, title="Mesh", loc="upper left")
    ax.add_artist(leg1)

if g_legend:
    ax.legend(handles=g_legend, title="Gravity", loc="upper right")

plt.tight_layout()
plt.show()