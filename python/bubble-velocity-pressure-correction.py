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
RUN = "G16"
P_FIXED = 0
G_LIST = [1,50,100]

MESH_LIST = [
    "pill2normal25_quart",
    "pill2normal40_quart",
    "pill2normal50_quart",
]

# ----------------------------
# Plot styles
# ----------------------------
mesh_labels = {
    "pill2normal25_quart": "25µm",
    "pill2normal40_quart": "40µm",
    "pill2normal50_quart": "50µm",
}

mesh_styles = {
    "pill2normal25_quart": dict(color="C1"),
    "pill2normal40_quart": dict(color="C2"),
    "pill2normal50_quart": dict(color="C0"),
}

g_markers = {
    1: "^",
    50: "s",
    100: "D",
    200: "<",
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
    if "pill2normal25_quart" in mesh_quality:
        return 25.0
    elif "pill2normal40_quart" in mesh_quality:
        return 40.0
    elif "pill2normal50_quart" in mesh_quality:
        return 50.0
    else:
        raise RuntimeError(f"Throat radius not found for {mesh_quality}")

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

def occupied_area(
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
        Vb = (4/3) * np.pi * r**3
        Vt = Aw * Lb
        phi[i] = (Vb/Vt)

    return phi

# ----------------------------
# Plot
# ----------------------------
fig, ax = plt.subplots(figsize=(7, 5))

plotted_gravities = set()
plotted_meshes = set()
export_rows = []

for mesh_quality in MESH_LIST:
    base_style = mesh_styles.get(mesh_quality, dict(color="C0"))
    summary_lookup = load_mesh_summary(mesh_quality)
    throat_xy_um = throat_xy_um_for_mesh(mesh_quality)
    Rt = throat_xy_um

    for G in G_LIST:
        data, csv_path = load_pressure_dataset(mesh_quality, G)

        if data is None:
            print(f"No valid P=0 data: mesh={mesh_quality}, G={G} -> {csv_path}")
            continue

        R, Pcorr, Vb = data

        x = occupied_area(R, summary_lookup, throat_xy_um)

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


        At = (2*throat_xy_um)**2
        Vt = At * Lb

        rho = 1.156 #kg/m^3
        L = 200e-6
        g = -9.81*G

        x = Vb/Vt
        y = ((Pcorr) / (rho*L*g)) # * (L/Rt)

        ax.scatter(
            x,
            y,
            s=60,
            marker=g_markers.get(G),
            facecolors="none",
            edgecolors=mesh_styles[mesh_quality]["color"],
            linewidths=2.0,
        )

        plotted_gravities.add(G)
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
mesh_label_str = ", ".join(MESH_LIST)
ax.set_title(f"Pressure correction")
ax.set_xlabel(r"Relative volume $V_b/V_t$ [-]")
ax.set_ylabel(r"Pressure correction $P / \rho g L$ [-]")
ax.set_xlim(0, 0.2)
ax.set_ylim(0, 100)
ax.grid(True)

# ----------------------------
# Legend
# ----------------------------
def unique_by_label(handles):
    out = {}
    for h in handles:
        label = h.get_label()
        if label not in out:
            out[label] = h
    return list(out.values())


mesh_handles = [
    Line2D(
        [0], [0],
        color=mesh_styles[k]["color"],
        linestyle="None",
        marker="o",
        markersize=7,
        label=mesh_labels.get(k, k),
    )
    for k in MESH_LIST
    if k in plotted_meshes
]

g_handles = [
    Line2D(
        [0], [0],
        color="k",
        linestyle="None",
        marker=g_markers.get(g, "o"),
        markersize=7,
        markeredgecolor="k",
        label=f"{g}G",
    )
    for g in G_LIST
    if g in plotted_gravities
]

# gravity and throat handles
common_bbox = (0.02, 0.58, 0.22, 0.4)  # (x, y, width, height) in axes coords

mesh_legend = ax.legend(
    handles=mesh_handles,
    title="Throat radius",
    loc="upper left",
    bbox_to_anchor=common_bbox,
    mode="expand",
    borderaxespad=0.0,
)

mesh_legend._legend_box.align = "left"
ax.add_artist(mesh_legend)


g_legend = ax.legend(
    handles=g_handles,
    title="Gravity strength",
    loc="lower left",
    bbox_to_anchor=common_bbox,
    mode="expand",
    borderaxespad=0.0,
)

g_legend._legend_box.align = "left"
ax.add_artist(g_legend)

# textboxes
run_text = (f"run {RUN}, P={P_FIXED}")

ax.text(
    0.96,
    0.01,
    run_text,
    transform=ax.transAxes,
    fontsize=8.0,
    verticalalignment="bottom",
    horizontalalignment="right",
)

plt.tight_layout()
plt.show()