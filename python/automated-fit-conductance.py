import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from itertools import product
import sys

# ============================================================
# Plot dimensionless bubble velocity using occupied
# cross-sectional area fraction as normalization.
#
# x-axis:
#   phi_A = A_bub / A_throat
#
# where
#   - for spherical bubbles: A_bub = pi * Rc^2
#   - for pill bubbles:      A_bub = A_throat - (4-pi) * Rc^2
#
# y-axis:
#   U_b / u_w
# ============================================================

# ----------------------------
# Configuration
# ----------------------------
RUN = "P16"
G_FIXED = 0
P_LIST = [-25, 50]
MESH_LIST = [
    # "coarse10_quart",
    # "coarse25_quart",
    # "coarse50_quart",
    # "pillnormal25_quart",
    # "pillnormal50_quart",
    # "pillokay10_quart",
    # "pillokay25_quart",
    # "pillokay50_quart",
    # "pill2okay10",
    # "pill2okay25",
    # "pill2okay50",
    "pill3okay10",
    "pill3okay25",
    "pill3okay50",
]

THROAT_Z_UM = 200.0
muw = 4.656e-4  # liquid viscosity [Pa s]

# ----------------------------
# Styles
# ----------------------------
# mesh_labels = {
#     "coarse10_quart": "coarse10",
#     "coarse25_quart": "coarse25",
#     "coarse50_quart": "coarse50",
#     "pillnormal25_quart": "pillnormal25",
#     "pillnormal50_quart": "pillnormal50",
#     "pillokay10_quart": "pillokay10",
#     "pillokay25_quart": "pillokay25",
#     "pillokay50_quart": "pillokay50",
#     "pill2okay10": "pill2okay10",
#     "pill2okay25": "pill2okay25",
#     "pill2okay50": "pill2okay50",
#     "pill3okay10": "pill3okay10",
#     "pill3okay25": "pill3okay25",
#     "pill3okay50": "pill3okay50",
# }

mesh_labels = {
    "coarse10_quart": "coarse10",
    "coarse25_quart": "coarse25",
    "coarse50_quart": "coarse50",
    "pillnormal25_quart": "25µm",
    "pillnormal50_quart": "50µm",
    "pillokay10_quart": "10µm",
    "pillokay25_quart": "25µm",
    "pillokay50_quart": "50µm",
    "pill2okay10": "10µm",
    "pill2okay25": "25µm",
    "pill2okay50": "50µm",
    "pill3okay10": "10µm",
    "pill3okay25": "25µm",
    "pill3okay50": "50µm",
}


wa_labels  = {
    "coarse10_quart": "coarse10",
    "coarse25_quart": "coarse25",
    "coarse50_quart": "coarse50",
    "pillnormal25_quart": "0.0",
    "pillnormal50_quart": "0.0",
    "pillokay10_quart": "0.0",
    "pillokay25_quart": "0.0",
    "pillokay50_quart": "0.0",
    "pill2okay10": "0.01 Rt",
    "pill2okay25": "0.01 Rt",
    "pill2okay50": "0.01 Rt",
    "pill3okay10": "0.001 Rt",
    "pill3okay25": "0.001 Rt",
    "pill3okay50": "0.001 Rt",
}

p_markers = {
    -100: "^",
    -50: "v",
    50: "<",
    100: ">",
    -25: "D",
}

mesh_q_markers = {
    "pillnormal25_quart": "o",
    "pillnormal50_quart": "o",
    "pillokay10_quart": "d",
    "pillokay25_quart": "d",
    "pillokay50_quart": "d",
    "pill2okay10": ">",
    "pill2okay25": ">",
    "pill2okay50": ">",
    "pill3okay10": "v",
    "pill3okay25": "v",
    "pill3okay50": "v",
}

mesh_styles = {
    "coarse10_quart": dict(color="C0"),
    "coarse25_quart": dict(color="C1"),
    "coarse50_quart": dict(color="C2"),
    "pillnormal25_quart": dict(color="C1"),
    "pillnormal50_quart": dict(color="C2"),
    "pillokay10_quart": dict(color="C0"),
    "pillokay25_quart": dict(color="C1"),
    "pillokay50_quart": dict(color="C2"),
    "pill2okay10": dict(color="C0"),
    "pill2okay25": dict(color="C1"),
    "pill2okay50": dict(color="C2"),
    "pill3okay10": dict(color="C0"),
    "pill3okay25": dict(color="C1"),
    "pill3okay50": dict(color="C2"),
}

# ----------------------------
# Paths
# ----------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()
MESH_BASE_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh").resolve()

# ----------------------------
# Helpers
# ----------------------------
def ptag(P: int) -> str:
    return f"n{abs(P)}" if P < 0 else f"{P}"

def throat_xy_um_for_mesh(mesh_quality: str) -> float:
    if "pillnormal25" in mesh_quality:
        return 26.0
    elif "pillnormal50" in mesh_quality:
        return 51.0
    elif "pill2okay10" in mesh_quality:
        return 10.0*1.01
    elif "pill2okay25" in mesh_quality:
        return 25.0*1.01
    elif "pill2okay50" in mesh_quality:
        return 50.0*1.01
    elif "pill3okay10" in mesh_quality:
        return 10.0*1.001
    elif "pill3okay25" in mesh_quality:
        return 25.0*1.001
    elif "pill3okay50" in mesh_quality:
        return 50.0*1.001
    elif "10" in mesh_quality:
        return 10.0
    elif "25" in mesh_quality:
        return 25.0
    elif "50" in mesh_quality:
        return 50.0
    else:
        raise RuntimeError("Throat radius not found.")

def load_mesh_summary(mesh_quality: str) -> dict[int, dict]:
    """
    Returns:
        radius_um -> {
            "bubble_length_um": ...,
            "curvature_radius_um": ...,
            "cross_section_area_um2": ...,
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
    throat_xy_um = throat_xy_um_for_mesh(mesh_quality)

    with open(summary_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                r_key = int(round(float(row["R_um"])))
            except Exception:
                continue

            try:
                L_um = float(row["bubble_length_um"])
                Rc_um = float(row["curvature_radius_um"])
                if (Rc_um) <= 0.6*r_key:
                    Rc_um *= 2.0
                #print(f"Found RC {Rc_um} naturally for {r_key}.")
            except Exception:
                L_um = float(2*r_key)
                Rc_um = float(r_key)
                #print(f"Forcing Rc {Rc_um} for radius {r_key}.")

            try:
                Aw_um2 = float(row["cross_section_area_z0"]) * 4 * 1e12
            except:
                try:
                    Aw_um2 = float(row["wetting_area_z0"]) * 4 * 1e12
                except:
                    Aw_um2 = float(row["wetting_area_zmid"]) * 1e12

            out[r_key] = {
                "bubble_length_um": L_um,
                "curvature_radius_um": Rc_um,
                "wetting_area_um2": Aw_um2,
            }

    if not out:
        raise RuntimeError(f"No valid mesh summary data found in: {summary_path}")

    return out

def load_dataset(mesh_quality: str, G: int, P: int = 0):
    """
    Returns:
        R_um, Ub
    """
    csv_path = (DATA_DIR / f"run{RUN}_{mesh_quality}" / f"result_{mesh_quality}_{G}G_{ptag(P)}Pa.csv" ).resolve()

    if not csv_path.exists():
        return None, csv_path

    r, ub, vb, qw, c = [], [], [], [], []

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            if row.get("returncode") not in ("0", 0, None, ""):
                continue

            try:
                gf = float(row.get("gForce", G))
                dpf = float(row.get("drivingPressure", P))
                if abs(gf - G) > 1e-9:
                    continue
                if abs(dpf - P) > 1e-9:
                    continue
            except Exception:
                continue

            try:
                r_val = float(row["radius_um"])
                ub_val = float(row["bubbleVelocity"])
                c_val = float(row["conductance"])
            except Exception:
                continue

            try:
                vb_val = float(row["bubbleVolume"]) * (1e+6)**3
            except Exception:
                vb_val = (4/3) * np.pi * (r_val**3)

            qw_val = float(row["waterFlux"])

            if not np.isfinite(r_val) or not np.isfinite(ub_val):
                continue

            r.append(r_val)
            ub.append(ub_val)
            vb.append(vb_val)
            qw.append(qw_val)
            c.append(c_val)

    if len(r) == 0:
        return None, csv_path

    order = np.argsort(r)
    R = np.asarray(r, dtype=float)[order]
    Ub = np.asarray(ub, dtype=float)[order]
    Vb = np.asarray(vb, dtype=float)[order]
    Qw = np.asarray(qw, dtype=float)[order]
    Cw = np.asarray(c, dtype=float)[order]

    return (R, Ub, Vb, Qw, Cw), csv_path

def occupied_fraction_from_summary(
    R_um: np.ndarray,
    summary_lookup: dict[int, dict],
    throat_xy_um: float
) -> np.ndarray:
    """
    Returns:
        phi_A = A_bub / A_throat
    """
    R_um = np.asarray(R_um, dtype=float)
    phi_A = np.full_like(R_um, np.nan, dtype=float)

    Rt = throat_xy_um
    At = (2 *Rt) ** 2

    for i, r in enumerate(R_um):
        row = summary_lookup[int(round(float(r)))]
        Ra = row["curvature_radius_um"]
        Aw = row["wetting_area_um2"]
        Lb = row["bubble_length_um"]
        Ab = At - Aw
        Vb = (4/3) * np.pi * r**3
        Vt = At * Lb
        phi_A[i] = Vb/Vt  #(Ab / At) # r / Rt #  #*(Lb/(2*Rt)) #

    return phi_A

def throat_conductance(
    P_pa: float,
    Aw_um: float,
    throat_xy_um: float,
    throat_length_um: float,
) -> float:
    throat_length = throat_length_um * 1e-6
    throat_xy_m = throat_xy_um * 1e-6

    At_m = (2*(throat_xy_m))**2

    # Patzek and Silin transmissibility
    gij = (0.5623 * At_m**2) / (16*throat_length * muw)

    # average flux
    Ca = gij

    return Ca

def throat_conductance_ransohoffRadke(
    P: float,
    aw_um: float,
    ra_um: float,
    throat_xy_um: float,
    throat_length_um: float,
    theta_deg: float = 0.0,
    f: float = 0.0,
) -> float:
    beta_corner = np.pi / 4.0
    theta = np.deg2rad(theta_deg)
    rC = ra_um * 1e-6
    throat_xy_m = throat_xy_um * 1e-6
    throat_length = throat_length_um * 1e-6

    A_throat = (2.0 * throat_xy_m) ** 2
    Aw = aw_um * (1e-6)**2

    alpha = beta_corner
    sinAlpha = np.sin(alpha)
    sinSum = np.sin(alpha + theta)
    cosSum = np.cos(alpha + theta)

    phi1 = cosSum * cosSum + cosSum * sinSum * np.tan(alpha)
    phi2 = 1.0 - theta / (np.pi / 2.0 - alpha)
    phi3 = cosSum / np.cos(alpha)
    B = (np.pi / 2.0 - alpha) * np.tan(alpha)

    crevice_beta = (
        12.0 * sinAlpha * sinAlpha * (1.0 - B) * (1.0 - B) * (phi1 - B * phi2) * (phi3 + f * B * phi2) ** 2
        / ((1.0 - sinAlpha) * (1.0 - sinAlpha) * B * B * (phi1 - B * phi2) ** 3)
    )
    
    #print(f"Crevice_beta: {crevice_beta}, muw: {muw}, produkt: {crevice_beta*muw}, inverse: {1/(crevice_beta*muw)}")
    gij = Aw * rC * rC / (throat_length * crevice_beta * muw)

    return gij

# helper

def collapse_score(scatter_data, x_min=1.2, nbins=6, min_points_per_bin=3, max_ratio=5.0):
    """
    scatter_data: list of dicts with keys 'x' and 'y'

    Returns:
        ok          : True if collapse is good enough
        worst_ratio : worst max(y)/min(y) among usable bins
        bin_info    : list of (lo, hi, npts, ratio)
    """
    xs = []
    ys = []

    for d in scatter_data:
        x = np.asarray(d["x"], dtype=float)
        y = np.asarray(d["y"], dtype=float)

        mask = np.isfinite(x) & np.isfinite(y) & (x > x_min) & (y > 0.0)
        if np.any(mask):
            xs.append(x[mask])
            ys.append(y[mask])

    if not xs:
        return False, np.inf, []

    x_all = np.concatenate(xs)
    y_all = np.concatenate(ys)

    if len(x_all) < min_points_per_bin:
        return False, np.inf, []

    x_hi = np.max(x_all)
    if x_hi <= x_min:
        return False, np.inf, []

    bins = np.linspace(x_min, x_hi, nbins + 1)

    ratios = []
    bin_info = []

    for k in range(nbins):
        lo = bins[k]
        hi = bins[k + 1]

        if k < nbins - 1:
            mask = (x_all >= lo) & (x_all < hi)
        else:
            mask = (x_all >= lo) & (x_all <= hi)

        n = np.count_nonzero(mask)
        if n < min_points_per_bin:
            continue

        yb = y_all[mask]
        #ratio = np.max(yb) / np.min(yb)

        y_lo = np.percentile(yb, 10)
        y_hi = np.percentile(yb, 90)
        ratio = y_hi / y_lo

        ratios.append(ratio)
        bin_info.append((lo, hi, n, ratio))

    if not ratios:
        return False, np.inf, []

    worst_ratio = max(ratios)
    ok = worst_ratio <= max_ratio
    return ok, worst_ratio, bin_info

    # median_ratio = float(np.median(ratios))
    # ok = median_ratio <= max_ratio
    # return ok, median_ratio, bin_info

last_status_len = 0

def update_status(msg, keep=False):
    global last_status_len
    padded = msg.ljust(last_status_len)
    sys.stdout.write("\r" + padded)
    sys.stdout.flush()
    last_status_len = len(msg)

    if keep:
        sys.stdout.write("\n")
        sys.stdout.flush()
        last_status_len = 0

# ----------------------------
# Plot
# ----------------------------

def place_figure(fig, x=50, y=50, w=900, h=700):
    try:
        manager = fig.canvas.manager
        manager.window.setGeometry(x, y, w, h)   # Qt
    except Exception:
        try:
            manager.window.move(x, y)
            manager.resize(w, h)
        except Exception:
            pass
            
from itertools import combinations, product
from fractions import Fraction

powers = [
    Fraction(-3, 1), Fraction(-2, 1), Fraction(-1, 1),
    Fraction(-2, 3), Fraction(-1, 2), Fraction(-1, 3),
    Fraction(0, 1),
    Fraction(1, 3), Fraction(1, 2), Fraction(2, 3),
    Fraction(1, 1), Fraction(2, 1), Fraction(3, 1),
]

nonzero = [p for p in powers if p != 0]

# 10 positions
weights = [1, 1, 1, 2, 2, 2, 3, 3, 1, 1]

filtered_combos = []

# case 0: all zero
filtered_combos.append((Fraction(0, 1),) * 10)

# cases with 2, 3nonzero entries
for k in (2, 3):
    for idxs in combinations(range(10), k):
        w = [weights[i] for i in idxs]

        for vals in product(nonzero, repeat=k):
            if sum(wi * vi for wi, vi in zip(w, vals)) == 0:
                combo = [Fraction(0, 1)] * 10
                for i, v in zip(idxs, vals):
                    combo[i] = v
                filtered_combos.append(tuple(combo))

total_combos = len(filtered_combos)

for i, (c1, c2, c3, c4, c5, c6, c7, c8, c9, c10) in enumerate(filtered_combos, start=1):
    scatter_data = []
    plotted_p = set()
    plotted_meshes = set()

    exponents = (c1, c2, c3, c4, c5, c6, c7, c8, c9, c10)
    n_zero = sum(c == 0 for c in exponents)

    pct = 100.0 * i / total_combos
    combo_str = (
        f"[{i}/{total_combos}] {pct:8.4f}%  "
        f"n0={n_zero}  "
        f"Lb^{c1} Ra^{c2} Rt^{c3} At^{c4} Ab^{c5} Aw^{c6} Vb^{c7} Vw^{c8} (200)^{c9} Wt^{c10} "
    )

    update_status(combo_str)

    for mesh_q in MESH_LIST:
        summary_lookup = load_mesh_summary(mesh_q)
        throat_xy_um = throat_xy_um_for_mesh(mesh_q)
        Rt = throat_xy_um

        for P in P_LIST:
            data, csv_path = load_dataset(mesh_q, G_FIXED, P)

            if data is None:
                #print(f"Missing dataset: {mesh_q}_{G_FIXED}G_{ptag(P)}Pa -> {csv_path}")
                continue

            R_um, Ub, Vb, Qw, C = data
            x = occupied_fraction_from_summary(R_um, summary_lookup, throat_xy_um)
            
            Aw = np.array([
                summary_lookup[int(round(float(r)))]["wetting_area_um2"]
                for r in R_um
            ], dtype=float)

            Ra = np.array([
                summary_lookup[int(round(float(r)))]["curvature_radius_um"]
                for r in R_um
            ], dtype=float)

            Lb = np.array([
                summary_lookup[int(round(float(r)))]["bubble_length_um"]
                for r in R_um
            ], dtype=float)

            Ca = np.array([
                throat_conductance(P, aw, throat_xy_um=throat_xy_um, throat_length_um=200)
                for aw, lb_um in zip(Aw, Lb)
            ], dtype=float)

            Cr = np.array([
                throat_conductance_ransohoffRadke(P, aw_um, ra_um, throat_xy_um=throat_xy_um, throat_length_um=200)
                for aw_um, ra_um, lb_um in zip(Aw, Ra, Lb)
            ], dtype=float)

            Wt = 2.0 * Rt
            At = (2*Rt)**2
            Ab = At - Aw

            Vb = (4/3) * np.pi * R_um**3
            Vt = At * 200
            Vw = Vt - Vb

            # Iteration over all parameters,
            # At, Ab, Aw, Ra, Rt, R_um, Lb, Vb, Vt
            y = (
                np.abs(C / Ca)
                * ((Lb)**c1)
                * ((Ra)**c2)
                * ((Rt)**c3)
                * (At**c4)
                * (Ab**c5)
                * (Aw**c6)
                * (Vb**c7)
                * (Vw**c8)
                * (200**c9)
                * (Wt**c10)
            )      

            plotted_p.add(P)
            plotted_meshes.add(mesh_q)
            scatter_data.append({
                "mesh_q": mesh_q,
                "P": P,
                "x": x,
                "y": y,
            })

        
    ok, worst_ratio, bin_info = collapse_score(
        scatter_data,
        x_min=0.6,
        nbins=3,
        min_points_per_bin=2,
        max_ratio=1.125,
    )

    if not ok:
        update_status(f"{combo_str}    reject: ratio = {worst_ratio:.3f}")
        continue

    update_status(f"{combo_str}  KEEP: ratio = {worst_ratio:.3f}, zeroes: {n_zero}", keep=True)
    
    #continue
    fig, ax = plt.subplots(figsize=(7, 5))
    place_figure(fig, x=80, y=80, w=1000, h=700)

    ax.set_xlabel(r"Relative bubble radius $\phi_r = A_{bub}/A_{throat}$")
    ax.set_ylabel(r"Relative throat conductance $\left(C_w/C_a \right)$")
    ax.grid(True)
    # ax.set_yscale("log")
    # ax.set_xlim(1.05, 1.5)

    label = (
            rf"$\left|\frac{{C}}{{C_a}}\right|"
            rf" L_b^{{{c1}}}"
            rf" R_a^{{{c2}}}"
            rf" R_t^{{{c3}}}"
            rf" A_t^{{{c4}}}"
            rf" A_b^{{{c5}}}"
            rf" A_w^{{{c6}}}"
            rf" V_b^{{{c7}}}"
            rf" V_t^{{{c8}}}"
            rf"200^{c9}"
            rf"W_t^{c10}$"
        )
    ax.set_title(label)

    for d in scatter_data:
        x = np.asarray(d["x"], dtype=float)
        y = np.asarray(d["y"], dtype=float)
        mask = np.isfinite(x) & np.isfinite(y) & (y > 0)

        if not np.any(mask):
            continue

        ax.scatter(
            x[mask],
            y[mask],
            s=60,
            #marker=p_markers.get(d["P"], "o"),
            marker=mesh_q_markers.get(d["mesh_q"], "o"),
            linestyle="None",
            edgecolors="k",
            linewidths=0.6,
            alpha=0.75,
            **mesh_styles[d["mesh_q"]],
        )

    # mesh_legend = [
    #     Line2D([0], [0],
    #         color=mesh_styles[k]["color"],
    #         linestyle="-",
    #         lw=2.0,
    #         label=mesh_labels.get(k, k))
    #     for k in MESH_LIST if k in plotted_meshes
    # ]

    # p_legend = [
    #     Line2D([0], [0],
    #         color="k",
    #         marker=p_markers.get(p, "o"),
    #         linestyle="None",
    #         markersize=6,
    #         label=f"{p} Pa")
    #     for p in sorted(plotted_p)
    # ]

    # leg1 = ax.legend(handles=mesh_legend, title="Mesh / model", loc="center left")
    # ax.add_artist(leg1)
    # ax.legend(handles=p_legend, title="Pressure", loc="upper right")

    def unique_by_label(handles):
        out = {}
        for h in handles:
            label = h.get_label()
            if label not in out:
                out[label] = h
        return list(out.values())

    mesh_legend_raw = [
        Line2D([0], [0],
            color=mesh_styles[k]["color"],
            linestyle="-",
            lw=2.0,
            label=mesh_labels.get(k, k))
        for k in MESH_LIST if k in plotted_meshes
    ]
    mesh_legend = unique_by_label(mesh_legend_raw)

    leg1 = ax.legend(handles=mesh_legend, title="Throat radius", loc="center left")
    ax.add_artist(leg1)

    mq_legend_raw = [
        Line2D([0], [0],
            color="k",
            marker=mesh_q_markers.get(mesh_q, "o"),
            linestyle="None",
            markersize=6,
            label=wa_labels.get(mesh_q, mesh_q))
        for mesh_q in sorted(plotted_meshes)
    ]
    mq_legend = unique_by_label(mq_legend_raw)

    ax.legend(handles=mq_legend, title="Wetting area", loc="upper right")

    plt.tight_layout()
    plt.show()
    plt.close(fig)