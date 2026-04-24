import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit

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
P_LIST = [50] #-25, 
MESH_LIST = [
    # "coarse10_quart",
    # "coarse25_quart",
    # "coarse50_quart",
    # "pillnormal25_quart",
    # "pillnormal50_quart",
    "pill2normal25_quart",
    "pill2normal50_quart",
    # "pillokay10_quart",
    # "pillokay25_quart",
    # "pillokay50_quart",
    # "pill1okay10",
    # "pill1okay25",
    # "pill1okay50",
    # "pill2okay10",
    # "pill2okay25",
    # "pill2okay50",
    # "pill3okay10",
    # "pill3okay25",
    # "pill3okay50",
    # "pill4okay10",
    # "pill4okay25",
    # "pill4okay50",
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
#     "pillnormal25_quart": "pillnormal25_quart",
#     "pillnormal50_quart": "pillnormal50_quart",
#     "pill2normal25_quart": "pill2normal25_quart",
#     "pill2normal50_quart": "pill2normal50_quart",
#     "pillokay10_quart": "pillokay10",
#     "pillokay25_quart": "pillokay25",
#     "pillokay50_quart": "pillokay50",
#     "pill1okay10": "pill1okay10",
#     "pill1okay25": "pill1okay25",
#     "pill1okay50": "pill1okay50",
#     "pill2okay10": "pill2okay10",
#     "pill2okay25": "pill2okay25",
#     "pill2okay50": "pill2okay50",
#     "pill3okay10": "pill3okay10",
#     "pill3okay25": "pill3okay25",
#     "pill3okay50": "pill3okay50",
#     "pill4okay10": "pill4okay10",
#     "pill4okay25": "pill4okay25",
#     "pill4okay50": "pill4okay50",
# }

mesh_labels = {
    "coarse10_quart": "coarse10",
    "coarse25_quart": "coarse25",
    "coarse50_quart": "coarse50",
    "pill2normal25_quart": "25µm",
    "pill2normal50_quart": "50µm",
    "pillokay10_quart": "10µm",
    "pillokay25_quart": "25µm",
    "pillokay50_quart": "50µm",
    "pill2okay10": "10µm",
    "pill2okay25": "25µm",
    "pill2okay50": "50µm",
    "pill3okay10": "10µm",
    "pill3okay25": "25µm",
    "pill3okay50": "50µm",
    "pill4okay10": "10µm",
    "pill4okay25": "25µm",
    "pill4okay50": "50µm",
}


wa_labels  = {
    "coarse10_quart": "coarse10",
    "coarse25_quart": "coarse25",
    "coarse50_quart": "coarse50",
    "pillnormal25_quart": "0.0Rt",
    "pillnormal50_quart": "0.0Rt",
    "pill2normal25_quart": "0.01Rt",
    "pill2normal50_quart": "0.01Rt",
    "pillokay10_quart": "0.0 Rt",
    "pillokay25_quart": "0.0 Rt",
    "pillokay50_quart": "0.0 Rt",
    "pill1okay10": "0.1 Rt",
    "pill1okay25": "0.1 Rt",
    "pill1okay50": "0.1 Rt",
    "pill2okay10": "0.01 Rt",
    "pill2okay25": "0.01 Rt",
    "pill2okay50": "0.01 Rt",
    "pill3okay10": "0.001 Rt",
    "pill3okay25": "0.001 Rt",
    "pill3okay50": "0.001 Rt",
    "pill4okay10": "0.0001 Rt",
    "pill4okay25": "0.0001 Rt",
    "pill4okay50": "0.0001 Rt",
}

p_markers = {
    -100: "^",
    -50: "v",
    50: "<",
    100: ">",
    -25: "D",
}

mesh_q_markers = {
    "pillnormal25_quart": "x",
    "pillnormal50_quart": "x",
    "pill2normal25_quart": "o",
    "pill2normal50_quart": "o",
    "pillokay10_quart": "d",
    "pillokay25_quart": "d",
    "pillokay50_quart": "d",
    "pill1okay10": "<",
    "pill1okay25": "<",
    "pill1okay50": "<",
    "pill2okay10": ">",
    "pill2okay25": ">",
    "pill2okay50": ">",
    "pill3okay10": "v",
    "pill3okay25": "v",
    "pill3okay50": "v",
    "pill4okay10": "^",
    "pill4okay25": "^",
    "pill4okay50": "^",
}

mesh_styles = {
    "coarse10_quart": dict(color="C0"),
    "coarse25_quart": dict(color="C1"),
    "coarse50_quart": dict(color="C2"),
    "pillnormal25_quart": dict(color="C1"),
    "pillnormal50_quart": dict(color="C2"),
    "pill2normal25_quart": dict(color="C1"),
    "pill2normal50_quart": dict(color="C2"),
    "pillokay10_quart": dict(color="C0"),
    "pillokay25_quart": dict(color="C1"),
    "pillokay50_quart": dict(color="C2"),
    "pill1okay10": dict(color="C0"),
    "pill1okay25": dict(color="C1"),
    "pill1okay50": dict(color="C2"),
    "pill2okay10": dict(color="C0"),
    "pill2okay25": dict(color="C1"),
    "pill2okay50": dict(color="C2"),
    "pill3okay10": dict(color="C0"),
    "pill3okay25": dict(color="C1"),
    "pill3okay50": dict(color="C2"),
    "pill4okay10": dict(color="C0"),
    "pill4okay25": dict(color="C1"),
    "pill4okay50": dict(color="C2"),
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
    if "pill2normal25_quart" in mesh_quality:
        return 25.0
    elif "pill2normal50_quart" in mesh_quality:
        return 50.0
    elif "pill1okay10" in mesh_quality:
        return 10.0*1.1 
    elif "pill1okay25" in mesh_quality:
        return 25.0*1.1
    elif "pill1okay50" in mesh_quality:
        return 50.0*1.1
    elif "pill2okay10" in mesh_quality:
        return 10.0*1.01   # samer as 10 + 0.01*10 
    elif "pill2okay25" in mesh_quality or "pill2normal25" in mesh_quality:
        return 25.0*1.01
    elif "pill2okay50" in mesh_quality or "pill2normal50" in mesh_quality:
        return 50.0*1.01
    elif "pill3okay10" in mesh_quality:
        return 10.0*1.001
    elif "pill3okay25" in mesh_quality:
        return 25.0*1.001
    elif "pill3okay50" in mesh_quality:
        return 50.0*1.001
    elif "pill4okay10" in mesh_quality:
        return 10.0*1.0001
    elif "pill4okay25" in mesh_quality:
        return 25.0*1.0001
    elif "pill4okay50" in mesh_quality:
        return 50.0*1.0001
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
                #print(f"Found RC {Rc_um} naturally for {r_key}, mesh: {mesh_quality}.")
            except Exception:
                L_um = float(2*r_key)
                Rc_um = float(r_key)
                print(f"Forcing Rc {Rc_um} for radius {r_key}, mesh: {mesh_quality}.")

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
        phi_A[i] = ((Lb*0.5)/Rt) #Vb/Vt # Ra / Rt #(Ab / At) #  #  #*(Lb/(2*Rt)) #

    return phi_A

def throat_conductance(
    P_pa: float,
    Aw_um: float,
    throat_xy_um: float,
    throat_length_um: float,
) -> float:
    throat_length = throat_length_um * 1e-6
    throat_xy_m = throat_xy_um * 1e-6

    At = (2*(throat_xy_m))**2

    # Patzek and Silin transmissibility
    gij = (0.5623 * At**2) / (16*throat_length * muw)

    return gij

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

# ----------------------------
# Plot
# ----------------------------
fig, ax = plt.subplots(figsize=(7, 5))

plotted_p = set()
plotted_meshes = set()
all_x = []
all_y = []

for mesh_q in MESH_LIST:
    summary_lookup = load_mesh_summary(mesh_q)
    throat_xy_um = throat_xy_um_for_mesh(mesh_q)
    Rt = throat_xy_um

    for P in P_LIST:
        data, csv_path = load_dataset(mesh_q, G_FIXED, P)

        if data is None:
            print(f"Missing dataset: {mesh_q}_{G_FIXED}G_{ptag(P)}Pa -> {csv_path}")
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
        Vt = At * Lb
        Vw = Vt - Vb
        
        # THIS IS THE GOOD ONE y = abs(C/Ca) / (((Ra**2)/At) * (Wt/(0.5*Lb))**2 )
        #y = abs(C/Ca) * (((Ra**2)/At) * (Wt/(0.5*Lb))**2 )
        # other simple ones:
        #y = abs(C/Ca) * (200/Lb) * (Aw)/(Ra**2) * (Wt/Lb) 
        #y = abs(C/Ca) / (Ra**2 /(At)) 
        #y = abs(C/Ca) * (Aw /(At)) / (0.5*Lb/Rt)

        # timo suggestions
        #y = abs(C/Ca) * (Ra / Rt)**2 / (200/Lb) # (Ab / (Ra**2))

        # BEST CANDIDATED
        #y = abs(C/Ca) * (Aw/At)**2 
        #y = abs(C/Ca) * (Lb**2/200**2)  
        #y = abs(C/Ca) * (Ra/Rt)

        # THIS IS THE ACTUALK GOOD ONE for Rb/Rt x axis!!!!
        y = abs(C/Ca) #* (Rt/200)**(2/3)

        # THIS IS THE ACTUALK GOOD ONE for 0.5*Lb/Rt x axis!!!!
        y = abs(C/Ca) #* (Lb/200)**(1/3)
        #y = abs(C/Ca) * ((0.5*Lb)/200)**(1/3)
        y = abs(C/Ca) #* (Rt/200)**(1/3)
        y = abs(C/Ca) #* (Rt/(200**(1/3) * Lb**(2/3)))

        print("C: ", C, ". Ca: ", Ca)
        y = abs(C/Ca) * (Ra/(0.5*Lb))**(3)

        # capillary number for reference
        sigma = 0.0662  # N/m
        At_m = (2 * Rt * 1e-6)**2     # full throat area in m^2
        Qmean = Ca[0] * P             # m^3/s
        Umean = Qmean / At_m          # m/s

        capN = abs(muw * Umean / sigma)
        print(f"Mesh: {mesh_q}, P: {P} Pa, CapN: {capN}")

        # Convergence line
        # yval = 0.08 * (200/(Rt))**(2/3)
        # yval = (Rt / 200) ** (1/3)
        # ax.axhline(y = yval, linestyle='--', **mesh_styles[mesh_q])

        all_x.extend(x.tolist())
        all_y.extend(y.tolist())

        ax.scatter(
            x,
            y,
            s=60,
            #marker=p_markers.get(P, "o"),
            marker = mesh_q_markers.get(mesh_q, "o"),
            linestyle="None",
            edgecolors="k",
            linewidths=0.6,
            alpha=0.75,
            **mesh_styles[mesh_q],
        )

        # def plateau1_then_cubic_tail(x, xc):
        #     x = np.asarray(x, dtype=float)
        #     x_safe = np.maximum(x, 1e-12)
        #     return np.where(x_safe <= xc, 1.0, (xc / x_safe)**3)

        # def plateau1_then_power_tail(x, xc, n):
        #     x = np.asarray(x, dtype=float)
        #     x_safe = np.maximum(x, 1e-12)
        #     return np.where(x_safe <= xc, 1.0, (xc / x_safe)**n)

        # def smooth_cubic(x, xc):
        #     x = np.asarray(x, dtype=float)
        #     return 1.0 / (1.0 + (x / xc)**3)

        # popt, pcov = curve_fit(
        #     plateau1_then_power_tail,
        #     x,
        #     y,
        #     p0=(0.9, 3.0),                 # initial guess: xc~0.9, exponent~3
        #     bounds=([0.1, 0.5], [5.0, 10.0])
        # )

        # xc_fit, n_fit = popt
        # print(f"Mesh q: {mesh_q}, Fit xc = {xc_fit:.5g}, n = {n_fit:.5g}")

        # xfit = np.linspace(np.min(x), np.max(x), 500)
        # yfit = plateau1_then_power_tail(xfit, xc_fit, n_fit)

        # ax.plot(
        #     xfit, yfit,
        #     **mesh_styles[mesh_q],
        #     lw=1.5,
        #     linestyle="--",
        #     label=fr"Fit: $f(x)=1$ for $xl \leq {xc_fit:.2f}$, $( {xc_fit:.2f}/x)^3$ for $x > {xc_fit:.2f}$"
        # )

        # def fit_func(x, xc, n):
        #     return np.where(x <= xc, 1.0, (xc / x)**n)

        # fit = fit_func(x, 0.91555, 3.5385)
        # ax.plot(
        #     x,
        #     fit / (Ra/(0.5*Lb))**3,
        #     linestyle="--",
        #     color=mesh_styles[mesh_q]["color"],
        #     alpha=0.5,
        # )

        plotted_p.add(P)
        plotted_meshes.add(mesh_q)

ax.set_title(f"Dimensionless conductance vs cross-sectional area (run {RUN}, G={G_FIXED})")
ax.set_xlabel(r"Relative bubble length $\phi_r = (0.5 \cdot L_{bub})/R_{throat}$")
ax.set_ylabel(r"Relative throat conductance $\left(C_w/C_a \right) (R_c / (0.5 \cdot L_b))$")
ax.grid(True)

#ax.set_xscale("log")
ax.set_yscale("log")
# ax.set_xlim(0, 3.5)
# ax.set_ylim(0, 1.2)

def plateau1_then_cubic_tail(x, xc):
    x = np.asarray(x, dtype=float)
    x_safe = np.maximum(x, 1e-12)
    return np.where(x_safe <= xc, 1.0, (xc / x_safe)**3)

def fixed_cubic(x, xc):
    x = np.asarray(x, dtype=float)
    return np.where(x <= xc, 1.0, (xc / x)**3)

all_x = np.asarray(all_x, dtype=float)
all_y = np.asarray(all_y, dtype=float)

# mask for fitting
mask = np.isfinite(all_x) & np.isfinite(all_y) & (all_x > 1.0)

# -------------------- CURVED POWER TAIL FIT --------------------
def curved_power_tail(x, xc, n, q):
    x = np.asarray(x, dtype=float)
    x_safe = np.maximum(x, 1e-12)

    z = np.maximum(x_safe / xc - 1.0, 0.0)

    return np.exp(-n * np.log1p(z)**q)

popt, pcov = curve_fit(
    curved_power_tail,
    all_x[mask],
    all_y[mask],
    p0=(0.90, 3.0, 1.4),          # xc, n, q
    bounds=([0.7, 0.5, 0.5], [1.2, 12.0, 3.0])
)

xc_fit, n_fit, q_fit = popt

print(f"Global fit: xc = {xc_fit:.5g}, n = {n_fit:.5g}, q = {q_fit:.5g}")

xfit = np.linspace(np.min(all_x), np.max(all_x), 500)
yfit = curved_power_tail(xfit, xc_fit, n_fit, q_fit)


# ------------- Fixed sharp tail for comparison -------------
# def sharp_decay_tail(x, xc, lam, n):
#     x = np.asarray(x, dtype=float)
#     z = np.maximum(x - xc, 0.0)
#     return np.exp(-(z / lam)**n)

# popt, pcov = curve_fit(
#     sharp_decay_tail,
#     all_x[mask],
#     all_y[mask],
#     p0=(0.90, 0.25, 2.0),          # xc, lam, n
#     bounds=([0.7, 0.02, 1.0], [1.2, 2.0, 8.0])
# )

# xc_fit, lam_fit, n_fit = popt
# print(f"xc={xc_fit:.4g}, lambda={lam_fit:.4g}, n={n_fit:.4g}")

# xfit = np.linspace(np.min(all_x), np.max(all_x), 500)
# yfit = sharp_decay_tail(xfit, xc_fit, lam_fit, n_fit)


# xfit = np.linspace(np.min(all_x), np.max(all_x), 500)
xc=0.91
# yfit = fixed_cubic(xfit, xc)

ax.plot(
    xfit, yfit,
    color="k", linestyle="--",
    lw=1.8,
    label=fr"Fit$"
)

# mesh_legend = [
#     Line2D([0], [0],
#            color=mesh_styles[k]["color"],
#            linestyle="-",
#            lw=2.0,
#            label=mesh_labels.get(k, k))
#     for k in MESH_LIST if k in plotted_meshes
# ]

# leg1 = ax.legend(handles=mesh_legend, title="Throat radius", loc="center left")
# ax.add_artist(leg1)

# p_legend = [
#     Line2D([0], [0],
#            color="k",
#            marker=p_markers.get(p, "o"),
#            linestyle="None",
#            markersize=6,
#            label=f"{p} Pa")
#     for p in sorted(plotted_p)
# ]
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

leg1 = ax.legend(handles=mesh_legend, title="Throat radius", loc="lower left")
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


fit_text = (
    r"$f(x)=1,\; x\leq x_c$" "\n"
    r"$f(x)=\left(x_c/x\right)^3,\; x>x_c$" "\n"
    fr"$x_c = {xc}$"
)

ax.text(
    0.7, 0.65,
    fit_text,
    transform=ax.transAxes,
    fontsize=11,
    verticalalignment="top",
    bbox=dict(
        boxstyle="round",
        facecolor="white",
        edgecolor="black",
        alpha=0.9
    )
)

plt.tight_layout()
plt.show()