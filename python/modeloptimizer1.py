import numpy as np
import matplotlib.pyplot as plt
import csv
from pathlib import Path
import re

# ---------------- constants ----------------
UM_TO_M = 1e-6
A_FIXED = 1.0  # force a=1

# ---------------- paths ----------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()

RUN_TAG = "G4"
G_FIT = 1

FOLDER_COARSE = f"run{RUN_TAG}_coarse_quart"
FOLDER_PILL   = f"run{RUN_TAG}_pillcoarse_quart"

GEOM_CSV = (SCRIPT_DIR / "../appl/bubble-velocity/mesh/pillcoarse_quart/mesh_summary_pillcoarse_quart.csv").resolve()

def stokes_csv_path(run_folder: str, mesh_quality: str, g_force: int) -> Path:
    return (DATA_DIR / run_folder / f"result_{mesh_quality}_{g_force}G_0Pa.csv").resolve()

# ---------------- physics ----------------
muw = 4.656e-4
mun = 2.253e-5
drho = 983.19 - 1.156
gForce = 1.0

Athroat = (100e-6) ** 2  # m^2

def HR_velocity(R_um):
    R_m = np.asarray(R_um, float) * UM_TO_M
    factor = (muw + mun) / (2 * muw + 3 * mun)
    return ((2/3) * R_m**2 * (gForce * 9.81) * drho / muw) * factor

def bubble_area_from_R_um(R_um):
    R_m = np.asarray(R_um, float) * UM_TO_M
    return np.pi * R_m**2

def psi_from_area_fraction(R_um):
    Abubble = bubble_area_from_R_um(R_um)
    return 1.0 - (Abubble / Athroat)

# ---------------- I/O helpers ----------------
def load_stokes_no_dp(run_folder: str, mesh_quality: str, g_force: int):
    csv_file = stokes_csv_path(run_folder, mesh_quality, g_force)
    print("stokes csv:", csv_file)
    if not csv_file.exists():
        raise FileNotFoundError(csv_file)

    r, vb = [], []
    with open(csv_file, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("returncode") not in ("0", 0, None, ""):
                continue
            bv = row.get("bubbleVelocity", "")
            if bv in ("", None):
                continue
            r.append(float(row["radius_um"]))
            vb.append(float(bv))

    r = np.asarray(r, float)
    vb = np.asarray(vb, float)
    order = np.argsort(r)
    return r[order], vb[order]

def phi_area_from_R_um(R_um):
    Abubble = bubble_area_from_R_um(R_um)
    return Abubble / Athroat

# ---------------- fit/model (a fixed to 1) ----------------
def model_velocity(R_um, b, a=A_FIXED):
    HR = HR_velocity(R_um)
    psi = psi_from_area_fraction(R_um)
    psi = np.clip(psi, 1e-12, None)
    return a * (psi ** b) * HR

def fit_b_with_a_fixed(R_um, Vb, a=A_FIXED):
    """
    With a fixed: V = a * psi^b * HR

    log(V/(a*HR)) = b*log(psi)   -> slope through origin.
    """
    R_um = np.asarray(R_um, float)
    Vb = np.asarray(Vb, float)

    HR = HR_velocity(R_um)
    psi = psi_from_area_fraction(R_um)

    # valid mask
    m = np.isfinite(Vb) & np.isfinite(HR) & np.isfinite(psi)
    m &= (Vb > 0) & (HR > 0) & (psi > 0)

    x = np.log(psi[m])
    y = np.log(Vb[m] / (a * HR[m]))

    xx = float(np.dot(x, x))
    b_hat = float(np.dot(x, y) / xx) if xx > 0 else 0.0

    # RMSE in velocity space
    V_pred = model_velocity(R_um[m], b_hat, a=a)
    rmse = float(np.sqrt(np.mean((Vb[m] - V_pred) ** 2)))
    return b_hat, rmse

# ---------------- main ----------------
r_cq, vb_cq = load_stokes_no_dp(FOLDER_COARSE, "coarse_quart", G_FIT)

b, rmse = fit_b_with_a_fixed(r_cq, vb_cq, a=A_FIXED)
print(f"a (fixed) = {A_FIXED:.6g}")
print(f"b = {b:.6g}")
print(f"RMSE = {rmse:.6e}")

# x-axis: area fraction
phi_data = phi_area_from_R_um(r_cq)

R_fit = np.linspace(1, 50, 600)
phi_fit = phi_area_from_R_um(R_fit)

V_fit = model_velocity(R_fit, b, a=A_FIXED)
HR_fit = HR_velocity(R_fit)

mask = np.isfinite(V_fit) & np.isfinite(phi_fit)

plt.figure(figsize=(7, 5))
plt.plot(phi_fit[mask], HR_fit[mask], linestyle="--", linewidth=1.2,
         color="C1", label="Hadamard–Rybczynski")
plt.scatter(phi_data, vb_cq, marker="d", color="C2", label="Data")
plt.plot(phi_fit[mask], V_fit[mask], linestyle=":", linewidth=2,
         color="C3", label="Fit (a=1, phi=Abub/Achan)")


plt.xlabel(r"Area fraction $\phi_A = A_\mathrm{bubble}/A_\mathrm{throat}$")
plt.ylabel("Bubble velocity [m/s]")
plt.title("Bubble velocity vs area fraction (a fixed)")
plt.grid(True)
plt.legend(loc="upper right", fontsize=8)
plt.tight_layout()
plt.show()
