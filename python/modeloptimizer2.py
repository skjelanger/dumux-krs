import numpy as np
import matplotlib.pyplot as plt
import csv
from pathlib import Path

# ---------------- constants ----------------
UM_TO_M = 1e-6
A_FIXED = 1.0  # a is fixed to 1

# ---------------- paths ----------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (SCRIPT_DIR / "bubble-velocity-data").resolve()

RUN_TAG = "G5"
MESH_QUALITY = "normal_quart"
RUN_FOLDER = f"run{RUN_TAG}_{MESH_QUALITY}"

# ---- choose G values ----
G_list = [1, 50, 100]
G_FIT = 1  # fit b only from this G

# ---------------- physics ----------------
muw = 4.656e-4
mun = 2.268e-5
drho = 983.19 - 1.156
g0 = 9.81

# channel cross-section used in the volume-fraction definition
A_THROAT = (101e-6) ** 2  # m^2

# ---------------- helpers ----------------
def stokes_csv_path(run_folder: str, mesh_quality: str, g_force: int) -> Path:
    return (DATA_DIR / run_folder /
            f"result_{mesh_quality}_{g_force}G_0Pa.csv").resolve()

def HR_velocity(R_um, g_force):
    """Hadamard–Rybczynski scale; depends on g_force."""
    R_m = np.asarray(R_um, float) * UM_TO_M
    factor = (muw + mun) / (2 * muw + 3 * mun)
    return ((2/3) * R_m**2 * (g_force * g0) * drho / muw) * factor

def bubble_volume_from_R_um(R_um):
    R_m = np.asarray(R_um, float) * UM_TO_M
    return (4.0/3.0) * np.pi * R_m**3

def channel_volume_from_R_um(R_um):
    """V_channel = A_THROAT * (2R)."""
    R_m = np.asarray(R_um, float) * UM_TO_M
    L_m = 2.0 * R_m
    return A_THROAT * L_m

def phi_from_volume_fraction(R_um):
    Vbub = bubble_volume_from_R_um(R_um)
    Vchan = channel_volume_from_R_um(R_um)
    with np.errstate(divide="ignore", invalid="ignore"):
        return Vbub / Vchan

def psi_from_volume_fraction(R_um):
    return 1.0 - phi_from_volume_fraction(R_um)

# ---------------- I/O ----------------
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

# ---------------- model + fit ----------------
def model_velocity(R_um, g_force, a, b):
    HR = HR_velocity(R_um, g_force)
    psi = np.clip(psi_from_volume_fraction(R_um), 1e-12, None)
    return a * (psi ** b) * HR

def fit_b_with_a_fixed(R_um, Vb, g_force, a=A_FIXED):
    R_um = np.asarray(R_um, float)
    Vb = np.asarray(Vb, float)

    HR = HR_velocity(R_um, g_force)
    psi = psi_from_volume_fraction(R_um)

    x = np.log(psi)
    y = np.log(Vb / (a * HR))

    b_hat = np.dot(x, y) / np.dot(x, x)

    V_pred = model_velocity(R_um, g_force, a, b_hat)
    rmse = np.sqrt(np.mean((Vb - V_pred) ** 2))
    return b_hat, rmse

def rmse_for_G(R_um, Vb, g_force, b_hat):
    V_pred = model_velocity(R_um, g_force, A_FIXED, b_hat)
    return np.sqrt(np.mean((Vb - V_pred) ** 2))

# ---------------- main ----------------

# 1) Fit ONLY at G_FIT
r_fit, vb_fit = load_stokes_no_dp(RUN_FOLDER, MESH_QUALITY, G_FIT)
b_hat, rmse_fit= fit_b_with_a_fixed(r_fit, vb_fit, g_force=G_FIT)

print("\n==== FIT (reference, VOLUME fraction) ====")
print(f"G_FIT = {G_FIT}")
print(f"a (fixed) = {A_FIXED}")
print(f"b_hat = {b_hat:.6g}")
print(f"RMSE(G={G_FIT}) = {rmse_fit:.6e}")

# 2) Plot + evaluate RMSE for ALL G
plt.figure(figsize=(7.5, 5.5))

for G in G_list:
    r, vb = load_stokes_no_dp(RUN_FOLDER, MESH_QUALITY, G)
    phi = phi_from_volume_fraction(r)

    # data
    plt.scatter(r, vb, s=25, marker="d", label=f"Data G={G}")

    # fit using SAME b_hat but HR(G) changes
    R_fit = np.linspace(np.nanmin(r), np.nanmax(r), 600)
    phi_fit = phi_from_volume_fraction(R_fit)
    V_fit = model_velocity(R_fit, g_force=G, a=A_FIXED, b=b_hat)

    plt.plot(R_fit, V_fit, linestyle=":", linewidth=2)

    HR_fit = HR_velocity(R_fit, G)
    plt.plot(R_fit, HR_fit, linestyle=":", linewidth=1.0, alpha=0.6,
         color="C5")

    rmse_G = rmse_for_G(r, vb, G, b_hat)
    print(f"RMSE(G={G}) = {rmse_G:.6e}")

# annotation
fit_text = (
    r"$U_b = (1-\phi)^b\,V_{HR}(G)$" "\n"
    rf"$b = {b_hat:.4g}$ (fit at $G={G_FIT}$)""\n"
    r"$\phi = V_\mathrm{bubble}/V_\mathrm{channel}$"
)
plt.text(
    0.01, 0.85, fit_text,
    transform=plt.gca().transAxes,
    fontsize=10,
    va="top",
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
)

plt.xlabel(r"Bubble radius [$\mu m$]")
plt.ylabel("Bubble velocity [m/s]")
plt.title("Bubble velocity (single fit scaled across G)")
plt.grid(True)
plt.legend(loc="best", fontsize=8)
plt.tight_layout()
plt.show()
