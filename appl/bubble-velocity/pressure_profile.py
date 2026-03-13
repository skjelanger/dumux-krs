import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
from pathlib import Path

# -------------------------------------------------
# Load latest timestep from DuMuX .pvd
# -------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PVD_PATH = (SCRIPT_DIR / "../../build-cmake/appl/bubble-velocity/bubble.pvd").resolve()

print("Reading:", PVD_PATH)

if not PVD_PATH.exists():
    raise FileNotFoundError(f"PVD file not found: {PVD_PATH}")

reader = pv.get_reader(str(PVD_PATH))
reader.set_active_time_value(reader.time_values[-1])
data = reader.read()

# Extract first non-empty block if MultiBlock
if isinstance(data, pv.MultiBlock):
    print(f"Loaded MultiBlock with {len(data)} blocks")
    mesh = None
    for i, block in enumerate(data):
        if block is not None and block.n_cells > 0:
            mesh = block
            print(f"Using block {i}: {type(block).__name__}, n_cells={block.n_cells}")
            break
    if mesh is None:
        raise RuntimeError("No non-empty blocks found in MultiBlock dataset")
else:
    mesh = data

print("Mesh type:", type(mesh).__name__)
print("Bounds:", mesh.bounds)
print("Point arrays:", list(mesh.point_data.keys()))
print("Cell arrays:", list(mesh.cell_data.keys()))

# -------------------------------------------------
# Settings
# -------------------------------------------------
pressure_name = "p"
n_slices = 100

# Physical parameters for hydrostatic line
rho = 983.19       # kg/m^3
g   = 9.81 * 100   # m/s^2 (981 in your simulation)

xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds

eps = 1e-9 * max(zmax - zmin, 1.0)
z_positions = np.linspace(zmin + eps, zmax - eps, n_slices)

z_vals = []
p_avg_vals = []

xmid = 0.5 * (xmin + xmax)
ymid = 0.5 * (ymin + ymax)

# -------------------------------------------------
# Slice and compute area-weighted average pressure
# -------------------------------------------------
for z in z_positions:
    slc = mesh.slice(normal=(0, 0, 1), origin=(xmid, ymid, z))

    if slc.n_cells == 0 or slc.n_points == 0:
        continue

    slc = slc.point_data_to_cell_data()

    if pressure_name not in slc.cell_data:
        raise RuntimeError(
            f"Pressure field '{pressure_name}' not found after point-to-cell conversion."
        )

    slc = slc.compute_cell_sizes(length=False, area=True, volume=False)

    areas = np.asarray(slc.cell_data["Area"], dtype=float)
    pvals = np.asarray(slc.cell_data[pressure_name], dtype=float)

    mask = np.isfinite(areas) & np.isfinite(pvals) & (areas > 0.0)
    if not np.any(mask):
        continue

    p_avg = np.sum(pvals[mask] * areas[mask]) / np.sum(areas[mask])

    z_vals.append(z)
    p_avg_vals.append(p_avg)

if not z_vals:
    raise RuntimeError("No valid slices were produced")

z_vals = np.array(z_vals)
p_avg_vals = np.array(p_avg_vals)

# -------------------------------------------------
# Hydrostatic pressure line
# -------------------------------------------------
z_rel = z_vals - zmin          # height from bottom
p_bottom = p_avg_vals[0]       # pressure at bottom slice

p_hydro = p_bottom - rho * g * z_rel

# -------------------------------------------------
# Convert height to micrometers
# -------------------------------------------------
z_rel_um = z_rel * 1e6

# -------------------------------------------------
# Plot (rotated axes)
# -------------------------------------------------
plt.figure(figsize=(4,5), dpi=200)

# pressure on x-axis, height on y-axis
plt.plot(p_avg_vals, z_rel_um, lw=2, label="Simulation")
plt.plot(p_hydro,  z_rel_um, "--", lw=2, label=r"Hydrostatic $\rho g h$")

plt.ylabel("Height z [µm]")
plt.xlabel("Pressure [Pa]")
plt.ylim(0,200)
plt.xlim(-50, 200)

plt.title("Average pressure vs height")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()