#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Generate quarter-domain pill-bubble meshes for bubble-velocity runs.

Current preset names use
``pill2<LENGTH><RESOLUTION><THROAT_RADIUS_UM>_quart``. The first word after
``pill2`` selects throat length (short=100, normal=200, long=300, and
extreme=600 micrometres); the second selects the CGAL mesh-size preset. The
number is the throat radius in micrometres, and ``quart`` denotes the quarter
symmetry domain. Output files add ``channel_r<BUBBLE_RADIUS_UM>_`` in front.
"""

import os

# Keep every stage of pill-mesh generation single-threaded. Subprocesses
# inherit these limits, and they are set before NumPy/VTK initialize their
# optional OpenMP, BLAS, or TBB backends.
for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "TBB_NUM_THREADS",
    "VTK_SMP_MAX_THREADS",
):
    os.environ[variable] = "1"
os.environ["OMP_DYNAMIC"] = "FALSE"

import subprocess
from pathlib import Path
import shutil
import time
import numpy as np
import pyvista as pv
import meshio

import numpy as np
import meshio
import pyvista as pv

from vtkmodules.vtkCommonCore import vtkObject
vtkObject.GlobalWarningDisplayOff()

import csv
import re
import traceback
from datetime import datetime
import shutil
def append_summary_csv(csv_path: Path, row: dict):
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    if csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            existing_rows = list(reader)
            existing_fieldnames = reader.fieldnames or []
    else:
        existing_rows = []
        existing_fieldnames = []

    fieldnames = list(dict.fromkeys([*existing_fieldnames, *row.keys()]))

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for existing_row in existing_rows:
            writer.writerow({k: existing_row.get(k, "") for k in fieldnames})
        writer.writerow({k: row.get(k, "") for k in fieldnames})

def z_length_off(off_path: str):
    mesh = pv.read(str(off_path))
    surf = mesh.extract_surface(algorithm="dataset_surface").triangulate().clean()
    xmin, xmax, ymin, ymax, zmin, zmax = surf.bounds
    return abs(zmax-zmin)


def has_usable_off_surface(off_path: Path) -> bool:
    """Return whether an OFF file declares a non-empty polygon surface."""
    try:
        with off_path.open("r", encoding="utf-8") as off_file:
            if off_file.readline().strip() != "OFF":
                return False
            counts = off_file.readline().split()
        return len(counts) >= 2 and int(counts[0]) > 0 and int(counts[1]) > 0
    except (OSError, UnicodeError, ValueError):
        return False

def analyze_xy_plane_at_z0(msh_path, z0=0.0, strip_lines=True):
    m = meshio.read(str(msh_path))
    pts = m.points

    tets = m.cells_dict.get("tetra")
    if tets is None or len(tets) == 0:
        raise ValueError(f"No tetra cells found in {msh_path}")

    # Build PyVista UnstructuredGrid from tetrahedra
    # VTK cell array format: [4, n0, n1, n2, n3, 4, ...]
    n_cells = len(tets)
    cells = np.hstack([np.full((n_cells, 1), 4, dtype=np.int64), tets.astype(np.int64)]).ravel()

    celltypes = np.full(n_cells, pv.CellType.TETRA, dtype=np.uint8)
    grid = pv.UnstructuredGrid(cells, celltypes, pts)

    # Slice the VOLUME by plane z=z0 to get cross-section polygons (triangles)
    slc = grid.slice(normal=(0, 0, 1), origin=(0, 0, float(z0))).triangulate()
    wetting_area = float(slc.area)

    return wetting_area

def fmt_s(seconds: float) -> str:
    return f"{seconds:.2f}s"


def parse_evolver_energy_residual(stdout: str) -> float | None:
    """Extract the final rel_dE value printed by run_evolver.py, if present."""
    for line in reversed(stdout.splitlines()):
        m = re.search(r"rel_dE=([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)", line)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                return None
    return None


def parse_evolver_verr(stdout: str) -> float | None:
    """Extract the final Verr value printed by run_evolver.py, if present."""
    for line in reversed(stdout.splitlines()):
        m = re.search(r"Verr=([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)", line)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                return None
    return None


def parse_evolver_convergence(stdout: str, *, tolE: float = 1e-4, tolVerr: float = 1e-10) -> dict[str, object]:
    rel_dE = parse_evolver_energy_residual(stdout)
    verr = parse_evolver_verr(stdout)

    if rel_dE is None or verr is None:
        return {
            "rel_dE": rel_dE,
            "verr": verr,
            "converged": False,
            "status": "unknown",
            "recommendation": "inspect evolver output",
        }

    converged = (rel_dE < tolE) and (abs(verr) < tolVerr)
    status = "converged" if converged else "not converged"
    recommendation = "keep" if converged else "retry or inspect geometry"

    return {
        "rel_dE": rel_dE,
        "verr": verr,
        "converged": converged,
        "status": status,
        "recommendation": recommendation,
    }


def run_checked(cmd, cwd: Path):
    res = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed\nCWD: {cwd}\nCMD: {' '.join(map(str, cmd))}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}\n"
        )
    return res

def _unique_rows(a: np.ndarray) -> np.ndarray:
    """Return unique rows of an (n,k) int array, preserving arbitrary order."""
    if a.size == 0:
        return a
    # Use a structured view for fast row-uniqueness
    b = np.ascontiguousarray(a)
    dtype = np.dtype((np.void, b.dtype.itemsize * b.shape[1]))
    _, idx = np.unique(b.view(dtype), return_index=True)
    return b[np.sort(idx)]

def convert_mesh_medit_to_msh2_meshio(
    in_mesh: Path,
    out_msh: Path,
    *,
    keep: tuple[str, ...] = ("tetra",),
    dedup: bool = False,
):
    import numpy as np
    import meshio

    mesh = meshio.read(str(in_mesh))

    new_cells = []
    for block in mesh.cells:  # CellBlock objects
        cell_type = block.type
        data = block.data
        if cell_type not in keep:
            continue
        before = len(data)
        data_sorted = np.sort(data, axis=1)  # canonicalize orientation
        data2 = _unique_rows(data_sorted) if dedup else data
        after = len(data2)

        if dedup and after < before:
            print(f"[meshio] WARNING: {cell_type}: removed {before - after} duplicates "
                f"({before} → {after})")
        new_cells.append((cell_type, data2))

    out = meshio.Mesh(
        points=mesh.points,
        cells=new_cells,
    )
    meshio.write(str(out_msh), out, file_format="gmsh22", binary=False)

def check_bubble_inside_channel(
    off_path: Path,
    throat_radius_um: float,
    delta: float,
    *,
    wall_tol: float = 1e-6,
    max_effective_overshoot_fraction: float = 0.15,
):
    mesh = pv.read(str(off_path))
    surf = mesh.extract_surface(algorithm="dataset_surface").triangulate().clean()

    xmin, xmax, ymin, ymax, zmin, zmax = surf.bounds

    # Internal Evolver scale: 100 µm = 1 length unit.
    wall_half_width = throat_radius_um / 100.0
    effective_half_width = wall_half_width * (1.0 - delta)
    film_thickness_internal = wall_half_width - effective_half_width

    max_abs_xy = max(abs(xmin), abs(xmax), abs(ymin), abs(ymax))

    # Absolute overshoot relative to the effective bubble bound.
    effective_overshoot = max(0.0, max_abs_xy - effective_half_width)

    # Allow a small fraction of the intended film thickness to be consumed.
    effective_tol = max_effective_overshoot_fraction * film_thickness_internal

    # But never allow crossing the actual physical wall.
    if max_abs_xy > wall_half_width + wall_tol:
        raise RuntimeError(
            "Bubble geometry escaped the physical throat wall:\n"
            f"max(|x|, |y|) = {max_abs_xy:.8g}\n"
            f"physical wall limit = {wall_half_width:.8g}\n"
            f"effective bubble limit = {effective_half_width:.8g}"
        )

    if effective_overshoot > effective_tol:
        raise RuntimeError(
            "Bubble geometry escaped the effective throat bounds too much:\n"
            f"max(|x|, |y|) = {max_abs_xy:.8g}\n"
            f"effective bubble limit = {effective_half_width:.8g}\n"
            f"physical wall limit = {wall_half_width:.8g}\n"
            f"effective overshoot = {effective_overshoot:.8g}\n"
            f"allowed effective overshoot = {effective_tol:.8g}"
        )

    if effective_overshoot > 0.0:
        print(
            "    WARNING: bubble slightly exceeds effective film bound: "
            f"overshoot={effective_overshoot:.6g} internal units "
            f"({100.0*effective_overshoot:.6g} µm), "
            f"allowed={effective_tol:.6g} internal units "
            f"({100.0*effective_tol:.6g} µm)"
        )

    return {
        "xmin": xmin,
        "xmax": xmax,
        "ymin": ymin,
        "ymax": ymax,
        "zmin": zmin,
        "zmax": zmax,
        "half_width": effective_half_width,
        "wall_half_width": wall_half_width,
        "max_abs_xy": max_abs_xy,
        "effective_overshoot": effective_overshoot,
        "effective_tol": effective_tol,
    }

def cgal_bubble_all_radii(
    radii: list[int],
    mesh_quality: str,
    mesh_dir: Path,
    throat_radius_um: int,
    *,
    force: bool = False,
    force_evolver: bool = False,
):
    # Direct-h preset naming:
    #   pill2<LENGTH><RESOLUTION><THROAT_RADIUS_UM>_quart
    # LENGTH:     short=100, normal=200, long=300, extreme=600 micrometres.
    # RESOLUTION: coarsest=0.06, coarser=0.05, coarse=0.04, okay=0.035,
    #             normal=0.03, fine=0.025, finer=0.02 internal units.
    # "pill2" selects delta=0.01 (a 1% wall-film allowance), while "quart"
    # identifies the quarter-symmetry domain. Legacy Ntarget presets below do
    # not contain a separate resolution word.
    MESH_PRESETS = {
        # Old mesh types:
        "pill2normal10_quart": dict(Ntarget=40000), # actual elements is 130-330k
        "pill2normal25_quart": dict(Ntarget=100000), # actual elements is 130-330k
        "pill2short25_quart": dict(Ntarget=50000),
        "pill2short40_quart": dict(Ntarget=100000),
        "pill2normal40_quart": dict(Ntarget=120000), # actual elements is 250-330k
        "pill2normal50_quart": dict(Ntarget=120000), # actual elements is 250-330k
        "pill2long25_quart": dict(Ntarget=140000), # actual elements is ...
        "pill2long40_quart": dict(Ntarget=140000), # actual elements is ...
        "pill2long50_quart": dict(Ntarget=140000), # actual elements is ...
        # New mesh types:
        "pill2normalnormal25_quart": dict(h=0.03), # direct CGAL mesh size in internal units
        "pill2normalnormal40_quart": dict(h=0.03), # direct CGAL mesh size in internal units
        "pill2normalnormal50_quart": dict(h=0.03), # direct CGAL mesh size in internal units
        "pill2shortnormal25_quart": dict(h=0.03), # direct CGAL mesh size in internal units
        "pill2shortnormal40_quart": dict(h=0.03), # direct CGAL mesh size in internal units
        "pill2longnormal25_quart": dict(h=0.03), # direct CGAL mesh size in internal units
        "pill2longnormal40_quart": dict(h=0.03), # direct CGAL mesh size in internal units
        "pill2shortnormal50_quart": dict(h=0.03), # direct CGAL mesh size in internal units
        "pill2extremenormal25_quart": dict(h=0.03), # direct CGAL mesh size in internal units

        "pill2normalcoarsest25_quart": dict(h=0.06), # direct CGAL mesh size in internal units
        "pill2normalcoarser25_quart": dict(h=0.05), # direct CGAL mesh size in internal units
        "pill2normalcoarse25_quart": dict(h=0.04), # direct CGAL mesh size in internal units
        "pill2normalokay25_quart": dict(h=0.035), # direct CGAL mesh size in internal units
        "pill2normalfine25_quart": dict(h=0.025), # direct CGAL mesh size in internal units
        "pill2normalfiner25_quart": dict(h=0.02), # direct CGAL mesh size in internal units
        
        "pill2shortfiner25_quart": dict(h=0.02), # direct CGAL mesh size in internal units
        "pill2longfiner25_quart": dict(h=0.02), # direct CGAL mesh size in internal units
        "pill2normalfiner40_quart": dict(h=0.02), # direct CGAL mesh size in internal units
        "pill2shortfiner40_quart": dict(h=0.02), # direct CGAL mesh size in internal units
        }

    if mesh_quality not in MESH_PRESETS:
        raise ValueError(f"Unknown mesh_quality '{mesh_quality}'. Options: {list(MESH_PRESETS)}")
    mesh_setting = MESH_PRESETS[mesh_quality]
    Ntarget = mesh_setting.get("Ntarget", 1)
    h = mesh_setting.get("h")

    def compute_effective_h(target_tets: int, throat_radius_um: int, throat_length_um: int) -> float:
        if h is not None:
            return float(h)
        width = throat_radius_um / 100.0
        height = throat_length_um / 100.0
        v_inner = width * width * height
        # Use the same rough estimate as the CGAL executable.
        C = 0.032
        return (v_inner / (C * target_tets)) ** (1.0 / 3.0)

    if "pill2" in mesh_quality:
        delta = 0.01
    else:
        delta = 0.0

    if "short" in mesh_quality:
        throat_length_um = 100
    elif "long" in mesh_quality:
        throat_length_um = 300
    elif "extreme" in mesh_quality:
        throat_length_um = 600
    else:
        throat_length_um = 200

    print(f"Throat width set to {throat_radius_um} µm, delta {delta}.")

    script_dir = Path(__file__).resolve().parent

    mesh_dir.mkdir(parents=True, exist_ok=True)

    # Geometry cache is shared by throat-radius family, not by mesh preset.
    # This lets long/normal variants reuse the same generated bubble.off for the same
    # throat radius and bubble radius.
    work_root = (mesh_dir.parent / f"_work_throat{throat_radius_um}").resolve()
    work_root.mkdir(parents=True, exist_ok=True)

    # Always locate run_evolver.py relative to THIS script
    run_evolver_py = (script_dir / "run_evolver.py").resolve()
    if not run_evolver_py.exists():
        raise FileNotFoundError(f"run_evolver.py not found at: {run_evolver_py}")

    repo_root = script_dir.parents[2]
    cgal_exe = (repo_root / "build-cmake/appl/cgal-mesher/cgal_pill_mesher").resolve()
    if not cgal_exe.exists():
        raise FileNotFoundError(f"CGAL mesher executable not found: {cgal_exe}")

    gmsh = shutil.which("gmsh")
    if not gmsh:
        raise RuntimeError("gmsh not found on PATH (needed to convert .mesh -> .msh).")

    summary_csv = mesh_dir / f"mesh_summary_{mesh_quality}.csv"

    out_paths: list[Path] = []

    for R_um in radii:
        # Keep a stable work directory per radius so successful Evolver outputs can be reused
        run_workdir = (work_root / f"r{R_um}").resolve()
        run_workdir.mkdir(parents=True, exist_ok=True)

        bubble_off = run_workdir / "bubble.off"
        bubble_mesh = run_workdir / "bubble.mesh"

        msh_name = f"channel_r{R_um}_{mesh_quality}.msh"
        msh_path = (mesh_dir / msh_name).resolve()

        rebuild_mesh = force or force_evolver
        if msh_path.exists() and not rebuild_mesh:
            print(f"[skip] exists: {msh_path.name}")
            out_paths.append(msh_path)
            continue
        if msh_path.exists() and rebuild_mesh:
            msh_path.unlink()

        print(f"\n==== {msh_name} (R={R_um}) ====")
        t00 = time.time()

        try:
            if rebuild_mesh:
                bubble_mesh.unlink(missing_ok=True)

            if force_evolver:
                bubble_off.unlink(missing_ok=True)

            reuse_evolver = (
                not force_evolver
                and has_usable_off_surface(bubble_off)
            )

            # 1) run evolver (converge + export OFF) unless a valid OFF already exists
            if reuse_evolver:
                print(f"[Evolver] reusing existing bubble.off: {bubble_off}")
                resE = None
            else:
                if force_evolver:
                    print("[Evolver] forcing re-run of Evolver")
                else:
                    print("[Evolver] generating bubble.off ...")
                t0 = time.time()
                resE = run_checked(
                    [
                        "python3",
                        str(run_evolver_py),
                        "--rad", str(R_um/100),
                        "--workdir", str(run_workdir),
                        "--throatradius", str(throat_radius_um),
                        "--delta", str(delta),
                        "--tolE", "1e-5",
                        "--tolVerr", "1e-11",
                        "--max-iters", "25",
                        "--required-good-iters", "1",
                    ],
                    cwd=script_dir,
                )
                print(f"    evolver done in {fmt_s(time.time() - t0)}")

            if resE is not None:
                evolver_convergence = parse_evolver_convergence(
                    resE.stdout,
                    tolE=1e-5,
                    tolVerr=1e-11,
                )
                evolver_energy_residual = evolver_convergence["rel_dE"]
                evolver_verr = evolver_convergence["verr"]
                evolver_converged = bool(evolver_convergence["converged"])
                evolver_convergence_status = str(evolver_convergence["status"])
                evolver_convergence_recommendation = str(evolver_convergence["recommendation"])

                if evolver_energy_residual is not None and evolver_verr is not None:
                    print(
                        f"    evolver convergence: {evolver_convergence_status} "
                        f"(rel_dE={evolver_energy_residual:.6e}, Verr={evolver_verr:.6e})"
                    )
                else:
                    print("    evolver convergence: unknown (could not parse rel_dE/Verr)")
            else:
                evolver_energy_residual = None
                evolver_verr = None
                evolver_converged = True
                evolver_convergence_status = "reused"
                evolver_convergence_recommendation = "keep"
                print("    evolver convergence: reused existing bubble.off")

            if not bubble_off.exists() or bubble_off.stat().st_size == 0:
                raise RuntimeError(f"Evolver did not produce {bubble_off}")

            bounds_info = check_bubble_inside_channel(
                bubble_off,
                throat_radius_um=throat_radius_um,
                delta=delta,
            )

            print(
                "    bubble bounds: "
                f"x=[{bounds_info['xmin']:.6g}, {bounds_info['xmax']:.6g}], "
                f"y=[{bounds_info['ymin']:.6g}, {bounds_info['ymax']:.6g}], "
                f"limit=±{bounds_info['half_width']:.6g}"
            )

            # show last few iter lines from evolver when we actually ran it
            if resE is not None:
                for line in resE.stdout.splitlines():
                    if (
                        "Using FE file" in line
                        or line.strip().startswith("iter")
                        or "gogo_final" in line
                        or "Warning" in line
                    ):
                        print("   ", line)

            effective_throat_radius_um = throat_radius_um * (1.0 - delta)

            curvature_radius_um = 0.0
            meanK_um = np.nan
            maxK_um = np.nan

            if R_um <= effective_throat_radius_um:
                curvature_radius_um = float(R_um)
                meanK_um = 1.0/curvature_radius_um
                maxK_um = meanK_um

            bubble_length = z_length_off(bubble_off)
            print("bubble length", bubble_length)

            # 2) CGAL mesher
            print("[CGAL] meshing ...")
            t0 = time.time()
            cgal_cmd = [str(cgal_exe), str(Ntarget), str(R_um/100), str(bubble_off), str(throat_radius_um), str(throat_length_um)]
            effective_h = compute_effective_h(Ntarget, throat_radius_um, throat_length_um)
            if h is not None:
                cgal_cmd += ["--h", str(h)]
                print(f"    CGAL mesh size h={h}")
            else:
                print(f"    CGAL target tets={Ntarget}; derived h={effective_h:.6g}")
            res = run_checked(cgal_cmd, cwd=run_workdir)
            print(f"    mesher done in {fmt_s(time.time() - t0)}")

            if not bubble_mesh.exists() or bubble_mesh.stat().st_size == 0:
                raise RuntimeError(f"CGAL mesher did not produce {bubble_mesh}")

            # print summary lines from CGAL output
            for line in res.stdout.splitlines():
                if ("Number of tetrahedra:" in line) or ("h value" in line):
                    print("   ", line.strip())

            # 3) Convert .mesh -> .msh (meshio)
            print("[meshio] converting ...")
            t0 = time.time()
            convert_mesh_medit_to_msh2_meshio(
                bubble_mesh,
                msh_path,
                keep=("tetra","triangle"), 
                dedup=True, # removes duplicate tets (by identical node connectivity)
            )

            # 4) Gmsh sanity check
            m = meshio.read(str(msh_path))
            tets = m.cells_dict.get("tetra")
            print("    tetrahedra:", 0 if tets is None else len(tets))
            print(f"    wrote: {msh_path} ({msh_path.stat().st_size/1e6:.2f} MB)")
            print(f"    convert done in {fmt_s(time.time() - t0)}")

            out_paths.append(msh_path)

            # Analyze plane
            wetting_area = analyze_xy_plane_at_z0(msh_path, z0=0.0)
            print(f"    cross-section area (Z=0): {wetting_area:.6e}")

            if curvature_radius_um == 0:
                throat_radius_m = throat_radius_um * 1e-6
                film_thickness_m = delta * throat_radius_m
                thin_film_area = 2 * throat_radius_m * film_thickness_m - film_thickness_m**2
                effective_wetting_area = wetting_area - thin_film_area
                curvature_radius_m = np.sqrt(effective_wetting_area / (1 - (np.pi/4)))
                curvature_radius_um = curvature_radius_m * 1e6            
                meanK_um = 1/curvature_radius_um
                maxK_um = meanK_um
                print(f"Curvature radius in corner area: {curvature_radius_um} µm.")

                # A_{corner} = R_c^2 \left(1 - \frac{\pi}{4}\right

            print(f"[Done] {msh_name} completed in {fmt_s(time.time() - t00)}")

            row = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "mesh_name": msh_name,
                "R_um": R_um,
                "throat_xy_um": throat_radius_um,
                "bubble_max_abs_xy": bounds_info["max_abs_xy"],
                "bubble_effective_half_width": bounds_info["half_width"],
                "bubble_wall_half_width": bounds_info["wall_half_width"],
                "bubble_effective_overshoot": bounds_info["effective_overshoot"],
                "bubble_effective_overshoot_tol": bounds_info["effective_tol"],
                "bubble_effective_overshoot_fraction_of_tol": (
                    bounds_info["effective_overshoot"] / bounds_info["effective_tol"]
                    if bounds_info["effective_tol"] > 0.0
                    else np.nan
                ),
                "bubble_effective_bound_warning": bounds_info["effective_overshoot"] > 0.0,
                "mean_curvature_um": meanK_um,
                "max_curvature_um": maxK_um,
                "curvature_radius_um": curvature_radius_um,
                "wetting_area_z0": wetting_area,
                "bubble_length": bubble_length,
                "bubble_length_um": bubble_length*100, # scaling since the measured file is in terms of 100µm scale.
                "evolver_energy_residual": evolver_energy_residual,
                "evolver_verr": evolver_verr,
                "evolver_converged": evolver_converged,
                "evolver_convergence_status": evolver_convergence_status,
                "evolver_convergence_recommendation": evolver_convergence_recommendation,
                "cgal_h": effective_h,
                "n_tetra": int(0 if tets is None else len(tets)),
            }
            append_summary_csv(summary_csv, row)
            print(f"[CSV] appended: {summary_csv}")
        except Exception as exc:
            print(f"[ERROR] Failed for {msh_name}: {exc}")
            traceback.print_exc()
            continue

    print(f"\nGenerated/verified {len(out_paths)} meshes for {mesh_quality}.")
    return out_paths

if __name__ == "__main__":
    RUN_CONFIGS = {
        # New direct-h names
        "pill2normalcoarsest25_quart": {
            "throat_radius_um": 25,
            "radii": [40, 39, 38, 37, 36, 34, 32, 30, 28, 26, 24, 23, 20, 17, 15, 12, 10, 8, 5, 3]
        },
        "pill2normalcoarser25_quart": {
            "throat_radius_um": 25,
            "radii": [40, 39, 38, 37, 36, 34, 32, 30, 28, 26, 24, 23, 20, 17, 15, 12, 10, 8, 5, 3]
        },
        "pill2normalcoarse25_quart": {
            "throat_radius_um": 25,
            "radii": [40, 39, 38, 37, 36, 34, 32, 30, 28, 26, 24, 23, 20, 17, 15, 12, 10, 8, 5, 3]
        },
        "pill2normalokay25_quart": {
            "throat_radius_um": 25,
            "radii": [40, 39, 38, 37, 36, 34, 32, 30, 28, 26, 24, 23, 20, 17, 15, 12, 10, 8, 5, 3]
        },
        "pill2normalfine25_quart": {
            "throat_radius_um": 25,
            "radii": [40, 38, 36, 34, 32, 30, 28, 26, 24, 23, 20, 17, 15, 10, 8, 5, 3],
        },
        "pill2normalfiner25_quart": {
            "throat_radius_um": 25,
            "radii": [40, 38, 36, 34, 32, 30, 28, 26, 24, 23, 20, 17, 15, 10, 8, 5, 3],
        },

        "pill2shortfiner25_quart": {
            "throat_radius_um": 25,
            "radii": [34, 32, 30, 28, 26, 24, 23, 20, 17, 15, 12, 10, 8, 5, 3]
        },
        "pill2longfiner25_quart": {
            "throat_radius_um": 25,
            "radii": [50, 45, 40, 39, 38, 37, 36, 34, 30, 26, 24, 23, 20]
        },

        "pill2normalfiner40_quart": {
            "throat_radius_um": 40,
            "radii": [64, 62, 60, 58, 55, 50, 45, 42, 40, 38, 35, 30, 25, 20, 15, 10, 8, 6, 4, 3],
        },
        "pill2shortfiner40_quart": {
            "throat_radius_um": 40,
            "radii": [30, 25, 20, 15, 12, 10, 8, 5, 4, 3],
        },
    }

    mesh_quality = "pill2shortfiner40_quart"

    if mesh_quality not in RUN_CONFIGS:
        raise ValueError(f"Unknown mesh_quality '{mesh_quality}'. Options: {list(RUN_CONFIGS)}")

    throat_radius_um = RUN_CONFIGS[mesh_quality]["throat_radius_um"]
    RADII = RUN_CONFIGS[mesh_quality]["radii"]

    SCRIPT_DIR = Path(__file__).resolve().parent
    MESH_DIR = (SCRIPT_DIR.parent / "mesh" / mesh_quality).resolve()

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Rebuild all meshes even if outputs already exist")
    parser.add_argument("--force-evolver", action="store_true", help="Re-run Evolver for each case even if bubble.off already exists")
    args = parser.parse_args()

    cgal_bubble_all_radii(
        RADII,
        mesh_quality,
        MESH_DIR,
        throat_radius_um,
        force=args.force,
        force_evolver=args.force_evolver,
    )
