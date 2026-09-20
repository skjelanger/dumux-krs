#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Generate pill-bubble channel meshes using Surface Evolver and Gmsh.

Bubble surfaces are generated for a configured radius series, transformed into
the channel geometry, tetrahedralized, and summarized in a mesh metadata CSV.
This is the Gmsh-based alternative to the CGAL workflow in
``run_cgal_mesher.py``.
"""

import csv
import datetime
import shutil
import subprocess
import time
from pathlib import Path

import meshio
import numpy as np
import pyvista as pv

from vtkmodules.vtkCommonCore import vtkObject
vtkObject.GlobalWarningDisplayOff()

# ============================================================
# Configuration
# ============================================================

# Evolver geometry unit:
# from your pill mesher it looks like 1 unit = 100 µm
EVOLVER_UNIT_TO_M = 100e-6

LZ_UM = 200.0

# ============================================================
# Helpers
# ============================================================

def fmt_s(seconds: float) -> str:
    return f"{seconds:.2f}s"


def run_checked(cmd, cwd: Path):
    res = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed\n"
            f"CWD: {cwd}\n"
            f"CMD: {' '.join(map(str, cmd))}\n"
            f"STDOUT:\n{res.stdout}\n"
            f"STDERR:\n{res.stderr}\n"
        )
    return res


def analyze_xy_plane_at_z(msh_path: Path, z_value: float):
    m = meshio.read(str(msh_path))
    pts = m.points

    tets = m.cells_dict.get("tetra")
    if tets is None or len(tets) == 0:
        raise ValueError(f"No tetra cells found in {msh_path}")

    n_cells = len(tets)
    cells = np.hstack([
        np.full((n_cells, 1), 4, dtype=np.int64),
        tets.astype(np.int64)
    ]).ravel()
    celltypes = np.full(n_cells, pv.CellType.TETRA, dtype=np.uint8)

    grid = pv.UnstructuredGrid(cells, celltypes, pts)
    slc = grid.slice(normal=(0, 0, 1), origin=(0, 0, float(z_value))).triangulate()
    area = float(slc.area)

    return area

def mean_curvature_off(off_path: str):
    mesh = pv.read(str(off_path))
    surf = mesh.extract_surface().triangulate().clean()

    k1 = surf.curvature(curv_type="maximum")
    k2 = surf.curvature(curv_type="minimum")
    H = 0.5 * (k1 + k2)

    absH = np.abs(np.asarray(H, dtype=float))
    absH = absH[np.isfinite(absH) & (absH > 1e-12)]
    if absH.size == 0:
        raise ValueError(f"No positive finite curvature values found in {stl_path}")

    maxKappa = float(np.nanmax(np.abs(k1)))
    maxK = float(np.nanmax(absH))
    meanK = float(np.nanmean(absH))

    return maxK, meanK, maxKappa

    return {
        "kmax_mid_1pm": kmax_mid,
        "H_mid_1pm": H_mid,
        "Rc_from_kmax_um": Rc_from_kmax_um,
        "Rc_from_H_um": Rc_from_H_um,
        "z_length_um": zlen * 1e6,
    }

def count_tetrahedra_msh2(mesh_path: Path) -> int | None:
    """
    Count tetrahedra in a Gmsh .msh v2 file.
    Gmsh type 4  = linear tetra
    Gmsh type 11 = quadratic tetra
    """
    try:
        with mesh_path.open("r", encoding="utf-8", errors="ignore") as f:
            in_elements = False
            n_tetra = 0

            for line in f:
                s = line.strip()

                if s == "$Elements":
                    in_elements = True
                    next(f, None)  # number of elements
                    continue

                if s == "$EndElements":
                    break

                if in_elements:
                    parts = s.split()
                    if len(parts) < 2:
                        continue

                    try:
                        elem_type = int(parts[1])
                    except ValueError:
                        continue

                    if elem_type in (4, 11):
                        n_tetra += 1

            return n_tetra
    except Exception:
        return None


def stl_bounds(path: Path):
    surf = pv.read(str(path)).extract_surface().triangulate().clean()
    return surf.bounds


def stl_z_length_um(path: Path) -> float:
    xmin, xmax, ymin, ymax, zmin, zmax = stl_bounds(path)
    return (zmax - zmin) * 1e6


def write_mesh_summary(mesh_quality: str, mesh_dir: Path, summary_rows: list[dict]) -> Path:
    summary_path = (mesh_dir / f"mesh_summary_{mesh_quality}.csv").resolve()

    fieldnames = [
        "timestamp",
        "mesh_name",
        "stl_name",
        "Rt_um",
        "R_um",
        "bubble_length_um",
        "mean_curvature_um",
        "max_curvature_um",
        "max_kappa_um",
        "curvature_radius_um",
        "wetting_area_zmid",
        "n_tetra",
    ]

    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    return summary_path


def throat_xy_um_for_mesh(mesh_quality: str) -> float:
    if "10" in mesh_quality:
        return 10.0
    if "25" in mesh_quality:
        return 25.0
    if "50" in mesh_quality:
        return 50.0
    raise RuntimeError(f"Could not infer throat size from mesh_quality='{mesh_quality}'")


def render_geo_template(
    geo_template_path: Path,
    out_geo_path: Path,
    *,
    bubble_stl_path: Path,
    Lx_m: float,
    Ly_m: float,
    Lz_m: float,
    R_m: float,
    Ntarget: int,
    C: float,
):
    txt = geo_template_path.read_text(encoding="utf-8")

    replacements = {
        "__BUBBLE_STL__": bubble_stl_path.as_posix(),
        "__Lx__": f"{Lx_m:.16g}",
        "__Ly__": f"{Ly_m:.16g}",
        "__Lz__": f"{Lz_m:.16g}",
        "__R__": f"{R_m:.16g}",
        "__Ntarget__": str(int(Ntarget)),
        "__C__": f"{C:.16g}",
    }

    for key, value in replacements.items():
        txt = txt.replace(key, value)

    out_geo_path.write_text(txt, encoding="utf-8")


def run_evolver_for_radius(
    *,
    run_evolver_py: Path,
    workdir: Path,
    R_um: int,
    throat_radius_um: int,
    delta: float,
):
    cmd = [
        "python3",
        str(run_evolver_py),
        "--rad", str(R_um / 100.0),
        "--throatradius", str(throat_radius_um),
        "--workdir", str(workdir),
        "--delta", str(delta),
    ]
    return run_checked(cmd, cwd=workdir)

def transform_evolver_stl_to_gmsh_stl(
    raw_stl_path: Path,
    out_stl_path: Path,
    *,
    scale_to_m: float = EVOLVER_UNIT_TO_M,
):
    """
    Read the STL written by Surface Evolver and convert it to:
      - meters

    Assumption:
      raw Evolver STL uses x,y in the quarter cross-section already,
      and z is centered around 0.
    """
    mesh = meshio.read(str(raw_stl_path))

    triangles = []
    for block in mesh.cells:
        if block.type == "triangle":
            triangles.append(block.data)

    if not triangles:
        raise RuntimeError(f"No triangle cells found in STL: {raw_stl_path}")

    tri = np.vstack(triangles)
    pts = np.array(mesh.points, dtype=float, copy=True)

    # Scale from Evolver units to meters
    pts *= scale_to_m

    out_mesh = meshio.Mesh(points=pts, cells=[("triangle", tri)])
    meshio.write(str(out_stl_path), out_mesh, file_format="stl")


def gmsh_all_radii_from_evolver(
    radii_um: list[int],
    mesh_quality: str,
    mesh_dir: Path,
    throat_radius_um: int,
    *,
    force: bool = False,
) -> list[Path]:
    """
    Run Evolver -> bubble.stl -> transformed STL -> Gmsh volume mesh.
    """
    MESH_PRESETS = {
        "pill2okay10": dict(Ntarget=150000, C=2.2),
        "pill2okay25": dict(Ntarget=175000, C=2.2),
        "pill2okay50": dict(Ntarget=200000, C=2.2), # giving approx 250-300k elements

        "pill3okay10": dict(Ntarget=150000, C=2.2),
        "pill3okay25": dict(Ntarget=175000, C=2.2),
        "pill3okay50": dict(Ntarget=200000, C=2.2), # giving approx 250-300k elements

        "pill4okay10": dict(Ntarget=150000, C=2.2),
        "pill4okay25": dict(Ntarget=175000, C=2.2),
        "pill4okay50": dict(Ntarget=200000, C=2.2), # giving approx 250-300k elements

        # fine meshes
        "pill0normal10": dict(Ntarget=200000, C=2.2),
        "pill0normal25": dict(Ntarget=300000, C=2.2),
        "pill0normal50": dict(Ntarget=400000, C=2.2), # giving approx 250-300k elements

        "pill2normal10": dict(Ntarget=200000, C=2.2),
        "pill2normal25": dict(Ntarget=300000, C=2.2),
        "pill2normal50": dict(Ntarget=400000, C=2.2), # giving approx 250-300k elements

        "pill3normal10": dict(Ntarget=200000, C=2.2),
        "pill3normal25": dict(Ntarget=300000, C=2.2),
        "pill3normal50": dict(Ntarget=400000, C=2.2), # giving approx 250-300k elements

        "pill4normal10": dict(Ntarget=250000, C=2.2),
        "pill4normal25": dict(Ntarget=300000, C=2.2),
        "pill4normal50": dict(Ntarget=400000, C=2.2), # giving approx 500-570k elements
    }

    if mesh_quality not in MESH_PRESETS:
        raise ValueError(
            f"Unknown mesh_quality '{mesh_quality}'. "
            f"Options: {list(MESH_PRESETS)}"
        )

    gmsh = shutil.which("gmsh")
    if not gmsh:
        raise RuntimeError("gmsh not found on PATH.")

    script_dir = Path(__file__).resolve().parent

    run_evolver_py = (script_dir / "run_evolver.py").resolve()
    if not run_evolver_py.exists():
        raise FileNotFoundError(f"run_evolver.py not found at: {run_evolver_py}")

    geo_template = (script_dir / "channel_bubble_from_stl.geo").resolve()
    if not geo_template.exists():
        raise FileNotFoundError(f"Gmsh .geo template not found: {geo_template}")

    mesh_dir.mkdir(parents=True, exist_ok=True)
    workdir = (mesh_dir / "_work").resolve()
    workdir.mkdir(parents=True, exist_ok=True)

    preset = MESH_PRESETS[mesh_quality]
    Ntarget = preset["Ntarget"]
    C = preset["C"]

    if "pill0" in mesh_quality:
        delta = 0.0
    elif "pill1" in mesh_quality:
        delta = 0.1
    elif "pill2" in mesh_quality:
        delta = 0.01
    elif "pill3" in mesh_quality:
        delta = 0.001 
    elif "pill4" in mesh_quality:
        delta = 0.0001

    Lx_m = throat_radius_um * 1e-6
    Ly_m = throat_radius_um * 1e-6
    Lz_m = LZ_UM * 1e-6

    out_paths: list[Path] = []
    summary_rows: list[dict] = []

    raw_bubble_stl = workdir / "bubble.stl"
    bubble_off = workdir / "bubble.off"

    for R_um in radii_um:
        msh_name = f"channel_r{R_um}_{mesh_quality}.msh"
        msh_path = (mesh_dir / msh_name).resolve()

        raw_copy_path = (mesh_dir / f"bubble_r{R_um}_{mesh_quality}_raw.stl").resolve()
        gmsh_stl_path = (mesh_dir / f"bubble_r{R_um}_{mesh_quality}.stl").resolve()
        tmp_geo_path = (mesh_dir / f"_bubble_r{R_um}_{mesh_quality}.geo").resolve()

        if msh_path.exists() and not force:
            print(f"[mesh] exists, skip: {msh_path.name}")
            out_paths.append(msh_path)
            continue

        if force:
            for p in (msh_path, raw_copy_path, gmsh_stl_path, tmp_geo_path):
                p.unlink(missing_ok=True)

        print(f"\n==== {msh_name} (R={R_um} µm) ====")
        t00 = time.time()

        # ----------------------------------------------------
        # 1) Generate STL with Surface Evolver
        # ----------------------------------------------------
        print("[Evolver] generating bubble.stl ...")
        t0 = time.time()
        res_e = run_evolver_for_radius(
            run_evolver_py=run_evolver_py,
            workdir=workdir,
            R_um=R_um,
            throat_radius_um=throat_radius_um,
            delta=delta,
        )
        print(f"    evolver done in {fmt_s(time.time() - t0)}")

        if not raw_bubble_stl.exists() or raw_bubble_stl.stat().st_size == 0:
            raise RuntimeError(f"Evolver did not produce {raw_bubble_stl}")

        shutil.copy2(raw_bubble_stl, raw_copy_path)
        print(f"    raw STL copied to: {raw_copy_path.name}")

        # show a few lines from evolver output
        for line in res_e.stdout.splitlines()[-10:]:
            if line.strip().startswith("iter") or "Wrote:" in line:
                print("   ", line)

        # ----------------------------------------------------
        # 2) Convert STL from Evolver units to meters and move
        #    it to the box center in z
        # ----------------------------------------------------
        print("[STL] transforming to Gmsh coordinates ...")
        t0 = time.time()
        transform_evolver_stl_to_gmsh_stl(
            raw_copy_path,
            gmsh_stl_path,
            scale_to_m=EVOLVER_UNIT_TO_M,
        )
        print(f"    transformed STL written: {gmsh_stl_path.name}")
        print(f"    transform done in {fmt_s(time.time() - t0)}")

        b = stl_bounds(gmsh_stl_path)
        print(
            "    transformed STL bounds [m]: "
            f"x=[{b[0]:.6e}, {b[1]:.6e}], "
            f"y=[{b[2]:.6e}, {b[3]:.6e}], "
            f"z=[{b[4]:.6e}, {b[5]:.6e}]"
        )

        print("[STL] estimating curvature radius ...")
        t0 = time.time()
        maxK, meanK, maxKappa = mean_curvature_off(bubble_off)

        maxK_um = maxK/100
        meanK_um = meanK/100
        maxKappa_um = maxKappa/100

        print("\n===== Curvature stats =====")
        print(f"Maximum curvature: {maxK:.4f} 1/µm")
        print(f"Mean curvature: {meanK:.4f} 1/µm")
        print(f"Max kappa: {maxKappa:.4f} 1/µm\n")

        if (throat_radius_um-1) >= R_um:
            curvature_radius_um = R_um
            print(f"Spherical bubble, curvature radius {curvature_radius_um} µm.")
        else:
            curvature_radius_um = 1/(meanK_um)
            print(f"Curvature radius in corner from max mean curvature: {1/(2*maxK_um):.6f} µm.")
            print(f"Curvature radius in corner from mean mean curvature: {1/(2*meanK_um):.6f} µm.")
            print(f"Curvature radius in corner from max kappa: {1/(maxKappa_um):.6f} µm.\n")

        # ----------------------------------------------------
        # 3) Write temporary .geo with substituted STL path
        # ----------------------------------------------------
        render_geo_template(
            geo_template,
            tmp_geo_path,
            bubble_stl_path=gmsh_stl_path,
            Lx_m=Lx_m,
            Ly_m=Ly_m,
            Lz_m=Lz_m,
            R_m=R_um * 1e-6,
            Ntarget=Ntarget,
            C=C,
        )

        # ----------------------------------------------------
        # 4) Run Gmsh
        # ----------------------------------------------------
        cmd = [
            gmsh,
            "-3",
            str(tmp_geo_path),
            "-format", "msh2",
            "-o", str(msh_path),
        ]

        print("[Gmsh] running:", " ".join(cmd))
        t0 = time.time()
        res = subprocess.run(cmd, cwd=str(mesh_dir), capture_output=True, text=True)

        if res.returncode != 0:
            raise RuntimeError(
                f"Gmsh failed for R={R_um} µm ({mesh_quality})\n"
                f"CMD: {' '.join(cmd)}\n"
                f"STDOUT:\n{res.stdout}\n"
                f"STDERR:\n{res.stderr}"
            )

        print(f"    gmsh done in {fmt_s(time.time() - t0)}")

        # Gmsh sanity check
        print("[Gmsh] checking mesh ...")
        chk = subprocess.run(
            [gmsh, str(msh_path), "-check"],
            cwd=str(mesh_dir),
            capture_output=True,
            text=True,
        )

        print(chk.stdout)
        print(chk.stderr)

        if chk.returncode != 0:
            raise RuntimeError(
                f"Gmsh check failed for {msh_path.name}\n"
                f"STDOUT:\n{chk.stdout}\n"
                f"STDERR:\n{chk.stderr}"
            )

        # ----------------------------------------------------
        # 5) Diagnostics
        # ----------------------------------------------------
        out_paths.append(msh_path)

        z_mid = 0.0
        wetting_area_zmid = analyze_xy_plane_at_z(msh_path, z_mid)
        print(f"    wetting area at z_mid={z_mid:.6e}: {wetting_area_zmid:.6e} m^2")

        n_tetra = count_tetrahedra_msh2(msh_path)
        bubble_length_um = stl_z_length_um(gmsh_stl_path)

        print(f"    bubble length from transformed STL: {bubble_length_um:.3f} µm")
        print(f"    tetrahedra: {n_tetra}")
        print(f"[Done] {msh_name} completed in {fmt_s(time.time() - t00)}")

        summary_rows.append({
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "mesh_name": msh_path.name,
            "stl_name": gmsh_stl_path.name,
            "Rt_um": throat_radius_um,
            "R_um": R_um,
            "bubble_length_um": bubble_length_um,
            "mean_curvature_um": meanK_um,
            "max_curvature_um": maxK_um,
            "curvature_radius_um": curvature_radius_um,
            "wetting_area_zmid": wetting_area_zmid,
            "n_tetra": n_tetra,
        })

    summary_path = write_mesh_summary(mesh_quality, mesh_dir, summary_rows)

    print(f"\n[mesh] done. Generated/verified {len(out_paths)} meshes for {mesh_quality}.")
    print(f"[mesh] summary written to: {summary_path}")

    return out_paths


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    mesh_quality = "pill0normal50"

    if ("10" in mesh_quality):
        throat_radius_um = 10
        RADII = [25, 23, 21, 20, 19, 18, 17, 16, 14, 13, 12, 11, 10, 9, 8, 6, 4]
    elif ("25" in mesh_quality):
        throat_radius_um = 25
        RADII = [40, 38, 37, 34, 32, 30, 28, 26, 25, 24, 23, 20, 17, 15, 13, 10, 8, 6]
    elif ("50" in mesh_quality):  
        throat_radius_um = 50
        RADII = [70, 67, 65, 63, 61, 59, 57, 55, 53, 51, 50, 49, 48, 45, 42, 38, 33, 27, 20, 15, 10] 
    else:  
        raise ValueError(f"Invalid throat_radius_um '{throat_radius_um}'.")

    SCRIPT_DIR = Path(__file__).resolve().parent
    MESH_DIR = (SCRIPT_DIR.parent / "mesh" / mesh_quality).resolve()

    gmsh_all_radii_from_evolver(
        RADII,
        mesh_quality,
        MESH_DIR,
        throat_radius_um,
        force=True,
    )
