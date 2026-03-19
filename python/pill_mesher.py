#!/usr/bin/env python3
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
from datetime import datetime

def append_summary_csv(csv_path: Path, row: dict):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()

    with csv_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)

def z_length_off(off_path: str):
    mesh = pv.read(str(off_path))
    surf = mesh.extract_surface().triangulate().clean()
    xmin, xmax, ymin, ymax, zmin, zmax = surf.bounds
    return abs(zmax-zmin)

def mean_curvature_off_area_weighted(off_path: str):
    mesh = pv.read(str(off_path))

    # Make sure we have PolyData
    surf = mesh.extract_surface().triangulate().clean()

    k1 = surf.curvature(curv_type="maximum")
    k2 = surf.curvature(curv_type="minimum")
    H = 0.5*(k1 + k2)   # if convention is (k1+k2)/2

    maxK = float(np.max(np.abs(H))) * 1e4
    radK = 1/(maxK)

    return maxK, radK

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
    total_area = float(slc.area)
    xmin, xmax, ymin, ymax, _, _ = slc.bounds

    # calculate the bubble area
    bubble_area = (xmax-xmin) * (ymax-ymin) - total_area
    return total_area, bubble_area

def fmt_s(seconds: float) -> str:
    return f"{seconds:.2f}s"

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
        point_data=mesh.point_data if mesh.point_data else None,
        field_data=mesh.field_data if mesh.field_data else None,
    )
    meshio.write(str(out_msh), out, file_format="gmsh22", binary=False)


def cgal_bubble_all_radii(radii: list[int], mesh_quality: str, mesh_dir: Path, width_scale: float, *, force: bool = False):
    MESH_PRESETS = {
        "pillcoarse": dict(Ntarget=40000),
        "pillnormal": dict(Ntarget=200000),
        "pillfine":   dict(Ntarget=400000),
        "pillcoarse_quart": dict(Ntarget=80000),
        "pillcoarse25_quart": dict(Ntarget=40000),
        "pillcoarse50_quart": dict(Ntarget=80000),
        "pillnormal25_quart": dict(Ntarget=320000),
        "pillnormal50_quart": dict(Ntarget=320000),
        "pillfine25_quart": dict(Ntarget=700000),
        "pillfine50_quart": dict(Ntarget=700000),
        }

    if mesh_quality not in MESH_PRESETS:
        raise ValueError(f"Unknown mesh_quality '{mesh_quality}'. Options: {list(MESH_PRESETS)}")
    Ntarget = MESH_PRESETS[mesh_quality]["Ntarget"]

    print(f"Width scale set to {width_scale}, corresponding to {50*width_scale}µm.")

    script_dir = Path(__file__).resolve().parent
    workdir = (script_dir).resolve()

    # Always locate run_evolver.py relative to THIS script
    run_evolver_py = (script_dir / "run_evolver.py").resolve()
    if not run_evolver_py.exists():
        raise FileNotFoundError(f"run_evolver.py not found at: {run_evolver_py}")

    cgal_exe = (script_dir / "../build-cmake/appl/cgal-mesher/cgal_pill_mesher").resolve()
    if not cgal_exe.exists():
        raise FileNotFoundError(f"CGAL mesher executable not found: {cgal_exe}")

    gmsh = shutil.which("gmsh")
    if not gmsh:
        raise RuntimeError("gmsh not found on PATH (needed to convert .mesh -> .msh).")

    mesh_dir.mkdir(parents=True, exist_ok=True)

    bubble_off = workdir / "bubble.off"
    bubble_mesh = workdir / "bubble.mesh"
    summary_csv = mesh_dir / f"mesh_summary_{mesh_quality}.csv"

    if force:
        summary_csv.unlink(missing_ok=True)

    out_paths: list[Path] = []

    for R_um in radii:
        R_scaled = R_um * width_scale *1e-6  # convention (75 -> 75e-6)
        R_scaled_um = int(R_um * width_scale)
        msh_name = f"channel_r{R_scaled_um}_{mesh_quality}.msh"
        msh_path = (mesh_dir / msh_name).resolve()

        if msh_path.exists() and not force:
            print(f"[skip] exists: {msh_path.name}")
            out_paths.append(msh_path)
            continue
        if msh_path.exists() and force:
            msh_path.unlink()

        print(f"\n==== {msh_name} (R={R_scaled}) ====")
        t00 = time.time()

        if force:
            bubble_off.unlink(missing_ok=True)
            bubble_mesh.unlink(missing_ok=True)

        # 1) run evolver (converge + export OFF)
        print("[Evolver] generating bubble.off ...")
        t0 = time.time()
        resE = run_checked(
            [
                "python3",
                str(run_evolver_py),
                "--rad",
                str(R_um/100),
                "--workdir",
                str(workdir),
            ],
            cwd=workdir
        )
        print(f"    evolver done in {fmt_s(time.time() - t0)}")

        if not bubble_off.exists() or bubble_off.stat().st_size == 0:
            raise RuntimeError(f"Evolver did not produce {bubble_off}")

        # show last few iter lines from evolver
        for line in resE.stdout.splitlines()[-8:]:
            if line.strip().startswith("iter") or "Converged" in line:
                print("   ", line)

        # find curvature from .off
        maxK, radK = mean_curvature_off_area_weighted(bubble_off)
        print("Maximum curvature: ", maxK)
        print("Curvature radius: ", radK)

        bubble_length = z_length_off(bubble_off)
        print("bubble length", bubble_length)

        # 2) CGAL mesher
        print("[CGAL] meshing ...")
        t0 = time.time()
        res = run_checked(
            [str(cgal_exe), str(Ntarget), str(R_um/100), str(bubble_off), str(width_scale)],
            cwd=workdir
        )        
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
        total_area, bubble_area = analyze_xy_plane_at_z0(msh_path, z0=0.0)
        print(f"    cross-section area (Z=0): {total_area:.6e}")
        print(f"    bubble area (Z=0): {bubble_area:.6e}")

        print(f"[Done] {msh_name} completed in {fmt_s(time.time() - t00)}")

        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "mesh_name": msh_name,
            "R_um": R_scaled_um,
            "throat_xy_um": 50*width_scale,
            "max_curvature_scaled": maxK,
            "curvature_radius_scaled": radK,
            "bubble_area_z0": bubble_area,
            "bubble_length": bubble_length,
            "bubble_length_um": int(bubble_length * 100 * width_scale),
            "cross_section_area_z0": total_area,
            "n_tetra": int(0 if tets is None else len(tets)),
        }
        append_summary_csv(summary_csv, row)
        print(f"[CSV] appended: {summary_csv}")

    print(f"\nGenerated/verified {len(out_paths)} meshes for {mesh_quality}.")
    return out_paths


if __name__ == "__main__":
    RADII = [65, 63, 59, 57, 55, 53, 51, 49, 47, 45]
    #RADII = [66, 60, 54, 52, 50, 48, 46]
    mesh_quality = "pillfine50_quart"

    # scaling of throat radius relative to 50µm. Length is automaticall scaled inversely, so that it is always 200µm.
    width_scale = 1.0 
    if ("25" in mesh_quality):
        width_scale = 0.5
    elif ("50" not in mesh_quality):    
        raise ValueError(f"Invalid width_scale '{width_scale}'.")

    SCRIPT_DIR = Path(__file__).resolve().parent
    MESH_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh" / mesh_quality).resolve()

    cgal_bubble_all_radii(RADII, mesh_quality, MESH_DIR, width_scale, force=True)
