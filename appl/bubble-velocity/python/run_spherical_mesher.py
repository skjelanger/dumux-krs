#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Generate Gmsh channel meshes containing spherical bubbles.

The script builds a configured bubble-radius series, records tetrahedron and
cross-sectional geometry statistics, and writes a mesh-summary CSV. It is a
simple spherical counterpart to the pill-bubble mesh-generation workflows.
"""

import subprocess
from pathlib import Path
import numpy as np
import datetime
import csv
import meshio
import pyvista as pv

def analyze_xy_plane_at_zmid(msh_path: Path):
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

    xmin, xmax, ymin, ymax, zmin, zmax = grid.bounds
    z_mid = 0.5 * (zmin + zmax)

    slc = grid.slice(normal=(0, 0, 1), origin=(0, 0, z_mid)).triangulate()
    wetting_area = float(slc.area)

    return wetting_area, z_mid

def count_tetrahedra_msh2(mesh_path: Path) -> int | None:
    """
    Count tetrahedra in a Gmsh .msh v2 file.
    Gmsh element type 4 = 4-node tetrahedron
    Gmsh element type 11 = 10-node tetrahedron
    """
    try:
        with mesh_path.open("r", encoding="utf-8", errors="ignore") as f:
            in_elements = False
            n_tetra = 0

            for line in f:
                s = line.strip()

                if s == "$Elements":
                    in_elements = True
                    # next line is number of elements
                    next(f, None)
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


def write_mesh_summary(mesh_quality: str, mesh_dir: Path, summary_rows: list[dict]) -> Path:
    summary_path = (mesh_dir / f"mesh_summary_{mesh_quality}.csv").resolve()

    fieldnames = [
        "timestamp",
        "mesh_name",
        "Rt_um",
        "R_um",
        "bubble_length_um",
        "wetting_area_z0",
        "n_tetra",
    ]

    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    return summary_path

def gmsh_all_radii(
    radii_um: list[int],
    mesh_quality: str,
    mesh_dir: Path,
    THROAT_RADII_UM: int, 
    force: bool = False,
) -> list[Path]:
    """
    Generate meshes for all radii for the given mesh_quality.
    Returns list of .msh Paths.
    """
    MESH_PRESETS = {
        # quarterized mesh
        "coarse10_quart": dict(kind="quart", Ntarget=40000,  C=2.2),
        "coarse25_quart": dict(kind="quart", Ntarget=50000,  C=2.2),
        "coarse50_quart": dict(kind="quart", Ntarget=60000,  C=2.2),
        "normal10_quart": dict(kind="quart", Ntarget=130000, C=2.2), # actual target ~150.000
        "normal25_quart": dict(kind="quart", Ntarget=130000, C=2.2), # actual target ~150.000
        "normal50_quart": dict(kind="quart", Ntarget=130000, C=2.2), # actual target ~150.000

        # full domain mesh
        "coarse": dict(kind="full", Ntarget=100000, C=3.75),
        "normal": dict(kind="full", Ntarget=300000, C=3.75),
    }

    if mesh_quality not in MESH_PRESETS:
        raise ValueError(f"Unknown mesh_quality '{mesh_quality}'. Options: {list(MESH_PRESETS)}")

    gmsh_exe = "gmsh"
    workdir = str(mesh_dir)

    preset = MESH_PRESETS[mesh_quality]
    kind = preset["kind"]
    Ntarget = preset["Ntarget"]
    C = preset["C"]

    app_dir = Path(__file__).resolve().parent.parent
    GEO_QUART = app_dir / "channel_smart_q.geo"
    GEO_FULL = app_dir / "channel_smart.geo"

    geo = GEO_QUART if kind == "quart" else GEO_FULL
    if not geo.exists():
        raise FileNotFoundError(f"Geo template not found: {geo}")

    mesh_dir.mkdir(parents=True, exist_ok=True)

    out_paths: list[Path] = []
    summary_rows: list[dict] = []
    quarterized = mesh_quality.endswith("_quart")

    for R_um in radii_um:
        msh_name = f"channel_r{R_um}_{mesh_quality}.msh"
        msh_path = (mesh_dir / msh_name).resolve()

        if msh_path.exists() and not force:
            print(f"[mesh] exists, skip: {msh_path.name}")
            out_paths.append(msh_path)
            continue

        if msh_path.exists() and force:
            msh_path.unlink()

        R_m = R_um * 1e-6
        R_str = str(R_um * 1e-6)

        cmd = [
            "gmsh",
            "-3",
            str(geo),
            "-format", "msh2",
            "-o", str(msh_path),
            "-setnumber", "R", R_str,
            "-setnumber", "Ntarget", str(Ntarget),
            "-setnumber", "C", str(C),
            "-setnumber", "Lx", str((THROAT_RADII_UM)*1e-6),
            "-setnumber", "Ly", str((THROAT_RADII_UM)*1e-6),    
        ]

        print("[mesh] running:", " ".join(cmd), "\n")
        res = subprocess.run(cmd, cwd=str(mesh_dir), capture_output=True, text=True)

        if res.returncode != 0:
            raise RuntimeError(
                f"gmsh failed for R={R_str} um ({mesh_quality})\n"
                f"CMD: {' '.join(cmd)}\n"
                f"STDOUT:\n{res.stdout}\n"
                f"STDERR:\n{res.stderr}"
            )

        # Gmsh sanity check
        print("[GMSH] checking mesh ...")
        subprocess.run(["gmsh", str(msh_path), "-check"], cwd=workdir)
                
        out_paths.append(msh_path)

        wetting_area_m2, z_mid = analyze_xy_plane_at_zmid(msh_path)
        print(f"    wetting area at z_mid={z_mid:.6e}: {wetting_area_m2:.6e} m^2")

        n_tetra = count_tetrahedra_msh2(msh_path)

        summary_rows.append({
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "mesh_name": msh_path.name,
            "Rt_um": THROAT_RADII_UM,
            "R_um": R_um,
            "bubble_length_um": 2*R_um,
            "wetting_area_z0": wetting_area_m2,
            "n_tetra": n_tetra,
        })

    summary_path = write_mesh_summary(mesh_quality, mesh_dir, summary_rows)

    print(f"[mesh] done. Generated/verified {len(out_paths)} meshes for {mesh_quality}.")
    print(f"[mesh] summary written to: {summary_path}")

    return out_paths


if __name__ == "__main__":
    mesh_quality = "coarse10_quart"

    if "10" in mesh_quality:
        THROAT_RADII_UM = 10
        RADII = [10, 9, 8, 7, 6, 5, 4, 3, 2]
    elif "25" in mesh_quality:
        THROAT_RADII_UM = 25
        RADII = [25, 24, 23, 22, 20, 19, 17, 14, 12, 10, 6, 4]
    elif "50" in mesh_quality:
        THROAT_RADII_UM = 50
        RADII = [50, 49, 47, 45, 42, 40, 37, 35, 30, 25, 20, 15, 10, 5, 3]


    SCRIPT_DIR = Path(__file__).resolve().parent
    MESH_DIR = (SCRIPT_DIR.parent / "mesh" / mesh_quality).resolve()

    # mesh
    gmsh_all_radii(RADII, mesh_quality, MESH_DIR, THROAT_RADII_UM, force=True)
