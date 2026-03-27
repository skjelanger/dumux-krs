import subprocess
from pathlib import Path
import numpy as np
import datetime
import csv

PI = 3.14159265358979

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
        "bubble_volume_m3",
        "bubble_cross_section_area_m2",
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
        # quarterized gmsh
        "coarse_quart": dict(kind="quart", Ntarget=50000,  C=2.2),
        "coarse25_quart": dict(kind="quart", Ntarget=40000,  C=2.2),
        "coarse50_quart": dict(kind="quart", Ntarget=50000,  C=2.2),
        "normal25_quart": dict(kind="quart", Ntarget=130000, C=2.2), # actual target ~150.000
        "normal50_quart": dict(kind="quart", Ntarget=130000, C=2.2), # actual target ~150.000
        "fine_quart":   dict(kind="quart", Ntarget=400000, C=0.8),

        # full domain gmsh
        "coarse": dict(kind="full", Ntarget=100000, C=3.75),
        "normal": dict(kind="full", Ntarget=300000, C=3.75),
        "fine":   dict(kind="full", Ntarget=400000, C=3.75),
    }

    if mesh_quality not in MESH_PRESETS:
        raise ValueError(f"Unknown mesh_quality '{mesh_quality}'. Options: {list(MESH_PRESETS)}")

    gmsh_exe = "gmsh"
    workdir = str(mesh_dir)

    preset = MESH_PRESETS[mesh_quality]
    kind = preset["kind"]
    Ntarget = preset["Ntarget"]
    C = preset["C"]

    GEO_QUART = (mesh_dir / "../../channel_smart_q.geo").resolve()
    GEO_FULL  = (mesh_dir / "../../channel_smart.geo").resolve()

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
            "-setnumber", "Lx", str((THROAT_RADII_UM+1)*1e-6),
            "-setnumber", "Ly", str((THROAT_RADII_UM+1)*1e-6),    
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

        # ----------------------------
        # Analytical geometry summary for spherical bubble
        # ----------------------------
        R_m = R_um * 1e-6
        bubble_length_um = 2.0 * R_um
        bubble_volume_m3 = (4.0 / 3.0) * PI * R_m**3

        # Midplane bubble cross-sectional area
        # For quarter meshes: store the simulated-domain area only
        full_cross_section_area_m2 = PI * R_m**2
        bubble_cross_section_area_m2 = (
            full_cross_section_area_m2 / 4.0 if quarterized else full_cross_section_area_m2
        ) # TODO: REPLACE WITH ACTUAL MESHED AREA!

        n_tetra = count_tetrahedra_msh2(msh_path)

        summary_rows.append({
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "mesh_name": msh_path.name,
            "Rt_um": THROAT_RADII_UM,
            "R_um": R_um,
            "bubble_length_um": bubble_length_um,
            "bubble_volume_m3": bubble_volume_m3,
            "bubble_cross_section_area_m2": bubble_cross_section_area_m2,
            "n_tetra": n_tetra,
        })

    summary_path = write_mesh_summary(mesh_quality, mesh_dir, summary_rows)

    print(f"[mesh] done. Generated/verified {len(out_paths)} meshes for {mesh_quality}.")
    print(f"[mesh] summary written to: {summary_path}")

    return out_paths


if __name__ == "__main__":
    #RADII = [24, 22, 20, 18, 16, 14, 12, 10, 6, 4]
    RADII = [49, 47, 45, 42, 40, 37, 35, 30, 25, 20, 15, 10, 5, 3]
    mesh_quality = "normal50_quart"

    if "25" in mesh_quality:
        THROAT_RADII_UM = 25
    elif "50" in mesh_quality:
        THROAT_RADII_UM = 50

    SCRIPT_DIR = Path(__file__).resolve().parent
    MESH_DIR = (SCRIPT_DIR / "../appl/bubble-velocity/mesh"/mesh_quality).resolve()   

    # mesh
    gmsh_all_radii(RADII, mesh_quality, MESH_DIR, THROAT_RADII_UM, force=True)

