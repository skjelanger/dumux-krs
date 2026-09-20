# CGAL pill mesher

`cgal_pill_mesher` creates a tetrahedral fluid-domain mesh for a bubble in a
quarter of a square pore throat. It subtracts a closed bubble surface from the
throat box, checks the resulting surface, tetrahedralizes it with CGAL, and
writes a Medit mesh.

## Requirements

This application is optional; neither CGAL nor Eigen3 is needed for the main
PNM application or for running the bundled bubble-velocity meshes. Follow the
repository-level [installation instructions](../../README.md), then install
CGAL and Eigen3 before configuring this target. On Ubuntu:

```bash
sudo apt install libcgal-dev libeigen3-dev gmsh
source python/.venv/bin/activate
python3 -m pip install meshio pyvista vtk
```

The automated pipeline expects `gmsh` on `PATH`. Surface Evolver is needed
only when no suitable cached OFF surface is available or when
`--force-evolver` is requested.

## Build

Configure the module from the directory containing the DUNE modules after
installing CGAL and Eigen3:

```bash
./dune-common/bin/dunecontrol --only=dumux-krs all
```

Afterwards, rebuild only this executable from the `dumux-krs` directory with:

```bash
cmake --build build-cmake --target cgal_pill_mesher -j
```

If either dependency is unavailable, the module still configures but reports
that the optional target was skipped. Install the missing dependency and
rerun `dunecontrol` to create it. The target can be disabled explicitly with
the CMake option `DUMUX_KRS_ENABLE_CGAL_MESHER=OFF`.

## Recommended workflow

The mesher is normally called by
`../bubble-velocity/python/run_cgal_mesher.py`.
That script reuses a cached `bubble.off` or generates one with Surface
Evolver, invokes this
executable, converts the resulting `bubble.mesh` to Gmsh format with `meshio`,
and records mesh and geometry diagnostics.

The version-controlled Surface Evolver input definitions are located in
`../bubble-velocity/python/evolver_files/`. Generated Evolver states and
surfaces are kept with the meshes, not with simulation data: the CGAL workflow
uses `../bubble-velocity/mesh/_work_throat<radius>/r<bubble-radius>/` as a
geometry cache. The cache contains files such as `_state.fe`, `bubble.off`,
`bubble.stl`, and diagnostic VTK output. The
`_work_throat25/r*/bubble.off` surfaces are published with the repository so
that 25 micrometre-throat meshes can be generated without rerunning Surface
Evolver; the other cache contents remain ignored by Git.

The published 25 µm-throat cache contains valid surfaces for bubble radii

```text
4, 5, 8, 10–13, 15–18, 20–21, 23–30, 32–40, and 45 µm.
```

For those radii, the automated pipeline reuses `bubble.off` without requiring
Surface Evolver. Other radii must first be evolved.

Select `mesh_quality` and its radius list near the bottom of
`run_cgal_mesher.py`, then run from the `dumux-krs` directory:

```bash
python3 appl/bubble-velocity/python/run_cgal_mesher.py
```

Use `--force` to rebuild all selected meshes or `--force-evolver` to recreate
the bubble surfaces. `--force` preserves and reuses an existing valid OFF
surface; `--force-evolver` replaces it. Final Gmsh-format files are written
under `appl/bubble-velocity/mesh/<mesh-family>/`, and intermediate files stay
in the corresponding `_work_throat<radius>/r<bubble-radius>/` cache.

## Direct use

The executable can also be called directly:

```text
cgal_pill_mesher TARGET_TETS BUBBLE_RADIUS BUBBLE_OFF THROAT_RADIUS_UM THROAT_LENGTH_UM [--h MESH_SIZE]
```

For example, from a working directory containing `bubble.off`:

```bash
/path/to/cgal_pill_mesher 500000 0.25 bubble.off 25 200 --h 0.02
```

`BUBBLE_RADIUS` and `MESH_SIZE` use the mesher's internal coordinate scale,
where one unit corresponds to 100 micrometres. The throat radius and length
arguments are given in micrometres. `bubble.off` must be a closed,
non-self-intersecting surface in the internal coordinate system.

Without `--h`, a mesh size is estimated from `TARGET_TETS`. With `--h`, the
explicit mesh size is used, but the target-tetrahedra argument is still
required by the current command-line interface.

The program writes `bubble.mesh` in the current directory. Coordinates are
scaled to metres before export. Direct use stops at the Medit file; the
recommended Python workflow performs the additional conversion to the `.msh`
format consumed by `bubble_velocity_stokes`.

## What is included

- the `cgal_pill_mesher.cc` source and CMake target;
- Surface Evolver input definitions under
  `../bubble-velocity/python/evolver_files/`;
- 31 reusable 25 µm-throat OFF surfaces under
  `../bubble-velocity/mesh/_work_throat25/`; and
- three finished example `.msh` files under
  `../bubble-velocity/mesh/pill2normalnormal25_quart/`, plus the coarsest
  r=30 µm mesh used by CTest under
  `../bubble-velocity/mesh/pill2normalcoarsest25_quart/`.

When CGAL and Eigen3 are available, CMake registers
`cgal_pill_mesher_r30_coarsest`. It regenerates the r=30 µm, 25 µm-throat,
200 µm-long geometry at the `coarsest` resolution in an isolated build
directory:

```bash
ctest --test-dir build-cmake -R cgal_pill_mesher_r30_coarsest --output-on-failure
```

Surface Evolver itself and generated `_state.fe`, STL, VTK, Medit, and
non-published mesh files are not distributed.

## License

This application is licensed under `GPL-3.0-or-later`. It uses CGAL packages
provided under CGAL's GPL/LGPL open-source licensing scheme. See the
repository-level `LICENSE.md`, `NOTICE.md`, and `REUSE.toml` for details.
