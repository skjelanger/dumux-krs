# dumux-krs

`dumux-krs` is a DuMux module for studying confined gas-bubble motion at two
scales: resolved Stokes simulations of individual bubbles and pore-network
simulations of populations of discrete bubbles.

The intended workflow is:

```text
Surface Evolver -> CGAL/Gmsh mesh -> resolved bubble-velocity simulations
                                              |
                                              v
                                   fitted closure relations
                                              |
                                              v
                                  pore-network bubble model
```

## Repository components

| Component | Purpose | Documentation |
|---|---|---|
| `appl/cgal-mesher` | Generates a tetrahedral fluid-domain mesh around a bubble in a quarter of a square throat. | [CGAL mesher README](appl/cgal-mesher/README.md) |
| `appl/bubble-velocity` | Solves stationary creeping flow around one bubble and fits velocity, pressure, and conductance closures. | [Bubble-velocity README](appl/bubble-velocity/README.md) |
| `appl/pnm-bubbles` | Couples a DuMux two-phase pore-network model to discrete bubble tracking. | [PNM-bubbles README](appl/pnm-bubbles/README.md) |

The CGAL mesher supports the bubble-velocity workflow but is not needed to run
the bundled example meshes. The fitted bubble-velocity closures are used by
the pore-network application.

## Requirements

### Building and running the simulations

- A C++ compiler and CMake 3.16 or newer.
- DuMux and its DUNE dependencies. This repository is currently developed
  with DuMux `3.11-dev` and DUNE `2.10`.
- `dune-foamgrid`, which is used by the pore-network application.

Follow the DuMux installation instructions first and place `dumux-krs` beside
the other DUNE modules, for example:

```text
<dune-module-root>/
├── dune-common/
├── dune-geometry/
├── dune-grid/
├── dune-istl/
├── dune-localfunctions/
├── dune-foamgrid/
├── dumux/
└── dumux-krs/
```

CGAL and Eigen3 are required by the current module configuration because the
CGAL mesher subdirectory is configured as part of the complete module build.
Surface Evolver and Gmsh are only needed when generating new meshes.

### Python analysis and mesh workflows

The scripts require Python 3.10 or newer. A suitable local environment can be
created from the `dumux-krs` directory with:

```bash
python3 -m venv python/.venv
source python/.venv/bin/activate
python3 -m pip install numpy scipy pandas matplotlib pillow meshio pyvista vtk
```

Only a subset is needed by any one script. Mesh generation additionally uses:

- Gmsh, available as `gmsh` on `PATH`;
- Surface Evolver 2.70; and
- CGAL and Eigen3 for the CGAL mesher.

The 37 Surface Evolver `.fe` input definitions are included under
`appl/bubble-velocity/python/evolver_files`. The Evolver program itself is not
included. The current wrapper looks for it at
`~/opt/evolver-2.70/src/evolver`; change `evolver` near the top of
`appl/bubble-velocity/python/run_evolver.py` if it is installed elsewhere.

Surface Evolver's generated `_state.fe`, `.off`, `.stl`, and diagnostic VTK
files are mesh-building intermediates, not result data. They are therefore
kept under `appl/bubble-velocity/mesh/`, either in a mesh family's `_work/`
directory or in a shared `_work_throat<radius>/` cache used by the CGAL
workflow. Working files are ignored by Git, except for 31 valid surfaces in
the published `_work_throat25/r*/bubble.off` cache. Those cached surfaces allow users to
generate new 25 micrometre-throat meshes with CGAL without installing or
rerunning Surface Evolver. The three finished `.msh` meshes included with the
repository also allow the default resolved-flow example to run without
rerunning Surface Evolver or Gmsh.

## Configure and build

From the directory containing the DUNE modules:

```bash
./dune-common/bin/dunecontrol --only=dumux-krs all
```

This configures the module under `dumux-krs/build-cmake` and builds its
targets. Individual targets can subsequently be rebuilt from `dumux-krs`:

```bash
cmake --build build-cmake --target bubble_velocity_stokes -j
cmake --build build-cmake --target pnm_bubbles -j
cmake --build build-cmake --target cgal_pill_mesher -j
```

## Quick start

Run the resolved bubble-velocity example using the bundled 30 micrometre
bubble mesh:

```bash
cd build-cmake/appl/bubble-velocity
./bubble_velocity_stokes params.input
```

Run the standard pore-network showcase:

```bash
cd build-cmake/appl/pnm-bubbles
./pnm_bubbles showcase.input
```

The application READMEs describe parameters, outputs, validation cases,
campaign runners, mesh generation, and plotting scripts in more detail.

## Included meshes and data

| Location | Contents |
|---|---|
| [`appl/bubble-velocity/mesh`](appl/bubble-velocity/mesh) | Three ready-to-run quarter-domain meshes containing bubbles with equivalent radii of 20, 30, and 40 micrometres, plus cached OFF bubble surfaces for the 25 micrometre throat. |
| [`appl/bubble-velocity/data`](appl/bubble-velocity/data/README.txt) | Resolved pressure-, gravity-, and combined-forcing campaigns, individual logs, fitted pressure corrections, and convergence summaries. |
| [`appl/pnm-bubbles/data`](appl/pnm-bubbles/data/README.md) | Pore-network campaign inputs, metadata, logs, time series, summary tables, and derived plots. |

The PNM campaign data excludes the large per-timestep `.vtp` snapshots and
crash core dumps. Consequently, included `.pvd` collection files document the
original output sequence but cannot load omitted snapshots. New runs write
complete visualization output locally.

Example analysis commands, run from the repository root with the Python
environment activated, include:

```bash
python3 appl/bubble-velocity/python/plot_fit_double.py
python3 appl/bubble-velocity/python/plot_convergence_coupling.py
python3 appl/pnm-bubbles/python/plot_steady_runs_byG.py
```

Several campaign and plotting scripts contain a user-settings section near
the top or bottom of the file. Review those selections before launching a
large campaign or regenerating plots.

## Attribution

Parts of the simulation applications are based on or adapted from DuMux.
DuMux is developed by the DuMux Project contributors and is available from
<https://dumux.org>. See [NOTICE.md](NOTICE.md) for provenance and external
software information.

## License

Software in this repository is licensed under the GNU General Public License
version 3 or later (`GPL-3.0-or-later`). Documentation, published meshes,
figures, and research data are licensed under Creative Commons Attribution
4.0 (`CC-BY-4.0`). Repository licensing metadata is released under Creative
Commons Zero 1.0 (`CC0-1.0`).

File-level SPDX declarations and [`REUSE.toml`](REUSE.toml) are authoritative.
See [LICENSE.md](LICENSE.md) for details and `LICENSES/` for the complete
license texts.
