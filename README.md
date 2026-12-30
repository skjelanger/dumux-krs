# dumux-krs

`dumux-krs` is primarily a DuMux pore-network application for simulating the
production and transport of discrete gas bubbles. It couples two-phase flow
in a pore network to particle tracking with bubble growth, detachment,
advection, buoyancy, merging, trapping, dissolution, and exit events.

<p align="center">
  <img src="docs/gifs/PNM10_100G_github.gif"
       alt="Animated pore-network bubble simulation"
       width="600">
</p>

<p align="center"><em>Example pore-network bubble simulation.</em></p>

The repository also contains the resolved single-bubble simulations used to
develop the pore-network closure relations. Most users can run the PNM model
and use the published data without rebuilding those closures or generating
new three-dimensional meshes.

## Repository components

| Component | Purpose | Documentation |
|---|---|---|
| `appl/pnm-bubbles` | Main pore-network bubble simulator, validation cases, campaign runner, and analysis scripts. | [PNM-bubbles README](appl/pnm-bubbles/README.md) |
| `appl/bubble-velocity` | Optional resolved Stokes simulations and closure fitting/convergence analysis. | [Bubble-velocity README](appl/bubble-velocity/README.md) |
| `appl/cgal-mesher` | Optional CGAL volume-meshing tool for generating additional resolved-flow meshes. | [CGAL mesher README](appl/cgal-mesher/README.md) |

The fitted closure relations from `bubble-velocity` are already implemented
in `pnm-bubbles`; they do not need to be refitted before using the PNM model.

## Installation

### Required for the PNM application

- A C++ compiler and CMake 3.16 or newer.
- DuMux and its DUNE dependencies. This module is currently developed with
  DuMux `3.11-dev` and DUNE `2.10`.
- `dune-foamgrid`, used by the pore-network grid.
- Python 3.10 or newer for campaign management and plotting.

Install DuMux, DUNE, and `dune-foamgrid` using the DuMux installation
instructions. On Ubuntu, the remaining basic system tools can typically be
installed with:

```bash
sudo apt install build-essential cmake python3 python3-venv
```

Place or clone `dumux-krs` beside the other DUNE modules:

```bash
cd <dune-module-root>
git clone https://git.iws.uni-stuttgart.de/Skjelanger/dumux-krs.git
```

The relevant directory layout is:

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

Configure the module and build its available targets from the DUNE-module
root:

```bash
./dune-common/bin/dunecontrol --only=dumux-krs all
```

This creates `dumux-krs/build-cmake`. CGAL and Eigen3 are optional: when they
are unavailable, configuration prints a status message and skips only the
`cgal_pill_mesher` target. The PNM and bubble-velocity solvers still build.

To rebuild only the main PNM executable:

```bash
cd dumux-krs
cmake --build build-cmake --target pnm_bubbles -j
```

### Automated smoke tests

CTest is CMake's test runner. This repository registers three end-to-end
smoke tests: PNM validation case 1, the resolved Stokes solver on a bundled
coarsest r=30 µm mesh, and—when CGAL and Eigen3 are installed—regeneration of
that mesh geometry with CGAL. Build and run them with:

```bash
cmake --build build-cmake --target build_tests -j
ctest --test-dir build-cmake --output-on-failure
```

List the registered tests without running them using
`ctest --test-dir build-cmake -N`.

### Python environment

Create the shared analysis environment from `dumux-krs`:

```bash
python3 -m venv python/.venv
source python/.venv/bin/activate
python3 -m pip install numpy scipy pandas matplotlib pillow
```

The PNM runner itself mainly uses the Python standard library, while the
packages above support the validation and campaign plots.

## Run the pore-network model

The standard showcase uses a 5 × 5 × 5 pore network:

```bash
cd build-cmake/appl/pnm-bubbles
./pnm_bubbles showcase.input
```

`showcase_large.input` and `showcase_larger.input` provide larger networks.
The executable writes VTK output and `gas_exit_timeseries.csv` in the current
working directory. Additional particle, pore, throat, and Reynolds-number
tables are written when `Output.ParticleLogging = true`.

Eight focused validation cases are included under
`appl/pnm-bubbles/tests/`. Campaign generation, validation plots, model
parameters, and all output files are described in the
[PNM-bubbles README](appl/pnm-bubbles/README.md).

## Run a PNM campaign

Edit the user-settings section near the top of
`appl/pnm-bubbles/python/run_pnm.py`, then run from `dumux-krs`:

```bash
source python/.venv/bin/activate
python3 appl/pnm-bubbles/python/run_pnm.py
```

The runner expands the selected parameter arrays into independent cases,
runs them in parallel, and maintains resumable campaign summaries under
`appl/pnm-bubbles/data/`. Example analysis commands are:

```bash
python3 appl/pnm-bubbles/python/plot_steady_runs_byG.py
python3 appl/pnm-bubbles/python/plot_steady_runs_byP.py
python3 appl/pnm-bubbles/python/plot_steady_runs_byRd.py
python3 appl/pnm-bubbles/python/plot_steady_runs_byT.py
```

## Included PNM data

[`appl/pnm-bubbles/data`](appl/pnm-bubbles/data/README.md) contains published
inputs, run metadata, logs, time series, campaign summaries, and derived
plots for three no-slip campaign families based on `showcase.input`,
`showcase_large.input`, and `showcase_larger.input`.

Large per-timestep `.vtp` snapshots and crash core dumps are excluded from
Git. Included `.pvd` manifests can therefore refer to omitted snapshots; run
the preserved input again to regenerate a complete visualization sequence.
The data README explains the campaign and run-directory naming conventions.

## Optional resolved-flow and meshing tools

The `bubble_velocity_stokes` solver can be built and run without CGAL,
Eigen3, Gmsh, or Surface Evolver because three normal ready-to-run meshes are
included for bubbles with equivalent radii of 20, 30, and 40 µm. A coarsest
r=30 µm mesh is also included for the automated smoke test:

```bash
cmake --build build-cmake --target bubble_velocity_stokes -j
cd build-cmake/appl/bubble-velocity
./bubble_velocity_stokes params.input
```

Resolved pressure-, gravity-, and combined-forcing campaigns are published
under [`appl/bubble-velocity/data`](appl/bubble-velocity/data/README.txt).
The [bubble-velocity README](appl/bubble-velocity/README.md) documents the
solver, parameter sweeps, fitting scripts, convergence plots, and mesh naming.

Generating new meshes with the CGAL pipeline additionally requires CGAL,
Eigen3, Gmsh, `meshio`, `pyvista`, and VTK:

```bash
sudo apt install libcgal-dev libeigen3-dev gmsh
source python/.venv/bin/activate
python3 -m pip install meshio pyvista vtk
```

Rerun `dunecontrol` after installing CGAL and Eigen3 so that the optional
`cgal_pill_mesher` target is created. Surface Evolver 2.70 is only required
to produce bubble shapes that are not already present in the 31 published
25 µm-throat OFF surfaces. See the
[CGAL mesher README](appl/cgal-mesher/README.md) for the complete workflow.

## Output locations

- Direct solver runs write into their current working directory.
- PNM campaigns and their plots are written below
  `appl/pnm-bubbles/data/`.
- Raw bubble-velocity sweeps are written below
  `build-cmake/appl/bubble-velocity/sweep_runs/`.
- Bubble-velocity analysis figures are written to
  `appl/bubble-velocity/plots/`.
- Generated mesh intermediates are stored below
  `appl/bubble-velocity/mesh/` and are ignored except for the published OFF
  cache, three normal `.msh` meshes, and the coarsest CTest mesh.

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
