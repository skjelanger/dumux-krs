# Pore-network bubble simulation

This application couples a two-phase DuMux pore-network model to discrete gas
bubbles. The continuum model supplies throat fluxes and pressures, while the
particle tracker advances bubbles through pores and throats and handles
growth, detachment, merging, trapping, dissolution, and exit events.

Bubble-dependent conductance, viscous-pressure, displacement-flux, advection,
and buoyancy closures are implemented in the local `bubblemodel*`,
`advection.hh`, and `particles.hh` files.

## Requirements and build

Complete the repository-level [installation](../../README.md#installation)
first. This application requires DuMux and `dune-foamgrid`; it does not need
CGAL, Eigen3, Gmsh, or Surface Evolver to configure, build, or run.

Configure the module once from the directory containing the DUNE modules:

```bash
./dune-common/bin/dunecontrol --only=dumux-krs all
```

From the `dumux-krs` directory:

```bash
cmake --build build-cmake --target pnm_bubbles -j
```

## Run one simulation

From the `dumux-krs` directory:

```bash
cd build-cmake/appl/pnm-bubbles
./pnm_bubbles showcase.input
```

CMake links `showcase.input`, `showcase_large.input`, and
`showcase_larger.input` into the build directory. These inputs demonstrate
increasing network sizes. The main groups of settings control:

- the time loop, output intervals, and optional steady-state measurement;
- network geometry and random realization;
- liquid and gas properties and gas production;
- bubble injection, detachment, and stuck-bubble dissolution;
- bubble velocity and hydraulic interaction models; and
- inner/outer particle-flow coupling and time-step retries.

The default `BubbleModel.SlipCondition` is `NoSlip`. The free-slip closure is
present but remains provisional.

## Output

VTK files describe the continuum and particle states. The simulation also
writes `gas_exit_timeseries.csv`. When `Output.ParticleLogging` is enabled it
additionally writes:

- `pore_body_timeseries.csv`;
- `bubble_pore_events.csv`;
- `throat_flux_timeseries.csv`; and
- `bubble_reynolds_G*.csv`.

Files are written relative to the directory from which the executable is run.
The `paraview/` directory contains state files for inspecting the standard and
showcase simulation outputs. The `.pvsm` files refer to locally generated VTK
output; run the corresponding simulation before opening them.

## Validation cases

The `tests` directory contains eight focused input cases covering fixed bubble
velocity, growth and detachment, advection, viscous pressure loss, merging,
continuous injection, trapping, and throat constriction. For example:

```bash
cd build-cmake/appl/pnm-bubbles
./pnm_bubbles tests/test1.input
cd ../../../appl/pnm-bubbles/tests
python3 plot_test1.py
```

Each `plot_test*.py` script reconstructs relevant balances or model values
from the CSV logs and reports the largest deviation.

The short `tests/test1.input` case is also registered as the CTest smoke test
`pnm_bubbles_test1`. After building the module, run it from the repository
root with:

```bash
ctest --test-dir build-cmake -R pnm_bubbles_test1 --output-on-failure
```

## Campaigns and plots

Edit the user-settings section near the top of `python/run_pnm.py`. Select the
base showcase, steady-state behavior, slip condition, parallel worker count,
and arrays of gravity, detachment radius, pore-size statistics, deletion
probability, random seed, and maximum timestep. From the repository root run:

```bash
source python/.venv/bin/activate
python3 appl/pnm-bubbles/python/run_pnm.py
```

The runner requires the compiled `pnm_bubbles` executable. It expands the
selected arrays into independent cases, runs them in parallel, writes each
case under [`data/`](data/README.md), and maintains resumable
`campaign_summary.csv` and `campaign_summary_partial.csv` files.

The `python/plot_steady_runs_byG.py`,
`python/plot_steady_runs_byP.py`, `python/plot_steady_runs_byRd.py`, and
`python/plot_steady_runs_byT.py` scripts filter and plot those summaries.
For example:

```bash
python3 appl/pnm-bubbles/python/plot_steady_runs_byG.py
python3 appl/pnm-bubbles/python/plot_steady_runs_byT.py
```

Additional utilities in `python/` plot bubble-size and Reynolds-number
distributions, report failed campaign runs, estimate Stokes velocity and time
steps, and provide the Python mirror of the no-slip bubble model used by the
validation plots.

## Included data

Published campaign inputs, metadata, logs, time series, summary tables, and
derived plots are stored in [`data/`](data/README.md). Three no-slip campaign
families are included:

- `campaign_steady_runs_noslip`, based on `showcase.input`;
- `campaign_steady_runs_showcase_large_noslip`, based on
  `showcase_large.input`; and
- `campaign_steady_runs_showcase_larger_noslip`, based on
  `showcase_larger.input`.

Each run directory preserves its exact input and runner metadata. The data
README explains all directory-name fields and individual output files. The
large per-timestep `.vtp` visualization snapshots and crash core dumps are
intentionally excluded from Git. Included `.pvd` manifests may consequently
refer to absent snapshots; rerun the preserved input to regenerate them.

## License

The application and its Python tools are licensed under
`GPL-3.0-or-later`. Published documentation and campaign data are licensed
under `CC-BY-4.0`. See the repository-level `LICENSE.md`, `NOTICE.md`, and
`REUSE.toml` for the authoritative file-level declarations.
