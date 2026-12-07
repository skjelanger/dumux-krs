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

## Bubble behaviour (`particles.hh`)

### Injection and detachment

Gas production is distributed in proportion to inlet pore volume. In a wetting
source pore, gas grows an attached bubble until it reaches the detachment
radius and satisfies the inlet throat's entry conditions. A bubble blocked at
the inlet can remain attached and continue growing. When the source pore is
connected to an invaded throat, newly produced gas enters the continuum phase.

### Movement, merging, and exit

Detached bubbles move according to the configured advection and buoyancy models,
or a prescribed fixed velocity. Throat selection checks the available outgoing
throats and their entry conditions. A blocked bubble can become stuck and may
resume movement when conditions change; `Particles.DissolveStuckBubbles`
controls dissolution of stuck bubbles.

Crossing a throat midpoint transfers bubble volume to the next SCV and records
the associated water counterflux. Bubbles can merge when they touch or cross
within a throat, or touch across a shared pore. Merging preserves their combined
gas volume. Bubbles leaving through the outlet are removed and their gas mass
is counted as exported gas.

The default `BubbleModel.SlipCondition` is `NoSlip`. The free-slip closure is
present but remains provisional.

### Dissolution

Ordinary dissolution converts at most the receiving pore's available continuum
gas capacity, accounting for accepted saturation and gas already queued this step.
Surplus gas stays in a stationary bubble, marked `bubbleDissolving` in particle
VTK output. Its position identifies the receiving SCV, and the existing
`Dissolve` event continues conversion into that SCV on subsequent timesteps.
Completion still requires enough space: a remainder smaller than the pore
volume may have to wait for continuum gas to flow out. The remainder cannot
grow or merge. Discrete bubble volume may still exceed pore volume. Partial
conversions are logged as `dissolving` and completion as `dissolved`; the dissolved
bubble counter increments only when the last portion has been converted.

An overlong bubble (`too-long`) converts equal volumes into the two pores of
its throat. Each share is limited by both pores' available capacity, preserving
the 50/50 split during an overlong conversion. On later timesteps, the stationary
remainder continues this split only while it is still overlong. Once it fits,
it continues ordinary dissolution into the pore owning its remaining volume.
The share transferred to the opposite pore records the corresponding liquid
counterflux; local conversion does not.
The event CSV records one conversion row per receiving pore, while the dissolved
bubble counter still counts the original bubble once.

`Particles.DissolutionSaturationLimit` is required and must be strictly between
zero and one. The supplied inputs use `0.99`, avoiding a singular pressure
equation at complete gas saturation.

## Continuum coupling and Newton solver

The continuum solve accounts for discrete bubble volume and continuum gas
separately. Liquid storage uses `Sw*poreVolume - bubbleVolume`, while continuum
gas storage uses `Sn*poreVolume`.

With `Newton.UseLineSearch=true`,
`Newton.EnableSaturationClipping` controls whether trial saturations outside
the physical bounds (beyond `Newton.SaturationTolerance`) are projected into
`[0,1]`. Clipping defaults to `true`; setting it to `false` uses the standard
DuMux line search without projection. A projected trial requires further Newton
iterations before convergence can be accepted. `Newton.PlausibilityCheck`
remains independent of this option. A terminal retry failure prints the worst
saturation and pressure changes, physical time, and timestep.
`Output.DebugNewtonFailure=true` also logs each recoverable Newton failure.

## Convergence criteria

The checks in `main.cc` and `newtonsolver.hh` operate at three levels: the
continuum Newton solve, particle-flow coupling within a physical timestep, and
optional steady-state detection across accepted timesteps.

### Newton solve

The supplied inputs use DuMux's maximum relative-shift criterion, with
`Newton.MaxRelativeShift = 1e-9`. For each primary variable, the shift between
consecutive Newton iterates is
`abs(u_new - u_old) / max(1, abs(u_new + u_old)/2)`. The maximum over all pore
pressures and saturations must be at most the configured tolerance. Thus, values
below the unit scaling use an absolute shift, while larger values use a relative
shift.

`Newton.MinSteps` sets the minimum number of iterations, and `Newton.MaxSteps`
sets the nominal iteration limit; DuMux can extend the solve while the shift
continues to decrease sufficiently quickly. `Newton.TargetSteps` controls the
suggested next timestep, rather than the acceptance tolerance.

A clipped saturation or an automatic invasion-state switch requires another
Newton iteration. With `Newton.PlausibilityCheck=true`, a converged candidate
must also have saturations within
`[-Newton.SaturationTolerance, 1 + Newton.SaturationTolerance]`. Residual-based
convergence can be enabled through the additional DuMux Newton parameters;
it is disabled by default. The residual reduction used by line search controls
the update and is not itself an additional acceptance criterion in that setup.

### Particle-flow coupling

For an exact fixed point, two consecutive inner coupling iterates must have:

- the same active particle IDs and detached, stuck, and dissolving states;
- matching bubble volumes, with differences no larger than
  `1e-10 * max(abs(V_new), abs(V_old))` for each bubble;
- a maximum global-position difference below
  `ParticleCoupling.AbsolutePositionTolerance` (the supplied inputs use `1e-9 m`);
  and
- a maximum change in the wetting flux supplied to particle advection below
  `ParticleCoupling.AbsoluteFluxTolerance` (the supplied inputs use `1e-15 m^3/s`).

Throat IDs and velocity differences are logged as diagnostics but are not
separate acceptance conditions. Dissolving-state comparison also distinguishes
remainders originating from overlong bubbles.

The solver can also accept a repeatable two-cycle: iterate `m` must match
`m-2`, and `m-1` must match `m-3`, using the same conditions. Adjacent states
can differ. The state predicting more destructive events is preferred, with
normalized event ordering providing a deterministic tie-break.

Inner convergence is followed by an outer event check. The selected and
predicted event sets must agree, and all selected events must be resolved.
Changed event selection or an invasion-state change triggers another replay
from the beginning-of-step particle state. An unresolved selected event raises
the dedicated event-mismatch error. A timestep is accepted only after these
checks; the exact and two-cycle acceptance counters distinguish the two paths.

### Timestep retries

`ParticleCoupling.MaxInnerIterations` and `ParticleCoupling.MaxOuterIterations`
limit the coupling iterations. Recoverable Newton or coupling failures restore
the beginning-of-step state and retry the complete coupled step with a smaller
timestep, rebuilding particle movement and sources for that timestep.

Newton retries use `Newton.MaxTimeStepDivisions` and
`Newton.RetryTimeStepReductionFactor`; coupling retries use
`ParticleCoupling.MaxTimeStepRetries` and `ParticleCoupling.TimeStepReduction`.
Both reduction factors default to `0.5`. The run stops if its retry budget is
exhausted or `TimeLoop.minDt` prevents a further reduction.

### Steady-state detection

With `SteadyState.Enable=true`, one complete window of at least
`SteadyState.BalanceWindowTime` must satisfy all of the following:

1. No primary invasion of a previously fully wetting, non-outlet pore occurs.
   A pore is marked invaded when at least one connected throat is invaded.
   A pore is considered fully wetting when its previous accepted saturation is
   at or below `SteadyState.FullyWettingSnTolerance` (normally `1e-8`). Such an
   invasion resets the window. Snap-off and re-invasion with residual gas are
   allowed; other throat-level changes remain diagnostics.
2. Gas production and top-outlet discharge approximately balance:
   `abs(M_produced - M_exited) / abs(M_produced) <= SteadyState.FluxTolerance`.
   Both discrete and continuum gas are included, while internal dissolution
   is excluded from external production. This check requires nonzero production.
3. Total retained gas volume is approximately stable. The code compares the
   time-weighted means in the first and second halves of the same window:
   `abs(V_mean_2 - V_mean_1) / max(abs(V_mean_1), abs(V_mean_2))`
   must not exceed `SteadyState.GasVolumeTolerance`. Total gas volume includes
   continuum gas and discrete bubbles; two negligible means satisfy this check.

The supplied settings use `MinTime = 0.5 s`, `BalanceWindowTime = 1.0 s`, and
`0.05` for both balance tolerances. No window includes data before `MinTime`.
A failed balance window starts a new window at its end. Only one qualifying
window is required, and that same window supplies the steady statistics;
there is no separate measurement interval. With `StopWhenReached=true`, the
simulation stops at its end. The reported `Steady state time` is the window's
start, while `Steady stop time` is its end.

## Output

`Output.DebugDissolution=true` prints one compact line per dissolution in
each accepted timestep, including the converted and remaining bubble volumes.
Coupling replays are omitted, and failed Newton solves report the affected pores.
Add `Output.DebugDissolutionNewton=true` for the full per-update Newton trace.
If omitted, `Output.DebugDissolution` follows `Output.DebugParticles`.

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
