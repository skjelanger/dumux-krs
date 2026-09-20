# dumux-krs

`dumux-krs` is a DuMux module for studying gas-bubble transport in pore
networks and confined Stokes flow. It contains three principal applications:

- `appl/bubble-velocity`: resolved single-bubble Stokes simulations, mesh
  generation, fitting, and convergence analysis;
- `appl/pnm-bubbles`: a pore-network model coupling continuum flow to
  discrete bubble tracking; and
- `appl/cgal-mesher`: the CGAL-based volume mesher used by the resolved-flow
  workflow.

Each application has its own README with its inputs, workflows, and data
naming conventions.

## Building

The module requires a compatible DuMux installation and its DUNE
dependencies. From the directory containing the DUNE modules, configure and
build with, for example:

```bash
./dune-common/bin/dunecontrol --only=dumux-krs all
```

CGAL and Eigen3 are additionally required to build `cgal_pill_mesher`. The
Python workflows list their imports directly and are intended to be run from
a scientific Python environment containing NumPy, SciPy, pandas, and
Matplotlib.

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
