#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later

"""Generate and relax one axisymmetric pill-bubble surface.

The script selects a Surface Evolver template from the requested bubble and
throat dimensions, iterates until the energy and volume residuals converge,
and exports the resulting surface for subsequent volume meshing.
"""

import argparse
import math
import subprocess
from pathlib import Path
import re
import shutil

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rad", type=float, required=True, help="Bubble radius (same units as FE)")
    parser.add_argument("--throatradius", type=float, required=True, help="Throat radius.")
    parser.add_argument("--delta", type=float, required=True, help="Wetting thickness (relative).")
    parser.add_argument("--refine-iters", type=int, default=2)
    parser.add_argument("--tolVerr", type=float, default=1e-10)
    parser.add_argument("--tolE", type=float, default=1e-4)
    parser.add_argument("--max-iters", type=int, default=10)
    parser.add_argument("--required-good-iters", type=int, default=2)
    parser.add_argument("--allow-nonconverged", action="store_true")
    parser.add_argument("--workdir", type=Path, default=Path.cwd())
    args = parser.parse_args()

    workdir = Path(args.workdir).resolve()
    script_dir = Path(__file__).resolve().parent
    evolverdir = (script_dir / "evolver_files").resolve()
    evolver = Path.home() / "opt/evolver-2.70/src/evolver"
    fe_scripts = Path.home() / "opt/evolver-2.70/fe"

    base10_fe  =        evolverdir / "bubble10.fe"
    base10_short_fe  =  evolverdir / "bubble10_short.fe"
    base10_0w01_fe  =        evolverdir / "bubble10_0w01.fe"
    base10_short_0w01_fe  =  evolverdir / "bubble10_short_0w01.fe"
    base10_0w001_fe  =        evolverdir / "bubble10_0w001.fe"
    base10_short_0w001_fe  =  evolverdir / "bubble10_short_0w001.fe"
    base10_0w0001_fe  =        evolverdir / "bubble10_0w0001.fe"
    base10_short_0w0001_fe  =  evolverdir / "bubble10_short_0w0001.fe"
    
    base25_fe  =        evolverdir / "bubble25.fe"
    base25_short_fe  =  evolverdir / "bubble25_short.fe"
    base25_xshort_fe  = evolverdir / "bubble25_xshort.fe"
    base25_0w01_fe  =        evolverdir / "bubble25_0w01.fe"
    base25_long_0w01_fe  =  evolverdir / "bubble25_long_0w01.fe"
    base25_short_0w01_fe  =  evolverdir / "bubble25_short_0w01.fe"
    base25_xshort_0w01_fe  = evolverdir / "bubble25_xshort_0w01.fe"
    base25_0w001_fe  =        evolverdir / "bubble25_0w001.fe"
    base25_short_0w001_fe  =  evolverdir / "bubble25_short_0w001.fe"
    base25_xshort_0w001_fe  = evolverdir / "bubble25_xshort_0w001.fe"
    base25_0w0001_fe  =        evolverdir / "bubble25_0w0001.fe"
    base25_short_0w0001_fe  =  evolverdir / "bubble25_short_0w0001.fe"
    base25_xshort_0w0001_fe  = evolverdir / "bubble25_xshort_0w0001.fe"


    base40_0w01_fe  =        evolverdir / "bubble40_0w01.fe"
    base40_short_0w01_fe  =  evolverdir / "bubble40_short_0w01.fe"
    base40_xshort_0w01_fe  = evolverdir / "bubble40_xshort_0w01.fe"
    base40_long_0w01_fe  =   evolverdir / "bubble40_long_0w01.fe"
    
    base50_fe  =        evolverdir / "bubble50.fe"
    base50_short_fe  =  evolverdir / "bubble50_short.fe"
    base50_xshort_fe  = evolverdir / "bubble50_xshort.fe"
    base50_0w01_fe  =        evolverdir / "bubble50_0w01.fe"
    base50_short_0w01_fe  =  evolverdir / "bubble50_short_0w01.fe"
    base50_xshort_0w01_fe  = evolverdir / "bubble50_xshort_0w01.fe"
    base50_0w001_fe  =        evolverdir / "bubble50_0w001.fe"
    base50_short_0w001_fe  =  evolverdir / "bubble50_short_0w001.fe"
    base50_xshort_0w001_fe  = evolverdir / "bubble50_xshort_0w001.fe"
    base50_0w0001_fe  =        evolverdir / "bubble50_0w0001.fe"
    base50_short_0w0001_fe  =  evolverdir / "bubble50_short_0w0001.fe"
    base50_xshort_0w0001_fe  = evolverdir / "bubble50_xshort_0w0001.fe"

    state_fe = workdir / "_state.fe"

    Rad = args.rad
    throat_radius = args.throatradius
    refine_iters = args.refine_iters
    tolVerr = args.tolVerr
    tolE = args.tolE
    max_iters = args.max_iters
    required_good_iters = max(1, args.required_good_iters)
    allow_nonconverged = args.allow_nonconverged

    export_off_script = fe_scripts / "off.cmd"
    export_stl_script = fe_scripts / "stl.cmd"
    out_off = workdir / "bubble.off"
    out_stl = workdir / "bubble.stl"
    out_vtk = workdir / f"bubble_vtks/bubble{int(throat_radius)}_r{int(Rad*100)}.vtk"
    workdir.mkdir(parents=True, exist_ok=True)
    out_vtk.parent.mkdir(parents=True, exist_ok=True)

    ENERGY_RE = re.compile(r"ENERGY\s+([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)")
    VOL_RE    = re.compile(r"VOL\s+([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)")
    VOLERR_RE = re.compile(r"VOLERR\s+([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)")

    def resolve_macro(name: str) -> str:
        return f"{name};"

    def run_evolver(load_file: Path, *, macro: str, dump_state: bool):
        dump_line = f'dump "{state_fe}"' if dump_state else ""
        macro_body = resolve_macro(macro)
        cmds = f"""
chdir "{workdir}"
load "{load_file}"

Rad := {Rad}
Vtarget := (4.0/3.0)*pi*Rad^3;
set body[1] target Vtarget;
recalc;

{macro_body}
recalc;
print warning_messages
printf "ENERGY %.17g\\n", total_energy;
printf "VOL %.17g\\n", body[1].volume;
printf "VOLERR %.17g\\n", (body[1].volume - Vtarget)/Vtarget;

{dump_line}
quit 0
"""
        p = subprocess.run([str(evolver)], input=cmds, text=True, cwd=str(workdir), capture_output=True)
        if p.returncode != 0:
            raise RuntimeError(f"Evolver failed.\n--- STDOUT ---\n{p.stdout}\n--- STDERR ---\n{p.stderr}\n")

        mE = ENERGY_RE.findall(p.stdout)
        mV = VOL_RE.findall(p.stdout)
        mR = VOLERR_RE.findall(p.stdout)
        if not (mE and mV and mR):
            raise RuntimeError("Could not find ENERGY/VOL/VOLERR.\n" + p.stdout)

        return float(mE[-1]), float(mV[-1]), float(mR[-1])

    def export_off_and_stl(load_file: Path):
        cmds = f"""
chdir "{workdir}"
load "{load_file}"

read "{export_off_script}"
show_expr facets where 1
do_off >>> "{out_off}"

read "{export_stl_script}"
stl >>> "{out_stl}"

{{  // begin VTK export block
  renumber_all;
  printf "# vtk DataFile Version 3.0\\n" >>> "{out_vtk}";
  printf "Surface Evolver Export\\n" >> "{out_vtk}";
  printf "ASCII\\nDATASET POLYDATA\\n" >> "{out_vtk}";

  printf "POINTS %d double\\n", vertex_count >> "{out_vtk}";
  foreach vertex vv do {{
     printf "%.15g %.15g %.15g\\n", vv.x, vv.y, vv.z >> "{out_vtk}"
  }};

  printf "POLYGONS %d %d\\n", facet_count, facet_count * 4 >> "{out_vtk}";
  foreach facet ff do {{
    printf "3 %d %d %d\\n", ff.vertex[1].id-1, ff.vertex[2].id-1, ff.vertex[3].id-1 >> "{out_vtk}"
  }};

  printf "POINT_DATA %d\\n", vertex_count >> "{out_vtk}";
}}

quit 0
"""
        p = subprocess.run([str(evolver)], input=cmds, text=True, cwd=str(workdir), capture_output=True)
        if p.returncode != 0:
            raise RuntimeError(f"Export failed.\n--- STDOUT ---\n{p.stdout}\n--- STDERR ---\n{p.stderr}\n")

    # loop
    throat_radius = args.throatradius
    delta = args.delta
    if throat_radius == 10:
        if Rad >= 0.10:
            if delta == 0.01:
                load_file = base10_0w01_fe
            elif delta == 0.001:
                load_file = base10_0w001_fe
            elif delta == 0.0001:
                load_file = base10_0w0001_fe
            elif delta == 0.0:
                load_file = base10_fe
            else:
                raise ValueError(f"Unsupported delta: {delta}")
        else:
            if delta == 0.01:
                load_file = base10_short_0w01_fe
            elif delta == 0.001:
                load_file = base10_short_0w001_fe
            elif delta == 0.0001:
                load_file = base10_short_0w0001_fe
            elif delta == 0.0:
                load_file = base10_short_fe
            else:
                raise ValueError(f"Unsupported delta: {delta}")

    elif throat_radius == 25:
        if Rad > 0.50:
            if delta == 0.01:
                load_file = base25_long_0w01_fe
            else:
                raise ValueError(f"Unsupported delta: {delta}")

        elif Rad > 0.30:
            if delta == 0.01:
                load_file = base25_0w01_fe
            elif delta == 0.001:
                load_file = base25_0w001_fe
            elif delta == 0.0001:
                load_file = base25_0w0001_fe
            elif delta == 0.0:
                load_file = base25_fe
            else:
                raise ValueError(f"Unsupported delta: {delta}")
        elif Rad > 0.08:
            if delta == 0.01:
                load_file = base25_short_0w01_fe
            elif delta == 0.001:
                load_file = base25_short_0w001_fe
            elif delta == 0.0001:
                load_file = base25_short_0w0001_fe
            elif delta == 0.0:
                load_file = base25_short_fe
            else:
                raise ValueError(f"Unsupported delta: {delta}")
        else:
            if delta == 0.01:
                load_file = base25_xshort_0w01_fe
            elif delta == 0.001:
                load_file = base25_xshort_0w001_fe
            elif delta == 0.0001:
                load_file = base25_xshort_0w0001_fe
            elif delta == 0.0:
                load_file = base25_xshort_fe
            else:
                raise ValueError(f"Unsupported delta: {delta}")

    elif throat_radius == 40:
        if Rad > 0.70:
            if delta == 0.01:
                load_file = base40_long_0w01_fe
            else:
                raise ValueError(f"Unsupported delta: {delta}")
        elif Rad > 0.40:
            if delta == 0.01:
                load_file = base40_0w01_fe
            else:
                raise ValueError(f"Unsupported delta: {delta}")
        elif Rad > 0.20:
            if delta == 0.01:
                load_file = base40_short_0w01_fe
            else:
                raise ValueError(f"Unsupported delta: {delta}")
        else:
            if delta == 0.01:
                load_file = base40_xshort_0w01_fe
            else:
                raise ValueError(f"Unsupported delta: {delta}")

    elif throat_radius == 50:
        if Rad > 0.50:
            if delta == 0.01:
                load_file = base50_0w01_fe
            elif delta == 0.001:
                load_file = base50_0w001_fe
            elif delta == 0.0001:
                load_file = base50_0w0001_fe
            elif delta == 0.0:
                load_file = base50_fe
            else:
                raise ValueError(f"Unsupported delta: {delta}")
        elif Rad > 0.24:
            if delta == 0.01:
                load_file = base50_short_0w01_fe
            elif delta == 0.001:
                load_file = base50_short_0w001_fe
            elif delta == 0.0001:
                load_file = base50_short_0w0001_fe
            elif delta == 0.0:
                load_file = base50_short_fe
            else:
                raise ValueError(f"Unsupported delta: {delta}")
        else:
            if delta == 0.01:
                load_file = base50_xshort_0w01_fe
            elif delta == 0.001:
                load_file = base50_xshort_0w001_fe
            elif delta == 0.0001:
                load_file = base50_xshort_0w0001_fe
            elif delta == 0.0:
                load_file = base50_xshort_fe
            else:
                raise ValueError(f"Unsupported delta: {delta}")
    else:
        raise ValueError(f"Unsupported throat radius: {throat_radius}, delta: {delta}")

    print(f"Using FE file: {load_file}")
    prev_E = None
    good_streak = 0
    last_relE = float("inf")
    last_verr = float("inf")

    # --- 1) initial step ---
    E, V, Verr = run_evolver(load_file, macro="gogo_initial", dump_state=True)
    load_file = state_fe
    prev_E = E

    print(f"iter 01, gogo_initial: E={E:.10g} rel_dE=inf V={V:.10g} Verr={Verr:.3e}")

    # --- 2) iterate with gogo_go until converged or max-iters reached ---
    converged = False
    last_it = 1
    refine_count = 0

    for it in range(2, max_iters + 1):
        last_it = it

        if refine_count < refine_iters:
            macro = "gogo_ref"
            refine_count += 1
        else:
            macro = "gogo_go"

        E, V, Verr = run_evolver(load_file, macro=macro, dump_state=True)
        load_file = state_fe

        if math.isfinite(E) and math.isfinite(prev_E) and abs(E) > 0.0:
            relE = abs(E - prev_E) / abs(E)
        else:
            relE = float("inf")

        okE = math.isfinite(relE) and relE < tolE
        okV = math.isfinite(Verr) and abs(Verr) < tolVerr

        last_relE = relE
        last_verr = Verr

        if okE and okV:
            good_streak += 1
        else:
            good_streak = 0

        print(
            f"iter {it:02d}, {macro}: "
            f"E={E:.10g} rel_dE={relE:.3e} "
            f"V={V:.10g} Verr={Verr:.3e} "
            f"refine_count={refine_count} "
            f"good_streak={good_streak}"
        )

        prev_E = E

        if good_streak >= required_good_iters:
            converged = True
            break

    if not converged:
        if allow_nonconverged:
            print(
                "Warning: convergence criteria not met after the allowed iterations; "
                f"exporting the latest state (last rel_dE={last_relE:.3e}, Verr={last_verr:.3e})."
            )
        else:
            out_off.unlink(missing_ok=True)
            out_stl.unlink(missing_ok=True)
            out_vtk.unlink(missing_ok=True)
            raise RuntimeError(
                f"Did not converge after {max_iters} iterations "
                f"Last: rel_dE={last_relE:.3e}, Verr={last_verr:.3e}"
            )

    # --- 3) final polish step ---
    if converged or allow_nonconverged:
        prefinal_state = workdir / "_state_prefinal.fe"
        shutil.copyfile(state_fe, prefinal_state)

        prefinal_E = prev_E
        prefinal_relE = last_relE
        prefinal_Verr = last_verr

        E_final, V_final, Verr_final = run_evolver(
            load_file,
            macro="gogo_final",
            dump_state=True,
        )

        load_file = state_fe

        dE = E_final - prev_E
        relE_final = abs(dE) / (abs(E_final) if E_final != 0 else 1.0)

        ok_final_E = math.isfinite(relE_final) and relE_final < tolE
        ok_final_V = math.isfinite(Verr_final) and abs(Verr_final) < tolVerr

        if ok_final_E and ok_final_V:
            print(
                f"iter {last_it + 1:02d}, gogo_final accepted: "
                f"E={E_final:.10g} rel_dE={relE_final:.3e} "
                f"V={V_final:.10g} Verr={Verr_final:.3e}"
            )

            prev_E = E_final
            last_relE = relE_final
            last_verr = Verr_final

        else:
            # Revert to the already-converged pre-final state.
            shutil.copyfile(prefinal_state, state_fe)
            load_file = state_fe

            print(
                f"iter {last_it + 1:02d}, gogo_final rejected; "
                f"reverting to pre-final state: "
                f"E={prefinal_E:.10g} rel_dE={prefinal_relE:.3e} "
                f"Verr={prefinal_Verr:.3e}"
            )

            if not allow_nonconverged:
                # Keep the converged pre-final state rather than failing,
                # provided the pre-final state was actually converged.
                if not (
                    math.isfinite(prefinal_relE)
                    and prefinal_relE < tolE
                    and math.isfinite(prefinal_Verr)
                    and abs(prefinal_Verr) < tolVerr
                ):
                    out_off.unlink(missing_ok=True)
                    out_stl.unlink(missing_ok=True)
                    out_vtk.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"Final polish failed and pre-final state was not acceptable. "
                        f"Final: rel_dE={relE_final:.3e}, Verr={Verr_final:.3e}. "
                        f"Pre-final: rel_dE={prefinal_relE:.3e}, Verr={prefinal_Verr:.3e}."
                    )

    export_off_and_stl(state_fe)
    print("Wrote:", out_off)
    print("Wrote:", out_stl)
    print("Wrote:", out_vtk)


if __name__ == "__main__":
    main()
