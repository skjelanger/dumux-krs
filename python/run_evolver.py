#!/usr/bin/env python3
import argparse
import subprocess
from pathlib import Path
import re

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rad", type=float, required=True, help="Bubble radius (same units as FE)")
    parser.add_argument("--refine-iters", type=int, default=10)
    parser.add_argument("--tolVerr", type=float, default=1e-6)
    parser.add_argument("--tolE", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--max-iters", type=int, default=15)
    parser.add_argument("--workdir", type=Path, default=Path.cwd())
    args = parser.parse_args()

    workdir = Path(args.workdir).resolve()
    evolver = Path.home() / "opt/evolver-2.70/src/evolver"
    fe_scripts = Path.home() / "opt/evolver-2.70/fe"

    base_fe  = workdir / "bubble.fe"
    state_fe = workdir / "_state.fe"

    export_off_script = fe_scripts / "off.cmd"
    export_stl_script = fe_scripts / "stl.cmd"
    out_off = workdir / "bubble.off"
    out_stl = workdir / "bubble.stl"

    Rad = args.rad
    refine_iters = args.refine_iters
    tolVerr = args.tolVerr
    tolE = args.tolE
    patience = args.patience
    max_iters = args.max_iters

    ENERGY_RE = re.compile(r"ENERGY\s+([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)")
    VOL_RE    = re.compile(r"VOL\s+([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)")
    VOLERR_RE = re.compile(r"VOLERR\s+([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)")

    def run_evolver(load_file: Path, *, macro: str, dump_state: bool):
        dump_line = f'dump "{state_fe}"' if dump_state else ""
        cmds = f"""
chdir "{workdir}"
load "{load_file}"

Rad := {Rad}
Vtarget := (4.0/3.0)*pi*Rad^3;
set body[1] target Vtarget;
recalc;

{macro}
recalc;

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

quit 0
"""
        p = subprocess.run([str(evolver)], input=cmds, text=True, cwd=str(workdir), capture_output=True)
        if p.returncode != 0:
            raise RuntimeError(f"Export failed.\n--- STDOUT ---\n{p.stdout}\n--- STDERR ---\n{p.stderr}\n")

    # loop
    load_file = base_fe
    prev_E = None
    good = 0
    converged = False

    for it in range(1, max_iters + 1):
        macro = "gogo_refine" 
        if it >= refine_iters:
            macro = "gogo_norefine"

        E, V, Verr = run_evolver(load_file, macro=macro, dump_state=True)
        load_file = state_fe

        if prev_E is None:
            relE = float("inf")
            good = 0
        else:
            relE = abs(E - prev_E) / (abs(E) if E != 0 else 1.0)
            okE = relE < tolE
            okV = abs(Verr) < tolVerr
            good = good + 1 if (okE and okV) else 0

        print(f"iter {it:02d}, {macro}: E={E:.10g} rel_dE={relE:.3e} V={V:.10g} Verr={Verr:.3e} good={good}/{patience}")
        prev_E = E
        if (good >= patience) and it>4:
            converged = True
            print("Converged (small energy change + volume OK).")
            break

    if not converged:
        # cleanup outputs to avoid stale files
        out_off.unlink(missing_ok=True)
        out_stl.unlink(missing_ok=True)
        raise RuntimeError(
            f"Did not converge after {max_iters} iterations "
            f"(need {patience} consecutive its with rel_dE<{tolE} and |Verr|<{tolVerr}). "
            f"Last: rel_dE={relE:.3e}, Verr={Verr:.3e}"
        )

    export_off_and_stl(state_fe)
    print("Wrote:", out_off)
    print("Wrote:", out_stl)

if __name__ == "__main__":
    main()
