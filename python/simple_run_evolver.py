#!/usr/bin/env python3

'''
Python script for creating the pill-shaped bubble geometry from bubble.fe, using 
surface evolver. https://kenbrakke.com/evolver/evolver.html.

'''

import subprocess
from pathlib import Path

workdir = Path.home() / "dumux-install/dumux/dumux-krs/appl/bubble-velocity"
fe_file = workdir / "bubble.fe"

evolver = Path.home() / "opt/evolver-2.70/src/evolver"
fe_scripts = Path.home() / "opt/evolver-2.70/fe"

export_off_script = fe_scripts / "off.cmd"
export_stl_script = fe_scripts / "stl.cmd"

out_off = workdir / "bubble.off"
out_stl = workdir / "bubble.stl"

cmds = f"""
chdir "{workdir}"
load "{fe_file}"
Rad := 0.35
Vtarget := (4.0/3.0)*pi*Rad^3;
set body[1] target Vtarget;
recalc;
printf "\\nDEBUG: Rad=%g  Vtarget=%g\\n", Rad, Vtarget;

recalc

// --- evolution ---
refine edges
u
g 20
u

refine edges
u
g 50
u

refine edges
u
u
g 30
u
rawv
u
u

refine edges
u
g 50
u

refine edges
u
g50
u

refine edges
u
g50
u

refine edges
u
g50
u

refine edges
u
g50
u

refine edges
u
g50
u

rawv
u

// --- export OFF ---
read "{export_off_script}"
show_expr facets where 1
do_off >>> "{out_off}"

// --- export STL ---
read "{export_stl_script}"
stl >>> "{out_stl}"

quit 0
"""

p = subprocess.run(
    [str(evolver)],
    input=cmds,
    text=True,
    cwd=str(workdir),
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
)

print("=== STDOUT ===")
print(p.stdout)
print("=== STDERR ===")
print(p.stderr)
print("Return code:", p.returncode)
