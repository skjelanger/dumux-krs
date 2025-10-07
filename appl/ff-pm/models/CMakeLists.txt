# SPDX-FileCopyrightText: Copyright © DuMux-Course contributors, see AUTHORS.md in root folder
# SPDX-License-Identifier: GPL-3.0-or-later

# executables for exercise_models_coupling_ff-pm
dumux_add_test(NAME exercise_models_coupling_ff-pm
               SOURCES main.cc
               LABELS ffpm)

dune_symlink_to_source_files(FILES "params.input" plotFluxes.py)
