# SPDX-FileCopyrightText: Copyright © DuMux-Course contributors, see AUTHORS.md in root folder
# SPDX-License-Identifier: GPL-3.0-or-later

# executables for ex_interface_coupling_ff-pm
dumux_add_test(NAME exercise_turbulence_coupling_ff-pm
               SOURCES main.cc
               LABELS ffpm)

# add a symlink for each input file
add_input_file_links()
