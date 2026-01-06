# SPDX-FileCopyrightText: Copyright © DuMux Project contributors, see AUTHORS.md in root folder
# SPDX-License-Identifier: GPL-3.0-or-later

dune_symlink_to_source_files(FILES params.input channel_3d.msh channel_3d.msh)


# Navier-Stokes version of the test (Re=20)
# inherited from stokes_dfg_benchmark_stationary_pq1bubble_box
dumux_add_test(NAME bubble_velocity_stokes
               SOURCES main.cc
               COMPILE_DEFINITIONS TYPETAG_MOMENTUM=DFGChannelTestMomentumPQ1Bubble
               COMPILE_DEFINITIONS TYPETAG_MASS=DFGChannelTestMassBox)
