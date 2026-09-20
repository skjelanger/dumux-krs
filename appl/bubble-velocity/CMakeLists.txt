# SPDX-FileCopyrightText: Copyright © DuMux Project contributors, see AUTHORS.md in root folder
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Modified for dumux-krs by Kristoffer Skjelanger, 2025-2026.

dune_symlink_to_source_files(FILES params.input)


# Stationary Stokes bubble-velocity application, inherited from
# stokes_dfg_benchmark_stationary_pq1bubble_box.
dumux_add_test(NAME bubble_velocity_stokes
               SOURCES main.cc
               COMPILE_DEFINITIONS TYPETAG_MOMENTUM=DFGChannelTestMomentumPQ1Bubble
               COMPILE_DEFINITIONS TYPETAG_MASS=DFGChannelTestMassBox
               COMPILE_ONLY)

# Keep params.input as the representative user example, but use the coarsest
# bundled r=30 micrometre mesh for the automated smoke test.
dumux_add_test(NAME bubble_velocity_stokes_r30_coarsest
               TARGET bubble_velocity_stokes
               CMD_ARGS params.input
                        -Grid.File
                        ${CMAKE_CURRENT_SOURCE_DIR}/mesh/pill2normalcoarsest25_quart/channel_r30_pill2normalcoarsest25_quart.msh
               LABELS bubble-velocity smoke
               TIMEOUT 300)
