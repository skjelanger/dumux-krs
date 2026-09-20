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
               COMPILE_DEFINITIONS TYPETAG_MASS=DFGChannelTestMassBox)
