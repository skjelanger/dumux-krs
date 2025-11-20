# SPDX-FileCopyrightText: Copyright © DuMux Project contributors, see AUTHORS.md in root folder
# SPDX-License-Identifier: GPL-3.0-or-later

dumux_add_test(NAME test_ff_stokes_permeability_upscaling_diamond
               SOURCES main.cc
               COMPILE_DEFINITIONS TYPETAG_MOMENTUM=PoreFlowTestMomentumDiamond
               LABELS freeflow navierstokes
               CMAKE_GUARD "( dune-subgrid_FOUND )")
