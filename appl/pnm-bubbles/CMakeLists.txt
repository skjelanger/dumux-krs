# SPDX-FileCopyrightText: Copyright © DuMux Project contributors, see AUTHORS.md in root folder
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Modified for dumux-krs by Kristoffer Skjelanger, 2025-2026.

add_input_file_links()
add_subdirectory(tests)

dumux_add_test(NAME pnm_bubbles
               SOURCES main.cc
               COMPILE_DEFINITIONS ISOTHERMAL=1
               COMPILE_ONLY)

# A short fixed-velocity case that exercises the PNM time loop and particle
# coupling without depending on generated network files.
dumux_add_test(NAME pnm_bubbles_test1
               TARGET pnm_bubbles
               CMD_ARGS tests/test1.input
               LABELS pnm smoke
               TIMEOUT 60)

if(Python3_Interpreter_FOUND)
    dumux_add_test(NAME pnm_bubbles_event_coupling
                   TARGET pnm_bubbles
                   COMMAND ${Python3_EXECUTABLE}
                   CMD_ARGS ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_event_coupling.py $<TARGET_FILE:pnm_bubbles>
                   LABELS pnm
                   TIMEOUT 60)
endif()

dune_symlink_to_source_files(FILES
    calculate_permeability.input
    gdl_T40_cube_square.dgf
    PTL1.dgf
    PTL2.dgf
    showcase.input
    showcase_large.input
    showcase_larger.input
)
