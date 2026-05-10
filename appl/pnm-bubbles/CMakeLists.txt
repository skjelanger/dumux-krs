# SPDX-FileCopyrightText: Copyright © DuMux Project contributors, see AUTHORS.md in root folder
# SPDX-License-Identifier: GPL-3.0-or-later

add_input_file_links()

dumux_add_test(NAME pnm_bubbles
               SOURCES main.cc
               COMPILE_DEFINITIONS ISOTHERMAL=1)

dumux_add_test(NAME test1
               TARGET pnm_bubbles
               COMMAND ${CMAKE_CURRENT_BINARY_DIR}/pnm_bubbles test1.input)