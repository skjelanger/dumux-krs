# SPDX-FileCopyrightText: Copyright © DuMux-Course contributors, see AUTHORS.md in root folder
# SPDX-License-Identifier: GPL-3.0-or-later

set(CMAKE_BUILD_TYPE Debug)

add_input_file_links()
dune_symlink_to_source_files(FILES grids)

dune_add_test(NAME exercise_porenetwork_pc_sw_static
              SOURCES main_static.cc)

dune_add_test(NAME exercise_porenetwork_pc_sw_dynamic
              SOURCES main_dynamic.cc
              COMPILE_DEFINITIONS ISOTHERMAL=1
              COMIPLE_DEFINITIONS DRAINAGE=1
              COMPILE_DEFINITIONS NOREGULARIZTAION=0)

