# SPDX-FileCopyrightText: Copyright © DuMux Project contributors, see AUTHORS.md in root folder
# SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Modified for dumux-krs by Kristoffer Skjelanger, 2025-2026.

add_input_file_links()
add_subdirectory(tests)

dumux_add_test(NAME pnm_bubbles
               SOURCES main.cc
               COMPILE_DEFINITIONS ISOTHERMAL=1)

dune_symlink_to_source_files(FILES
    showcase.input
    showcase_large.input
    showcase_larger.input
)
