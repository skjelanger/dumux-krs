
option(DUMUX_KRS_ENABLE_CGAL_MESHER
       "Build the optional CGAL bubble-meshing executable"
       ON)

if(DUMUX_KRS_ENABLE_CGAL_MESHER)
    find_package(CGAL QUIET)
    find_package(Eigen3 3.2 QUIET NO_MODULE)

    if(TARGET CGAL::CGAL AND TARGET Eigen3::Eigen)
        dune_add_test(NAME cgal_pill_mesher
                      SOURCES cgal_pill_mesher.cc
                      COMPILE_ONLY)
        target_link_libraries(cgal_pill_mesher PRIVATE CGAL::CGAL Eigen3::Eigen)

        # Mesh the same r=30 micrometre, 25 micrometre-throat geometry used by
        # the coarse bubble-velocity smoke test. Keep generated output in an
        # isolated build-tree directory.
        set(CGAL_MESHER_TEST_DIR "${CMAKE_CURRENT_BINARY_DIR}/r30_coarsest_test")
        file(MAKE_DIRECTORY "${CGAL_MESHER_TEST_DIR}")
        dune_add_test(NAME cgal_pill_mesher_r30_coarsest
                      TARGET cgal_pill_mesher
                      CMD_ARGS 1 0.30
                               ${CMAKE_CURRENT_SOURCE_DIR}/../bubble-velocity/mesh/_work_throat25/r30/bubble.off
                               25 200 --h 0.06
                      WORKING_DIRECTORY "${CGAL_MESHER_TEST_DIR}"
                      LABELS cgal mesh smoke
                      TIMEOUT 180)
    else()
        message(STATUS
            "Skipping optional cgal_pill_mesher target: CGAL and/or Eigen3 not found")
    endif()
endif()
