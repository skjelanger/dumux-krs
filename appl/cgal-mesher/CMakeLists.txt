
option(DUMUX_KRS_ENABLE_CGAL_MESHER
       "Build the optional CGAL bubble-meshing executable"
       ON)

if(DUMUX_KRS_ENABLE_CGAL_MESHER)
    find_package(CGAL QUIET)
    find_package(Eigen3 3.2 QUIET NO_MODULE)

    if(TARGET CGAL::CGAL AND TARGET Eigen3::Eigen)
        dune_add_test(SOURCES cgal_pill_mesher.cc)
        target_link_libraries(cgal_pill_mesher PRIVATE CGAL::CGAL Eigen3::Eigen)
    else()
        message(STATUS
            "Skipping optional cgal_pill_mesher target: CGAL and/or Eigen3 not found")
    endif()
endif()
