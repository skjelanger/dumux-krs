
find_package(CGAL COMPONENTS)

dune_add_test(SOURCES test_cgal_mesher.cc)
target_link_libraries(test_cgal_mesher PRIVATE CGAL::CGAL)

