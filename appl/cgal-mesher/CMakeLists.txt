
find_package(CGAL COMPONENTS)
find_package(Eigen3 3.2 REQUIRED NO_MODULE)

dune_add_test(SOURCES cgal_pill_mesher.cc)
target_link_libraries(cgal_pill_mesher PRIVATE CGAL::CGAL)
target_link_libraries(cgal_pill_mesher PRIVATE Eigen3::Eigen)