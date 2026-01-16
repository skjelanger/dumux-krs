#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>

#include <CGAL/Surface_mesh.h>
#include <CGAL/Polygon_mesh_processing/IO/polygon_mesh_io.h>

#include <CGAL/Polygon_mesh_processing/corefinement.h>
#include <CGAL/Polygon_mesh_processing/triangulate_faces.h>
#include <CGAL/Polygon_mesh_processing/repair.h>

#include <CGAL/Polyhedral_mesh_domain_with_features_3.h>
#include <CGAL/Mesh_triangulation_3.h>
#include <CGAL/Mesh_complex_3_in_triangulation_3.h>
#include <CGAL/Mesh_criteria_3.h>
#include <CGAL/make_mesh_3.h>
#include <CGAL/IO/File_medit.h>

#include <CGAL/Weighted_point_3.h>
#include <cmath>
#include <algorithm>
#include <string>

#include <CGAL/Polygon_mesh_processing/clip.h>
#include <CGAL/Plane_3.h>

#include <CGAL/boost/graph/generators.h>

#include <CGAL/Polygon_mesh_processing/self_intersections.h>
#include <CGAL/boost/graph/copy_face_graph.h> 

#include <fstream>
#include <iostream>
#include <iomanip>

namespace PMP = CGAL::Polygon_mesh_processing;

using K = CGAL::Exact_predicates_inexact_constructions_kernel;
using Point = K::Point_3;
using Mesh = CGAL::Surface_mesh<Point>;

int main(int argc, char** argv)
{
  if (argc < 4) {
    std::cerr << "Usage: " << argv[0] << " <target_tets> <bubble_radius> <bubble_off>\n";
    return 1;
  }

  const std::size_t target_tets = static_cast<std::size_t>(std::stoull(argv[1]));
  const double R = std::stod(argv[2]); // bubble radius (pre-rescale units)
  std::string off_path = argv[3];

  // ---- volumes (pre-rescale) ----
  const double width = 0.5;
  const double height = 2;
  const double V_box = width * width * height;
  const double V_bubble = (1.0/3.0) * 3.141592 * R*R*R;
  const double V_fluid = V_box - V_bubble;

  if(V_fluid <= 0.0) {
    std::cerr << "ERROR: V_fluid <= 0. Box volume=" << V_box
              << " bubble volume=" << V_bubble << "\n";
    return 1;
  }

  // ---- initial h estimate ----
  const double C = 0.1;   // calibration constant
  double h = std::cbrt(V_fluid / (C * static_cast<double>(target_tets)));

  std::cout << "Pre-mesh estimate:\n";
  std::cout << "  target_tets = " << target_tets << "\n";
  std::cout << "  R           = " << R << "\n";
  std::cout << "  V_box       = " << V_box << "\n";
  std::cout << "  V_bubble    = " << V_bubble << "\n";
  std::cout << "  V_fluid     = " << V_fluid << "\n";
  std::cout << "  h_guess     = " << h << "\n";

  // ---------- Load bubble OFF ----------
  Mesh bubble;
  if(!PMP::IO::read_polygon_mesh(off_path, bubble) || CGAL::is_empty(bubble)) {
    std::cerr << "ERROR: bubble.off not readable\n";
    return 1;
  }
  if(!CGAL::is_closed(bubble)) {
    std::cerr << "ERROR: bubble.off is not closed\n";
    return 1;
  }

  // Ensure triangulated for downstream robustness
  if(!CGAL::is_triangle_mesh(bubble)) {
    std::cout << "Triangulating faces." << "\n";
    PMP::triangulate_faces(bubble);
  }

  // check if self intersections. This can cause big problems.  
  std::vector<std::pair<Mesh::Face_index, Mesh::Face_index>> inters;
  PMP::self_intersections(bubble, std::back_inserter(inters));
  if(!inters.empty()) {
    std::cerr << "WARNING: bubble has "<<  inters.size() << " self-intersections .\n";
    //return 3;
  }

  // ---------- Create box (as Surface_mesh) ----------
  Mesh box;
  CGAL::make_hexahedron(
    Point(0.0, 0.0, -height/2),
    Point(width, 0.0, -height/2),
    Point(width, width, -height/2),
    Point(0.0, width, -height/2),
    Point(0.0, 0.0, height/2),
    Point(width, 0.0, height/2),
    Point(width, width, height/2),
    Point(0.0, width, height/2),
    box
  );
  PMP::triangulate_faces(box);

  // remove isolated stuff, fix orientation, etc.
  auto clean = [](Mesh& m)
  {
    PMP::remove_isolated_vertices(m);
    PMP::remove_degenerate_faces(m);
    PMP::remove_degenerate_edges(m);
    PMP::duplicate_non_manifold_vertices(m);
    if(!CGAL::is_triangle_mesh(m)) PMP::triangulate_faces(m);
    PMP::remove_isolated_vertices(m);
  };

  clean(bubble);
  clean(box);

  // ---------- Boolean difference: fluid = box - bubble ----------
  Mesh fluid;
  bool ok = PMP::corefine_and_compute_difference(box, bubble, fluid);
  if(!ok || CGAL::is_empty(fluid)) {
    std::cerr << "ERROR: corefine_and_compute_difference failed (intersection issues / bubble not inside box / invalid meshes)\n";
    return 2;
  }

  // Safety: ensure closed + triangulated
  if(!CGAL::is_closed(fluid)) {
    std::cerr << "ERROR: result is not closed\n";
    return 2;
  }
  if(!CGAL::is_triangle_mesh(fluid)) {
    PMP::triangulate_faces(fluid);
  }

  clean(fluid);
  inters.clear();
  PMP::self_intersections(fluid, std::back_inserter(inters));
  if(!inters.empty()) {
    std::cerr << "ERROR: fluid has " << inters.size() << " self-intersections\n";
    return 4;
  }

  // ---------- Meshing ----------
  using Domain   = CGAL::Polyhedral_mesh_domain_with_features_3<K, Mesh>;
  Domain domain(fluid);
  domain.detect_features(120.0);

  using Tr       = CGAL::Mesh_triangulation_3<Domain>::type;
  using C3t3     = CGAL::Mesh_complex_3_in_triangulation_3<Tr>;
  using Criteria = CGAL::Mesh_criteria_3<Tr>;

  Criteria criteria(
    CGAL::parameters::facet_angle = 20,
    CGAL::parameters::facet_size = 0.4*h,
    CGAL::parameters::facet_distance = 0.2*h,
    CGAL::parameters::cell_radius_edge_ratio = 2.0,
    CGAL::parameters::cell_size = h
  );
  
  std::cout << "Making mesh ...\n";
  C3t3 c3t3 = CGAL::make_mesh_3<C3t3>(domain, criteria);
  auto& tr = c3t3.triangulation();

  // ---- scale mesh before export ----
  std::cout << "Scaling mesh ...\n";
  const double scale = 1e-4;
  for(auto vit = tr.finite_vertices_begin();
      vit != tr.finite_vertices_end(); ++vit)
  {
    const auto wp = vit->point();      // Weighted_point_3
    const Point p = wp.point();        // bare Point_3

    const Point ps(scale*p.x(), scale*p.y(), scale*p.z());

    // IMPORTANT: weight scales like length^2
    vit->set_point(CGAL::Weighted_point_3<K>(ps, wp.weight() *scale * scale));
  }

  // ---- statistics ----
  std::size_t nb_cells = 0;
  for(auto cit = c3t3.cells_in_complex_begin();
      cit != c3t3.cells_in_complex_end(); ++cit)
    ++nb_cells;

  std::cout << "Number of tetrahedra: " << nb_cells << std::endl;
  std::cout << "h value (scaled): " << h*scale << std::endl;

  // ---- mesh limits ----
  double xmin =  1e300, ymin =  1e300, zmin =  1e300;
  double xmax = -1e300, ymax = -1e300, zmax = -1e300;

  for(auto vit = tr.finite_vertices_begin();
      vit != tr.finite_vertices_end(); ++vit)
  {
    const Point p = vit->point().point(); // Weighted_point -> Point

    xmin = std::min(xmin, p.x());
    ymin = std::min(ymin, p.y());
    zmin = std::min(zmin, p.z());

    xmax = std::max(xmax, p.x());
    ymax = std::max(ymax, p.y());
    zmax = std::max(zmax, p.z());
  }

  std::cout << "Bounding box:\n";
  std::cout << "  x: [" << xmin << ", " << xmax << "]\n";
  std::cout << "  y: [" << ymin << ", " << ymax << "]\n";
  std::cout << "  z: [" << zmin << ", " << zmax << "]\n";

  // ---- output ----
  std::ofstream out("bubble.mesh");
  out.setf(std::ios::scientific);
  out << std::setprecision(17);   // or 20
  c3t3.output_to_medit(out);
  out.close();
  return 0;
}
