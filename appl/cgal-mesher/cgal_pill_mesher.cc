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
#include <CGAL/boost/graph/generators.h>
#include <CGAL/Polygon_mesh_processing/self_intersections.h>
#include <CGAL/Polygon_mesh_processing/remesh.h>

#include <cmath>
#include <algorithm>
#include <string>
#include <fstream>
#include <iostream>
#include <iomanip>

namespace PMP = CGAL::Polygon_mesh_processing;
namespace params = CGAL::parameters;

using K = CGAL::Exact_predicates_inexact_constructions_kernel;
using Point = K::Point_3;
using Mesh  = CGAL::Surface_mesh<Point>;

static void clean(Mesh& m)
{
  PMP::remove_isolated_vertices(m);
  PMP::remove_degenerate_faces(m);
  PMP::remove_degenerate_edges(m);
  PMP::duplicate_non_manifold_vertices(m);
  if(!CGAL::is_triangle_mesh(m)) PMP::triangulate_faces(m);
  PMP::remove_isolated_vertices(m);
}

static Mesh make_box(double w, double h)
{
  Mesh box;
  CGAL::make_hexahedron(
    Point(0.0, 0.0, -h/2),
    Point(w,   0.0, -h/2),
    Point(w,   w,   -h/2),
    Point(0.0, w,   -h/2),
    Point(0.0, 0.0,  h/2),
    Point(w,   0.0,  h/2),
    Point(w,   w,    h/2),
    Point(0.0, w,    h/2),
    box
  );
  PMP::triangulate_faces(box);
  clean(box);
  return box;
}

int main(int argc, char** argv)
{
  if (argc < 4) {
    std::cerr << "Usage: " << argv[0] << " <target_tets> <bubble_radius> <bubble_off>\n";
    return 1;
  }

  const std::size_t target_tets = static_cast<std::size_t>(std::stoull(argv[1]));
  const double R = std::stod(argv[2]); // bubble radius (pre-rescale units)
  const std::string off_path = argv[3];

  // ---------- Geometry parameters ----------
  const double height = 2.0;

  // Inner box is [0,width] and outer is [0,width+eps]
  const double eps   = 1e-3;
  const double width = 0.5;
  const double width_outer = width + eps;

  // ---------- Volume estimate (rough) ----------
  const double V_outer = width_outer * width_outer * height;
  const double V_bubble = (1.0/3.0) * 3.141592 * R*R*R;

  // Volume is outer_box - bubble.
  const double C = 0.1;
  const double h = std::cbrt((V_outer - V_bubble) / (C * static_cast<double>(target_tets)));

  std::cout << "Pre-mesh estimate:\n";
  std::cout << "  target_tets   = " << target_tets << "\n";
  std::cout << "  R             = " << R << "\n";
  std::cout << "  width(inner)  = " << width << "\n";
  std::cout << "  width(outer)  = " << width_outer << "\n";
  std::cout << "  height        = " << height << "\n";
  std::cout << "  h_guess       = " << h << "\n";

  // ---------- Load bubble ----------
  Mesh bubble;
  if(!PMP::IO::read_polygon_mesh(off_path, bubble) || CGAL::is_empty(bubble)) {
    std::cerr << "ERROR: bubble.off not readable\n";
    return 1;
  }
  if(!CGAL::is_closed(bubble)) {
    std::cerr << "ERROR: bubble.off is not closed\n";
    return 1;
  }
  if(!CGAL::is_triangle_mesh(bubble)) PMP::triangulate_faces(bubble);
  clean(bubble);

  // Optional: abort on self-intersections
  {
    std::vector<std::pair<Mesh::Face_index, Mesh::Face_index>> inters;
    PMP::self_intersections(bubble, std::back_inserter(inters));
    if(!inters.empty()) {
      std::cerr << "WARNING: bubble has " << inters.size() << " self-intersections.\n";
    }
  }

  // ---------- Build inner and outer boxes ----------
  Mesh inner_box = make_box(width,       height);
  Mesh outer_box = make_box(width_outer, height);

  // ---------- Step 2: intersection(inner_box, bubble) ----------
  Mesh solid; // = inner_box ∪ bubble
  {
    // If your CGAL is old and doesn't have params::all_default(), use the 3/4-arg overloads.
    // We don't need constrained edges here.
    bool ok_intersection = PMP::corefine_and_compute_intersection(inner_box, bubble, solid);
    if(!ok_intersection || CGAL::is_empty(solid)) {
      std::cerr << "ERROR: corefine_and_compute_intersection(inner_box, bubble) failed\n";
      return 2;
    }
    if(!CGAL::is_closed(solid)) {
      std::cerr << "ERROR: intersection result is not closed\n";
      return 2;
    }
    if(!CGAL::is_triangle_mesh(solid)) PMP::triangulate_faces(solid);
    clean(solid);

    std::vector<std::pair<Mesh::Face_index, Mesh::Face_index>> inters;
    PMP::self_intersections(solid, std::back_inserter(inters));
    if(!inters.empty()) {
      std::cerr << "ERROR: intersection solid has " << inters.size() << " self-intersections\n";
      return 3;
    }
  }

  // ---------- Step 3: fluid = outer_box - solid ----------
  Mesh fluid;
  {
    bool ok_diff = PMP::corefine_and_compute_difference(outer_box, solid, fluid);
    if(!ok_diff || CGAL::is_empty(fluid)) {
      std::cerr << "ERROR: corefine_and_compute_difference(outer_box, solid) failed\n";
      return 4;
    }
    if(!CGAL::is_closed(fluid)) {
      std::cerr << "ERROR: fluid result is not closed\n";
      return 4;
    }
    if(!CGAL::is_triangle_mesh(fluid)) PMP::triangulate_faces(fluid);
    clean(fluid);

    std::vector<std::pair<Mesh::Face_index, Mesh::Face_index>> inters;
    PMP::self_intersections(fluid, std::back_inserter(inters));
    if(!inters.empty()) {
      std::cerr << "ERROR: fluid has " << inters.size() << " self-intersections\n";
      return 5;
    }
  }

  // remesh fluid surface
  PMP::isotropic_remeshing(faces(fluid), 2*h, fluid,
                          params::number_of_iterations(1)
                                .protect_constraints(false));
  clean(fluid);

  // ---------- Meshing ----------
  using Domain   = CGAL::Polyhedral_mesh_domain_with_features_3<K, Mesh>;
  Domain domain(fluid);

  domain.detect_features(70.0);

  using Tr       = CGAL::Mesh_triangulation_3<Domain>::type;
  using C3t3     = CGAL::Mesh_complex_3_in_triangulation_3<Tr>;
  using Criteria = CGAL::Mesh_criteria_3<Tr>;

  Criteria criteria(
    CGAL::parameters::facet_angle = 25,
    CGAL::parameters::facet_size = h,
    CGAL::parameters::facet_distance = eps,
    CGAL::parameters::cell_radius_edge_ratio = 8.0,
    CGAL::parameters::cell_size = h
  );

  std::cout << "Making mesh ...\n";
  C3t3 c3t3 = CGAL::make_mesh_3<C3t3>(domain, criteria, CGAL::parameters::features());
  auto& tr = c3t3.triangulation();

  // ---- scale mesh before export ----
  std::cout << "Scaling mesh ...\n";
  const double scale = 1e-4;
  for(auto vit = tr.finite_vertices_begin(); vit != tr.finite_vertices_end(); ++vit)
  {
    const auto wp = vit->point(); // Weighted_point_3
    const Point p = wp.point();

    const Point ps(scale*p.x(), scale*p.y(), scale*p.z());
    vit->set_point(CGAL::Weighted_point_3<K>(ps, wp.weight() * scale * scale));
  }

  std::ofstream out("bubble.mesh");
  out.setf(std::ios::scientific);
  out << std::setprecision(17);
  c3t3.output_to_medit(out);
  out.close();

  std::cout << "Done. Wrote bubble.mesh\n";
  return 0;
}
