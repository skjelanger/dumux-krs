// SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
// SPDX-License-Identifier: GPL-3.0-or-later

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
#include <unordered_set>
#include <CGAL/Polygon_mesh_processing/connected_components.h>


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
  if (argc < 6) {
    std::cerr << "Usage: " << argv[0]
              << " <target_tets_or_h> <bubble_radius> <bubble_off> <throat_radius> <throat_length> [--h <mesh_size>]\n";
    return 1;
  }

  bool use_explicit_h = false;
  double explicit_h = 0.0;
  std::size_t target_tets = 0;

  try {
    target_tets = static_cast<std::size_t>(std::stoull(argv[1]));
  } catch (const std::exception&) {
    // fallback: interpret first arg as h if it is numeric but not an integer count
    target_tets = 0;
  }

  const double R = std::stod(argv[2]); // bubble radius (pre-rescale units)
  const std::string off_path = argv[3];
  const double throat_radius = std::stod(argv[4]);
  const double throat_length = std::stod(argv[5]);

  for (int i = 6; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--h" && i + 1 < argc) {
      explicit_h = std::stod(argv[++i]);
      use_explicit_h = true;
    } else {
      std::cerr << "ERROR: unknown argument '" << arg << "'\n";
      return 1;
    }
  }

  // ---------- Geometry parameters ----------
  const double height = throat_length/100.0; // µm -> internal units

  // Inner box is [0,width-1] and outer is [0,width]
  //const double eps = 1e-2;     // 1 µm in internal units
  const double width = throat_radius/100.0; // µm -> internal units
  //const double width_outer = width + eps;

  if (width <= 0.0) {
    std::cerr << "ERROR: width must be positive.\n";
    return 1;
  }

  // ---------- Volume estimate (rough) ----------
  const double V_inner = width * width * height; // if reverting, then this should be outer width.
  const double V_bubble = (1.0/3.0) * 3.141592 * R*R*R;

  // Volume is outer_box - bubble.
  const double C = 0.032; // chosen by trial and error
  double h = 0.0;
  if (use_explicit_h) {
    h = explicit_h;
  } else {
    h = std::cbrt((V_inner - V_bubble) / (C * static_cast<double>(target_tets)));
  }

  std::cout << "Pre-mesh estimate:\n";
  std::cout << "  target_tets   = " << target_tets << "\n";
  std::cout << "  R             = " << R << "\n";
  std::cout << "  width(inner)  = " << width << "\n";
  //std::cout << "  width(outer)  = " << width_outer << "\n";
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

  // abort on self-intersections
  {
    std::vector<std::pair<Mesh::Face_index, Mesh::Face_index>> inters;
    PMP::self_intersections(bubble, std::back_inserter(inters));
    if (!inters.empty())
    {
        std::cerr << "ERROR: bubble has " << inters.size() << " self-intersections.\n";
        return 3;
    }
  }

  // ---------- Build inner and outer boxes ----------
  Mesh inner_box = make_box(width, height);
  //Mesh outer_box = make_box(width_outer, height);

  // ---------- Step 2: intersection(inner_box, bubble) ----------
  // Mesh solid; // = inner_box ∪ bubble
  // {
  //   bool ok_intersection = PMP::corefine_and_compute_intersection(inner_box, bubble, solid);
  //   if(!ok_intersection || CGAL::is_empty(solid)) {
  //     std::cerr << "ERROR: corefine_and_compute_intersection(inner_box, bubble) failed\n";
  //     return 2;
  //   }
  //   if(!CGAL::is_closed(solid)) {
  //     std::cerr << "ERROR: intersection result is not closed\n";
  //     return 2;
  //   }
  //   if(!CGAL::is_triangle_mesh(solid)) PMP::triangulate_faces(solid);
  //   clean(solid);

  //   std::vector<std::pair<Mesh::Face_index, Mesh::Face_index>> inters;
  //   PMP::self_intersections(solid, std::back_inserter(inters));
  //   if(!inters.empty()) {
  //     std::cerr << "ERROR: intersection solid has " << inters.size() << " self-intersections\n";
  //     return 3;
  //   }
  // }

  // ---------- Step 3: fluid = outer_box - solid ----------
  Mesh fluid;
  {
    bool ok_diff = PMP::corefine_and_compute_difference(inner_box, bubble, fluid);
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

  // remesh the bubble surface (must be done to avoid some weird faces in the middle)
  // auto on_plane = [&](double v, double a, double tol) {
  //   return std::abs(v - a) <= tol;
  // };

  // auto face_is_on_wall = [&](Mesh::Face_index f) {
  //   const double tol = 1e-3;     // Tolerance
  //   bool on_x0=true, on_x1=true, on_y0=true, on_y1=true, on_z0=true, on_z1=true;

  //   for (auto v : vertices_around_face(halfedge(f, fluid), fluid)) {
  //     const Point p = fluid.point(v);
  //     on_x0 &= on_plane(p.x(), 0.0,        tol);
  //     on_x1 &= on_plane(p.x(), width,tol); // if reverting, then this should be outer width.
  //     on_y0 &= on_plane(p.y(), 0.0,        tol);
  //     on_y1 &= on_plane(p.y(), width,tol); // if reverting, then this should be outer width.
  //     on_z0 &= on_plane(p.z(), -height/2,  tol);
  //     on_z1 &= on_plane(p.z(),  height/2,  tol);
  //   }

  //   return (on_x0 || on_x1 || on_y0 || on_y1 || on_z0 || on_z1);
  // };

  // std::vector<Mesh::Face_index> bubble_faces;
  // bubble_faces.reserve(num_faces(fluid));

  // for (auto f : faces(fluid)) {
  //   if (!face_is_on_wall(f))
  //     bubble_faces.push_back(f);
  // }

  // // Make a face set for O(1) membership tests
  // std::unordered_set<Mesh::Face_index> bubble_set;
  // bubble_set.reserve(bubble_faces.size()*2);
  // for (auto f : bubble_faces) bubble_set.insert(f);

  // // Add a boolean edge property for constraints
  // auto ecm = fluid.add_property_map<Mesh::Edge_index, bool>("e:is_constrained", false).first;

  // for (auto e : edges(fluid)) {
  //   auto h = halfedge(e, fluid);
  //   auto f1 = face(h, fluid);
  //   auto f2 = face(opposite(h, fluid), fluid);

  //   // ignore border edges (shouldn’t happen if closed, but be safe)
  //   if (f1 == Mesh::null_face() || f2 == Mesh::null_face()) continue;

  //   const bool b1 = bubble_set.count(f1) != 0;
  //   const bool b2 = bubble_set.count(f2) != 0;

  //   // seam edge = exactly one side bubble, one side wall
  //   if (b1 != b2) {
  //     ecm[e] = true;
  //   }
  // }

  // PMP::isotropic_remeshing( bubble_faces, 0.8*h, fluid,
  //   params::number_of_iterations(2)
  //         .protect_constraints(true)
  //         .edge_is_constrained_map(ecm)
  // );

  // // cleanup the mesh and check orientation and intersections.
  // clean(fluid);

  // std::vector<std::pair<Mesh::Face_index, Mesh::Face_index>> inters;
  // PMP::self_intersections(fluid, std::back_inserter(inters));
  // if(!inters.empty()) {
  //   std::cerr << "ERROR: fluid has " << inters.size()
  //             << " self-intersections AFTER remesh\n";
  //   return 99;
  // }

  // if(!PMP::does_bound_a_volume(fluid)) {
  //   std::cerr << "ERROR: fluid does NOT bound a volume\n";
  //   return 11;
  // }
  
  // ---------- Meshing ----------
  using Domain   = CGAL::Polyhedral_mesh_domain_with_features_3<K, Mesh>;
  Domain domain(fluid);

  domain.detect_features(80.0);

  using Tr       = CGAL::Mesh_triangulation_3<Domain>::type;
  using C3t3     = CGAL::Mesh_complex_3_in_triangulation_3<Tr>;
  using Criteria = CGAL::Mesh_criteria_3<Tr>;

  Criteria criteria(
    CGAL::parameters::edge_size = 0.5*h,
    CGAL::parameters::facet_angle = 12,
    CGAL::parameters::facet_size = 0.4*h,
    CGAL::parameters::facet_distance = 2e-4, // 20 nm
    CGAL::parameters::cell_radius_edge_ratio = 4.0,
    CGAL::parameters::cell_size = 0.4*h
  );

  std::cout << "Making mesh ...\n";
  C3t3 c3t3 = CGAL::make_mesh_3<C3t3>(domain, criteria, CGAL::parameters::features());

  // optional quality improvement
  // CGAL::perturb_mesh_3(c3t3, domain, CGAL::parameters::time_limit = 10);
  // CGAL::exude_mesh_3(c3t3, CGAL::parameters::time_limit = 10, CGAL::parameters::sliver_bound = 10);

  auto& tr = c3t3.triangulation();

  // ---- scale mesh before export ----
  std::cout << "Scaling mesh ...\n";
  const double scale = 1e-4; // scaling the entire geometry.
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
