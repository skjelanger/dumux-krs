// test_cgal_mesher_with_features.cc
// run as: ./test_cgal_mesher 200000 1.0 80
//
// Adds exact 1D polyline features for the OUTER box edges so CGAL protects them.
// This helps keep sharp outer corners/edges, without forcing tiny facet_distance.
//
// Notes:
// - Uses Mesh_domain_with_polyline_features_3 wrapped around Labeled_mesh_domain_3.
// - Adds the 12 edges of the axis-aligned box [0,Lx]x[0,Ly]x[0,Lz].
// - Keeps your implicit SDF and sizing field unchanged.
//
// Build: link against CGAL (and gmp/mpfr as usual)

#define CGAL_MESH_3_PROTECTION_DEBUG 1
#define CGAL_MESH_3_VERBOSE 1

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Mesh_triangulation_3.h>
#include <CGAL/Mesh_complex_3_in_triangulation_3.h>
#include <CGAL/Mesh_criteria_3.h>
#include <CGAL/Labeled_mesh_domain_3.h>
#include <CGAL/Mesh_domain_with_polyline_features_3.h>
#include <CGAL/make_mesh_3.h>
#include <CGAL/IO/File_medit.h>
#include <CGAL/Mesh_constant_domain_field_3.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <list>
#include <sstream>
#include <string>
#include <vector>

using namespace CGAL::parameters;

// Concurrency
#ifdef CGAL_CONCURRENT_MESH_3
using Concurrency_tag = CGAL::Parallel_tag;
#else
using Concurrency_tag = CGAL::Sequential_tag;
#endif

using K     = CGAL::Exact_predicates_inexact_constructions_kernel;
using Point = K::Point_3;

// -------------------- SDF helpers (Inigo-style) --------------------
struct Vec3 { double x, y, z; };

static inline Vec3 max3(const Vec3& a, double b) {
  return { std::max(a.x, b), std::max(a.y, b), std::max(a.z, b) };
}
static inline double maxcomp(const Vec3& v) {
  return std::max(v.x, std::max(v.y, v.z));
}
static inline double length3(const Vec3& v) {
  return std::sqrt(v.x*v.x + v.y*v.y + v.z*v.z);
}

static inline double sdSphere(const Vec3& p, double r) {
  return length3(p) - r;
}

// Box SDF centered at origin, b = half extents
static inline double sdBox(const Vec3& p, const Vec3& b) {
  Vec3 q{ std::abs(p.x) - b.x, std::abs(p.y) - b.y, std::abs(p.z) - b.z };
  Vec3 q0 = max3(q, 0.0);
  return length3(q0) + std::min(maxcomp(q), 0.0);
}

static inline double opSmoothUnion(double d1, double d2, double k) {
  k *= 4.0;
  double h = std::max(k - std::abs(d1 - d2), 0.0);
  return std::min(d1, d2) - (h*h) * 0.25 / k;
}
static inline double opSmoothIntersection(double d1, double d2, double k) {
  return -opSmoothUnion(-d1, -d2, k);
}

// Subtraction A - B: max(dA, -dB)
static inline double opSubtraction(double dA, double dB) {
  return std::max(dA, -dB);
}

// -------------------- Parameters --------------------
struct Params {
  // Geometry (meters)
  double sphereR   = 60e-6;   // cavity sphere radius
  double t_wall    = 1e-6;    // minimum wall thickness
  double smooth_k  = t_wall * 0.5;  // smoothing length

  Vec3 bOuter      = {50e-6, 50e-6, 100e-6}; // outer box half-extents (centered)

  // Target mesh count -> characteristic h
  std::size_t Ntarget = 200000;
  double C            = 1.0;

  // Domain size (meters)
  double Lx = 100e-6, Ly = 100e-6, Lz = 200e-6;

  // Criteria
  double radius_edge_ratio = 3.0;

  // Important: keep facet_distance not too small (else it can be slow)
  // You can keep this as absolute, or scale it with h (see below).
  double facet_dist_abs = 1e-8;
};

static inline std::string quality_from_N(std::size_t N)
{
  if (N == 350000) return "finedice";
  if (N == 200000) return "normaldice";
  if (N == 50000)  return "coarsedice";
  if (N == 20000)  return "supercoarsedice";
  return "test";
}

// -------------------- Scene as functor (captures Params) --------------------
struct Scene_function {
  Params params;

  using result_type = K::FT;

  result_type operator()(const Point& Pworld) const {
    // Shift world -> local coordinates centered at (Lx/2, Ly/2, Lz/2)
    const Vec3 c{ params.Lx*0.5, params.Ly*0.5, params.Lz*0.5 };
    Vec3 p{ Pworld.x() - c.x, Pworld.y() - c.y, Pworld.z() - c.z };

    const double dSphere   = sdSphere(p, params.sphereR);
    const double dOuterBox = sdBox(p, params.bOuter);

    Vec3 bCarve{ params.bOuter.x - params.t_wall,
                 params.bOuter.y - params.t_wall,
                 params.bOuter.z - params.t_wall };

    const double dCarveBox  = sdBox(p, bCarve);
    const double dIntersect = opSmoothIntersection(dSphere, dCarveBox, params.smooth_k);

    // Domain is "outer box minus (sphere intersect carve box)"
    return opSubtraction(dOuterBox, dIntersect);
  }
};

// -------------------- Utilities --------------------
static inline double volume_estimate(const Params& p) {
  // Rough estimate: outer box volume minus sphere volume
  const double Vbox = p.Lx * p.Ly * p.Lz;
  const double Vsph = (4.0/3.0) * M_PI * p.sphereR*p.sphereR*p.sphereR;
  return Vbox - Vsph;
}

static inline double compute_h(const Params& p) {
  const double V = volume_estimate(p);
  return std::cbrt(p.C * V / static_cast<double>(p.Ntarget));
}

struct BubbleSizingField
{
  Params params;
  double h_far;   // coarse size away from bubble
  double h_near;  // fine size near bubble
  double band;    // transition thickness (meters)

  using FT      = K::FT;
  using Point_3 = Point;

  // IMPORTANT: Index must match the domain Index type
  using Index   = CGAL::Labeled_mesh_domain_3<K>::Index;

  FT operator()(const Point_3& Pworld, int /*dimension*/, const Index& /*index*/) const
  {
    const Vec3 c{ params.Lx*0.5, params.Ly*0.5, params.Lz*0.5 };
    Vec3 p{ Pworld.x() - c.x, Pworld.y() - c.y, Pworld.z() - c.z };

    const double d = std::abs(sdSphere(p, params.sphereR));
    const double t = std::clamp(d / band, 0.0, 1.0);
    return h_near + (h_far - h_near) * t;
  }
};

// -------------------- Add polyline features: 12 box edges --------------------
static inline void add_box_edge_features(auto& domain, const Params& p)
{
  using Polyline_3 = std::vector<Point>;
  using Polylines  = std::list<Polyline_3>;

  const double x0 = 0.0,  x1 = p.Lx;
  const double y0 = 0.0,  y1 = p.Ly;
  const double z0 = 0.0,  z1 = p.Lz;

  const Point A(x0,y0,z0), B(x1,y0,z0), C(x1,y1,z0), D(x0,y1,z0);
  const Point E(x0,y0,z1), F(x1,y0,z1), G(x1,y1,z1), H(x0,y1,z1);

  Polylines polylines;

  // bottom rectangle (z=z0)
  polylines.push_back(Polyline_3({A,B}));
  polylines.push_back(Polyline_3({B,C}));
  polylines.push_back(Polyline_3({C,D}));
  polylines.push_back(Polyline_3({D,A}));

  // top rectangle (z=z1)
  polylines.push_back(Polyline_3({E,F}));
  polylines.push_back(Polyline_3({F,G}));
  polylines.push_back(Polyline_3({G,H}));
  polylines.push_back(Polyline_3({H,E}));

  // vertical edges
  polylines.push_back(Polyline_3({A,E}));
  polylines.push_back(Polyline_3({B,F}));
  polylines.push_back(Polyline_3({C,G}));
  polylines.push_back(Polyline_3({D,H}));

  domain.add_features(polylines.begin(), polylines.end());
}

// Run using: ./test_cgal_mesher [Ntarget] [C] [sphere_radius_um]
int main(int argc, char** argv)
{
  Params p;

  if (argc > 1) p.Ntarget = std::stoull(argv[1]);
  if (argc > 2) p.C       = std::stod(argv[2]);
  if (argc > 3) p.sphereR = std::stod(argv[3]) * 1e-6; // µm -> m

  // Safety: ensure smoothing smaller than wall thickness (outer-inner)
  if (p.smooth_k >= p.t_wall) {
    std::cerr << "Warning: smooth_k (" << p.smooth_k
              << ") >= t_wall (" << p.t_wall
              << "). Consider reducing smooth_k.\n";
  }

  Scene_function scene{p};

  // Bounding sphere for implicit domain MUST be inside the domain: f(center)<0
  const Point bb_center(0.5e-6, 0.5*p.Ly, 0.5*p.Lz);
  const double Rbb = std::sqrt(p.Lx*p.Lx + (p.Ly/2)*(p.Ly/2) + (p.Lz/2)*(p.Lz/2)) + 2e-6;
  const double f_center = scene(bb_center);
  std::cerr << "scene(bb_center) = " << f_center << "\n";
  if (f_center >= 0.0) {
    std::cerr << "ERROR: bounding sphere center not inside domain (needs f(center) < 0).\n";
    return 1;
  }

  const double h = compute_h(p);
  BubbleSizingField size_field{ p, /*h_far=*/h, /*h_near=*/0.25*h, /*band=*/5.0*h };

  // --- Domain type with polyline features wrapper ---
  using Base_domain = CGAL::Labeled_mesh_domain_3<K>;
  using Mesh_domain = CGAL::Mesh_domain_with_polyline_features_3<Base_domain>;

  Mesh_domain domain = Mesh_domain::create_implicit_mesh_domain(
      scene,
      K::Sphere_3(bb_center, Rbb * Rbb)
  );

  // Add exact outer-box edges as features (protect sharp edges/corners)
  add_box_edge_features(domain, p);

  // Triangulation / complex
  using Tr   = CGAL::Mesh_triangulation_3<Mesh_domain, CGAL::Default, Concurrency_tag>::type;
  using C3t3 = CGAL::Mesh_complex_3_in_triangulation_3<Tr>;

  // Criteria
  using Mesh_criteria  = CGAL::Mesh_criteria_3<Tr>;
  using Facet_criteria = Mesh_criteria::Facet_criteria;
  using Cell_criteria  = Mesh_criteria::Cell_criteria;

  // Domain Index type comes from the WRAPPED domain
  using Index = Mesh_domain::Index;

  // facet_distance: keep it moderate for speed; you can scale with h
  CGAL::Mesh_constant_domain_field_3<K, Index> dist_field(p.facet_dist_abs);

  // Also provide an edge_size criterion so features are actually sampled
  CGAL::Mesh_constant_domain_field_3<K, Index> edge_field(p.facet_dist_abs);

  std::cerr << "Ntarget=" << p.Ntarget << "  C=" << p.C << "  h~" << h << " m\n";
  std::cerr << "sphereR=" << p.sphereR << " m (" << (p.sphereR*1e6) << " µm)\n";
  std::cerr << "facet_dist=" << p.facet_dist_abs << " m\n";

  // Facets: angle, size field, distance field
  Facet_criteria facet_criteria(
      30,         // facet_angle
      size_field, // facet_size
      dist_field  // facet_distance
  );

  // Cells: radius-edge ratio, sizing field
  Cell_criteria cell_criteria(
      p.radius_edge_ratio,
      size_field
  );

  // Full criteria. IMPORTANT: include edge_size to preserve polyline features
  Mesh_criteria criteria(
      facet_angle = 30,
      facet_size = size_field,
      facet_distance = dist_field,
      cell_radius_edge_ratio = p.radius_edge_ratio,
      cell_size = size_field,
      edge_size = edge_field
  );

  // Mesh generation (keep your no_exude/no_perturb if you prefer)
  C3t3 c3t3 = CGAL::make_mesh_3<C3t3>(
      domain, criteria,
      CGAL::parameters::features(),   // <-- important for polyline features
      CGAL::parameters::no_exude(),
      CGAL::parameters::no_perturb()
  );

  std::size_t nb_cells    = c3t3.number_of_cells();
  std::size_t nb_vertices = c3t3.triangulation().number_of_vertices();

  std::cerr << "CGAL mesh statistics:\n";
  std::cerr << "  vertices   = " << nb_vertices << "\n";
  std::cerr << "  tetrahedra = " << nb_cells << "\n";
  std::cerr << "  Nactual/Ntarget = " << (static_cast<double>(nb_cells) / static_cast<double>(p.Ntarget)) << "\n";

  // Output filename: normaldice_R40.mesh etc.
  const double R_um = p.sphereR * 1e6;
  const std::string quality = quality_from_N(p.Ntarget);

  std::ostringstream name;
  name << quality << "_R" << std::llround(R_um) << ".mesh";

  const std::string out_name = name.str();
  std::ofstream medit_file(out_name);
  c3t3.output_to_medit(medit_file);
  std::cerr << "Wrote " << out_name << "\n";

  return 0;
}