// test_cgal_mesher.cc
#define CGAL_MESH_3_PROTECTION_DEBUG 1
#define CGAL_MESH_3_VERBOSE 1

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Mesh_triangulation_3.h>
#include <CGAL/Mesh_complex_3_in_triangulation_3.h>
#include <CGAL/Mesh_criteria_3.h>
#include <CGAL/Labeled_mesh_domain_3.h>
#include <CGAL/make_mesh_3.h>
#include <CGAL/IO/File_medit.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <string>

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
  double sphereR  = 60e-6;   // cavity sphere radius
  double smooth_k = 1e-6;    // smoothing length
  Vec3 bInner     = {49e-6, 49e-6, 100e-6}; // inner box half-extents
  Vec3 bOuter     = {50e-6, 50e-6, 100e-6}; // outer box half-extents

  // Bounding sphere
  double Rbb      = 150e-6;

  // Target mesh count -> characteristic h
  std::size_t Ntarget = 200000;
  double C            = 1.0;

  // Domain size for volume estimate (meters)
  double Lx = 100e-6, Ly = 100e-6, Lz = 200e-6;

  // Criteria multipliers
  double facet_size_factor  = 1.0; // facet_size = factor*h
  double facet_dist_factor  = 0.2; // facet_distance = factor*h
  double cell_size_factor   = 1.0; // cell_size = factor*h
  double radius_edge_ratio  = 3.0;
};

static inline std::string quality_from_N(std::size_t N)
{
  if (N == 350000) return "finedice";
  if (N == 200000) return "normaldice";
  if (N == 50000)  return "coarsedice";
  if (N == 20000)return "supercoarsedice";
}

// -------------------- Scene as functor (captures Params) --------------------
struct Scene_function {
  Params params;

  using result_type = K::FT;

  result_type operator()(const Point& P) const {
    Vec3 p{ P.x(), P.y(), P.z() };

    const double dSphere   = sdSphere(p, params.sphereR);
    const double dInnerBox = sdBox(p, params.bInner);
    const double dOuterBox = sdBox(p, params.bOuter);

    const double dIntersect = opSmoothIntersection(dSphere, dInnerBox, params.smooth_k);

    // outer box minus (smooth intersection)
    return opSubtraction(dOuterBox, dIntersect);
  }
};

// -------------------- Utilities --------------------
static inline double volume_estimate(const Params& p) {
  // Rough estimate: outer box volume minus full sphere volume
  // (Good enough to set an initial h; tune C if needed.)
  const double len = (p.Lx/2) - 1e-6;
  const double Vbox = p.Lx * p.Ly * p.Lz;
  const double Vsph = (4.0/3.0) * M_PI * p.sphereR*p.sphereR*p.sphereR;
  const double hcap = std::max((p.sphereR - len), 0.0); // height of spherical cap overshooting box on each side.
  const double Vcap = hcap * hcap * (3.14/2.0)* (3*p.sphereR - hcap); // volume of spherical caps (approx).
  return Vbox - (Vsph - 4*Vcap);
}

static inline double compute_h(const Params& p) {
  const double V = volume_estimate(p);
  return std::cbrt(p.C * V / static_cast<double>(p.Ntarget));
}

// Run using:  ./test_cgal_mesher [Ntarget] [C] [sphere_radius_um]
int main(int argc, char** argv)
{
  Params p;

  if (argc > 1) p.Ntarget = std::stoull(argv[1]);
  if (argc > 2) p.C       = std::stod(argv[2]);
  if (argc > 3) p.sphereR = std::stod(argv[3]) * 1e-6; // µm -> m

  // Safety: ensure smoothing smaller than wall thickness (outer-inner in x/y)
  const double wall_xy = std::min(p.bOuter.x - p.bInner.x, p.bOuter.y - p.bInner.y);
  if (p.smooth_k >= wall_xy) {
    std::cerr << "Warning: smooth_k (" << p.smooth_k
              << ") >= wall thickness (" << wall_xy
              << "). Consider reducing smooth_k.\n";
  }

  // Bounding sphere center must be INSIDE domain (f(center) < 0).
  // For this geometry, origin is in the cavity, so pick a point in the solid wall.
  // x = 49µm is inside outer box and outside inner box, hence in solid.
  const Point center(49.2e-6, 0.0, 0.0);

  Scene_function scene{p};

  const double f_center = scene(center);
  std::cerr << "scene(center) = " << f_center << "\n";
  if (f_center >= 0.0) {
    std::cerr << "ERROR: bounding sphere center is not inside the domain (needs f(center) < 0).\n"
              << "Pick a different center point that lies in the solid.\n";
    return 1;
  }

  const double h = compute_h(p);
  std::cerr << "Ntarget=" << p.Ntarget << "  C=" << p.C << "  h~" << h << " m\n";
  std::cerr << "sphereR=" << p.sphereR << " m (" << (p.sphereR*1e6) << " µm)\n";

  using Mesh_domain = CGAL::Labeled_mesh_domain_3<K>;
  Mesh_domain domain = Mesh_domain::create_implicit_mesh_domain(
      scene,
      K::Sphere_3(center, p.Rbb * p.Rbb)
  );

  using Tr   = CGAL::Mesh_triangulation_3<Mesh_domain, CGAL::Default, Concurrency_tag>::type;
  using C3t3 = CGAL::Mesh_complex_3_in_triangulation_3<Tr>;

  using Mesh_criteria  = CGAL::Mesh_criteria_3<Tr>;
  using Facet_criteria = Mesh_criteria::Facet_criteria;
  using Cell_criteria  = Mesh_criteria::Cell_criteria;

  Facet_criteria facet_criteria(
      30,
      p.facet_size_factor * h,
      p.facet_dist_factor * h
  );
  Cell_criteria cell_criteria(
      p.radius_edge_ratio,
      p.cell_size_factor * h
  );
  Mesh_criteria criteria(facet_criteria, cell_criteria);

  C3t3 c3t3 = CGAL::make_mesh_3<C3t3>(
      domain, criteria,
      CGAL::parameters::no_exude(),
      CGAL::parameters::no_perturb()
  );

  std::size_t nb_cells    = c3t3.number_of_cells();
  std::size_t nb_vertices = c3t3.triangulation().number_of_vertices();

  std::cerr << "CGAL mesh statistics:\n";
  std::cerr << "  vertices   = " << nb_vertices << "\n";
  std::cerr << "  tetrahedra = " << nb_cells << "\n";
  std::cerr << "  Nactual/Ntarget = " << (static_cast<double>(nb_cells) / static_cast<double>(p.Ntarget)) << "\n";

  // Build a nice filename: dice_r80_N200000_C1.00.mesh
  const double R_um = p.sphereR * 1e6;
  const double R_um = p.sphereR * 1e6;
  const std::string quality = quality_from_N(p.Ntarget);

  // e.g. normaldice_R40.mesh
  std::ostringstream name;
  name << quality
      << "_R" << std::llround(R_um)
      << ".mesh";

  const std::string out_name = name.str();

  std::ofstream medit_file(out_name);
  c3t3.output_to_medit(medit_file);
  std::cerr << "Wrote " << out_name << "\n";

  return 0;
}
