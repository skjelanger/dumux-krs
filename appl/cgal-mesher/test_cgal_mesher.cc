// test_cgal_mesher.cc
// run as: ./test_cgal_mesher 200000 1.0 80

#define CGAL_MESH_3_PROTECTION_DEBUG 1
#define CGAL_MESH_3_VERBOSE 1

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Mesh_triangulation_3.h>
#include <CGAL/Mesh_complex_3_in_triangulation_3.h>
#include <CGAL/Mesh_criteria_3.h>
#include <CGAL/Labeled_mesh_domain_3.h>
#include <CGAL/make_mesh_3.h>
#include <CGAL/IO/File_medit.h>
#include <CGAL/Mesh_constant_domain_field_3.h>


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
  double t_wall = 1e-6; // minimum wall thickness
  double smooth_k = t_wall * 0.5;    // smoothing length

  Vec3 bOuter     = {50e-6, 50e-6, 100e-6}; // outer box half-extents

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
  if (N == 20000) return "supercoarsedice";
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

    const double dCarveBox = sdBox(p, bCarve);
    const double dIntersect = opSmoothIntersection(dSphere, dCarveBox, params.smooth_k);

    return opSubtraction(dOuterBox, dIntersect);
  }
};

// -------------------- Utilities --------------------
static inline double volume_estimate(const Params& p) {
  // Rough estimate: outer box volume minus full sphere volume
  // (Good enough to set an initial h; tune C if needed.)
  const double len = (p.Lx/2) - p.t_wall;
  const double Vbox = p.Lx * p.Ly * p.Lz;
  const double Vsph = (4.0/3.0) * M_PI * p.sphereR*p.sphereR*p.sphereR;
  const double hcap = std::max((p.sphereR - len), 0.0); // height of spherical cap overshooting box on each side.
  const double Vsub = std::min(4 * hcap * hcap * (3.14/3.0)* (3*p.sphereR - hcap), len*len*len); // volume of spherical caps (approx).
  return Vbox - (Vsph - Vsub);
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
    // world -> local (bubble centered at (Lx/2, Ly/2, Lz/2))
    const Vec3 c{ params.Lx*0.5, params.Ly*0.5, params.Lz*0.5 };
    Vec3 p{ Pworld.x() - c.x, Pworld.y() - c.y, Pworld.z() - c.z };

    // distance to bubble surface
    const double d = std::abs(sdSphere(p, params.sphereR)); // 0 on bubble surface

    // Smooth ramp from h_near to h_far over 'band'
    const double t = std::clamp(d / band, 0.0, 1.0);
    return h_near + (h_far - h_near) * t;
  }
};

#include <type_traits>
#include <utility>

// Detect if P has .point() and .weight()  (i.e. is a Weighted_point_3)
template<class P, class = void>
struct is_weighted_point : std::false_type {};

template<class P>
struct is_weighted_point<P, std::void_t<
    decltype(std::declval<P>().point()),
    decltype(std::declval<P>().weight())
>> : std::true_type {};

template<class P>
static inline auto to_bare_point(const P& p)
{
    if constexpr (is_weighted_point<P>::value) return p.point(); // Weighted_point_3 -> Point_3
    else                                       return p;         // Point_3 stays
}

template<class P, class BarePoint>
static inline P make_same_point_type(const P& oldp, const BarePoint& newBare)
{
    if constexpr (is_weighted_point<P>::value) {
        return P(newBare, oldp.weight()); // keep weight
    } else {
        return newBare;
    }
}

template<class Tr>
static void shift_and_clamp_to_box(Tr& tr, const Params& p)
{
    double xmin=1e100, ymin=1e100, zmin=1e100;
    double xmax=-1e100, ymax=-1e100, zmax=-1e100;

    for (auto vit = tr.finite_vertices_begin(); vit != tr.finite_vertices_end(); ++vit) {
        const auto& Pold = vit->point();
        const auto Pbare = to_bare_point(Pold);

        const double x = CGAL::to_double(Pbare.x());
        const double y = CGAL::to_double(Pbare.y());
        const double z = CGAL::to_double(Pbare.z());

        xmin = std::min(xmin, x); ymin = std::min(ymin, y); zmin = std::min(zmin, z);
        xmax = std::max(xmax, x); ymax = std::max(ymax, y); zmax = std::max(zmax, z);
    }

    const double dx = -xmin, dy = -ymin, dz = -zmin;

    auto clamp_eps = [](double v, double lo, double hi, double eps) {
        if (v < lo && v > lo - eps) return lo;
        if (v > hi && v < hi + eps) return hi;
        return v;
    };

    const double eps = 1e-9; // 1 nm; tune to your solver tolerance

    for (auto vit = tr.finite_vertices_begin(); vit != tr.finite_vertices_end(); ++vit) {
        const auto& Pold = vit->point();
        const auto Pbare_old = to_bare_point(Pold);

        double x = CGAL::to_double(Pbare_old.x()) + dx;
        double y = CGAL::to_double(Pbare_old.y()) + dy;
        double z = CGAL::to_double(Pbare_old.z()) + dz;

        // only clamp tiny numerical overshoot
        x = clamp_eps(x, 0.0, p.Lx, eps);
        y = clamp_eps(y, 0.0, p.Ly, eps);
        z = clamp_eps(z, 0.0, p.Lz, eps);

        // Rebuild point of the SAME TYPE as vit->point()
        using BarePoint = std::decay_t<decltype(Pbare_old)>;
        BarePoint Pbare_new(x, y, z);
        auto Pnew = make_same_point_type(Pold, Pbare_new);

        vit->set_point(Pnew);
    }
}

// Run using:  ./test_cgal_mesher [Ntarget] [C] [sphere_radius_um]
int main(int argc, char** argv)
{
  Params p;

  if (argc > 1) p.Ntarget = std::stoull(argv[1]);
  if (argc > 2) p.C       = std::stod(argv[2]);
  if (argc > 3) p.sphereR = std::stod(argv[3]) * 1e-6; // µm -> m

  // Safety: ensure smoothing smaller than wall thickness (outer-inner in x/y)
  if (p.smooth_k >= p.t_wall) {
    std::cerr << "Warning: smooth_k (" << p.smooth_k
              << ") >= t_wall (" << p.t_wall
              << "). Consider reducing smooth_k.\n";
  }

  // Bounding sphere center must be INSIDE domain (f(center) < 0).
  const Point center(0.5*p.t_wall, 0.5*p.t_wall, 0.5*p.Lz);  // world coords, near (0,0,0)
  Scene_function scene{p};
  const double Rbb = std::sqrt( (p.Lx)*(p.Lx) + (p.Ly)*(p.Ly) + (0.5*p.Lz)*(0.5*p.Lz) ) + 2.0*p.t_wall;

  const double f_center = scene(center);
  std::cerr << "scene(center) = " << f_center << "\n";
  if (f_center >= 0.0) {
    std::cerr << "ERROR: bounding sphere center is not inside the domain (needs f(center) < 0).\n"
              << "Pick a different center point that lies in the solid.\n";
    return 1;
  }

  const double h = compute_h(p);
  BubbleSizingField size_field{ p, /*h_far=*/h, /*h_near=*/0.25*h, /*band=*/5.0*h };

  // Keep approximation distance constant (or also make it a field if you want)
  using Mesh_domain = CGAL::Labeled_mesh_domain_3<K>;
  using Index = Mesh_domain::Index;
  const double facet_dist = std::min(p.facet_dist_factor * h, 0.5 * p.t_wall); // 50% of wall thickness
  CGAL::Mesh_constant_domain_field_3<K, Index> dist_field(facet_dist);

  std::cerr << "Ntarget=" << p.Ntarget << "  C=" << p.C << "  h~" << h << " m\n";
  std::cerr << "sphereR=" << p.sphereR << " m (" << (p.sphereR*1e6) << " µm)\n";

  Mesh_domain domain = Mesh_domain::create_implicit_mesh_domain(
      scene,
      K::Sphere_3(center, Rbb * Rbb)
  );

  using Tr   = CGAL::Mesh_triangulation_3<Mesh_domain, CGAL::Default, Concurrency_tag>::type;
  using C3t3 = CGAL::Mesh_complex_3_in_triangulation_3<Tr>;

  using Mesh_criteria  = CGAL::Mesh_criteria_3<Tr>;
  using Facet_criteria = Mesh_criteria::Facet_criteria;
  using Cell_criteria  = Mesh_criteria::Cell_criteria;

  Facet_criteria facet_criteria(
      30,
      size_field,
      dist_field
  );

  // Cells: radius-edge ratio, sizing field
  Cell_criteria cell_criteria(
      p.radius_edge_ratio,
      size_field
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

  // shift and clamp
  shift_and_clamp_to_box(c3t3.triangulation(), p);

  // Build a nice filename: dice_r80_N200000_C1.00.mesh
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
