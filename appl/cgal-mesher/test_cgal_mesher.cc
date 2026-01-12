#define CGAL_MESH_3_PROTECTION_DEBUG 1
#define CGAL_MESH_3_VERBOSE 1

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Mesh_triangulation_3.h>
#include <CGAL/Mesh_complex_3_in_triangulation_3.h>
#include <CGAL/Mesh_criteria_3.h>
#include <CGAL/Implicit_to_labeling_function_wrapper.h>
#include <CGAL/Labeled_mesh_domain_3.h>
#include <CGAL/make_mesh_3.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <fstream>

// IO
#include <CGAL/IO/File_medit.h>
using namespace CGAL::parameters;
#ifdef CGAL_CONCURRENT_MESH_3
typedef CGAL::Parallel_tag Concurrency_tag;
#else
typedef CGAL::Sequential_tag Concurrency_tag;
#endif

// Domain
typedef CGAL::Exact_predicates_inexact_constructions_kernel K;


template <typename FT, typename P>
class FT_to_point_function_wrapper
: public CGAL::cpp98::unary_function<P, FT>
{
    using F = std::function<FT(const P&)>;
    F function_;
public:
    using Point = P;
    FT_to_point_function_wrapper(F f) : function_(f) {}
    FT operator()(const Point& p) const { return function_(p); }
};

typedef K::Point_3 Point;
typedef FT_to_point_function_wrapper<K::FT, K::Point_3> Function;
typedef CGAL::Implicit_multi_domain_to_labeling_function_wrapper<Function>
                                                        Function_wrapper;
typedef Function_wrapper::Function_vector Function_vector;
typedef CGAL::Labeled_mesh_domain_3<K> Mesh_domain;
// Triangulation
typedef CGAL::Mesh_triangulation_3<Mesh_domain,CGAL::Default,Concurrency_tag>::type Tr;
typedef CGAL::Mesh_complex_3_in_triangulation_3<Tr> C3t3;
// Mesh Criteria
typedef CGAL::Mesh_criteria_3<Tr> Mesh_criteria;
typedef Mesh_criteria::Facet_criteria    Facet_criteria;
typedef Mesh_criteria::Cell_criteria     Cell_criteria;

struct Vec3 { double x,y,z; };

static inline Vec3 abs3(const Vec3& p){ return {std::abs(p.x), std::abs(p.y), std::abs(p.z)}; }
static inline Vec3 max3(const Vec3& a, double b){ return {std::max(a.x,b), std::max(a.y,b), std::max(a.z,b)}; }
static inline double maxcomp(const Vec3& v){ return std::max(v.x, std::max(v.y, v.z)); }
static inline double length3(const Vec3& v){ return std::sqrt(v.x*v.x + v.y*v.y + v.z*v.z); }

// Inigo: sdSphere(p, s) = length(p) - s
static inline double sdSphere(const Vec3& p, double r)
{
  return length3(p) - r;
}

// Inigo: sdBox(p, b) where b is half-size (extents)
static inline double sdBox(const Vec3& p, const Vec3& b)
{
  Vec3 q = { std::abs(p.x) - b.x, std::abs(p.y) - b.y, std::abs(p.z) - b.z };
  Vec3 q0 = max3(q, 0.0);
  return length3(q0) + std::min(maxcomp(q), 0.0);
}

// Inigo: smooth union (bound) with k in distance units
static inline double opSmoothUnion(double d1, double d2, double k)
{
  k *= 4.0;
  double h = std::max(k - std::abs(d1 - d2), 0.0);
  return std::min(d1, d2) - (h*h) * 0.25 / k;
}

// Inigo: smooth intersections (bound) with k in distance units
static inline double opSmoothIntersection(double d1, double d2, double k)
{
  return -opSmoothUnion(-d1, -d2, k);
}

// Subtraction A - B for SDFs: max(dA, -dB)
static inline double opSubtraction(double dA, double dB)
{
  return std::max(dA, -dB);
}

// geometry function
double scene_sdf(const Point& P)
{
  Vec3 p{ P.x(), P.y(), P.z() };

  // primitives
  const double sphereR = 60.0e-6; // bubble radius
  const Vec3 bInner{48.0e-6, 48.0e-6, 100.0e-6}; // 98x98x200
  const Vec3 bOuter{50.0e-6, 50.0e-6, 100.0e-6}; // 100x100x200

  // centre of sphere
  Vec3 ps = {p.x, p.y, p.z};
  double dSphere = sdSphere(ps, sphereR);
  double dInnerBox = sdBox(p, bInner);

  // smooth intersection of sphere + inner box
  const double k = 1.0e-6; // smoothing distance
  return opSmoothIntersection(dSphere, dInnerBox, k);

  // outer box minus that union
  //double dOuter = sdBox(p, bOuter);
  //return opSubtraction(dOuter, opSmoothIntersection);
}

int main()
{
  Function f([&](const Point& p){
    const double d = scene_sdf(p);
    return (d < 0.0) ? 1.0 : -1.0; // inside = +1, outside = -1
  });

  Function_vector v;
  v.push_back(f);

  // Bounding sphere must contain the whole object.
  // Your outer box fits in radius sqrt(50^2+50^2+100^2) ≈ 122.5, so pick e.g. 150.
  Mesh_domain domain(Function_wrapper(v), K::Sphere_3(CGAL::ORIGIN, 150.0e-6*150.0e-6), 1e-7);

  Facet_criteria facet_criteria(30, 2.0e-6, 0.2e-6); // angle, size, approximation
  Cell_criteria cell_criteria(3.0, 2.0e-6); // radius-edge ratio, size
  Mesh_criteria criteria(facet_criteria, cell_criteria);

  // mesh generation
  C3t3 c3t3 = CGAL::make_mesh_3<C3t3>(
    domain, criteria,
    no_exude(),
    no_perturb()
  );

  // output
  std::ofstream medit_file("out.mesh");
  c3t3.output_to_medit(medit_file);
  return 0;
}


// convert mesh using: gmsh out.mesh -3 -format msh2 -o out.msh