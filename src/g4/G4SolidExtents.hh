// How far a solid reaches along an axis, inside given limits: each solid's CalculateExtent and BoundingLimits, G4BoundingEnvelope,
// G4VoxelLimits, G4GeomTools and G4ReduciblePolygon of Geant4 11.1.1. The slices of a mother are cut by these numbers (g4/G4SmartVoxels.hh),
// and where a daughter ends on the edge of a slice, the last bit says into which one it falls. So the operations stand in Geant4's order.
//
// Host only, once a run.
#pragma once
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <utility>
#include <vector>
#include "g4/G4Types.hh"

namespace g4gpu::g4::extent {

constexpr double kInf = 9.0E99;      // kInfinity (geomdefs.hh)
constexpr double kCarTol = 1.0E-9;   // G4GeometryTolerance's surface tolerance, mm
constexpr double kPi = 3.14159265358979323846, kTwoPi = 2 * kPi, kHalfPi = kPi / 2, kDeg = kPi / 180.0;  // CLHEP's

/// HepGeom::Point3D: unlike Hep3Vector it divides, and does not multiply by the inverse.
struct P3 {
  double x = 0, y = 0, z = 0;
};
inline P3 operator+(const P3& a, const P3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline P3 operator-(const P3& a, const P3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline P3 operator*(const P3& a, double b) { return {a.x * b, a.y * b, a.z * b}; }
inline P3 operator/(const P3& a, double b) { return {a.x / b, a.y / b, a.z / b}; }
inline P3 cross(const P3& a, const P3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
struct P2 {
  double x = 0, y = 0;
};
using Ring = std::vector<P3>;
using Rings = std::vector<const Ring*>;
using Contour = std::vector<P2>;

/// G4AffineTransform: r is its rxx, rxy, rxz, ryx ..., t its translation. A point goes from the solid's frame to the mother's.
struct Affine {
  double r[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  double t[3] = {0, 0, 0};
  bool rotated() const { return !(r[0] == 1.0 && r[4] == 1.0 && r[8] == 1.0); }
};
/// G4AffineTransform::Product: first @p a, then @p b.
inline Affine product(const Affine& a, const Affine& b) {
  Affine o;
  for (int i = 0; i < 3; ++i) {
    for (int k = 0; k < 3; ++k) { o.r[3 * i + k] = a.r[3 * i] * b.r[k] + a.r[3 * i + 1] * b.r[3 + k] + a.r[3 * i + 2] * b.r[6 + k]; }
  }
  for (int k = 0; k < 3; ++k) { o.t[k] = a.t[0] * b.r[k] + a.t[1] * b.r[3 + k] + a.t[2] * b.r[6 + k] + b.t[k]; }
  return o;
}
/// HepGeom::Transform3D * Point3D, of the G4Transform3D that a G4AffineTransform turns into.
inline P3 apply(const Affine& a, const P3& p) {
  return {a.r[0] * p.x + a.r[3] * p.y + a.r[6] * p.z + a.t[0], a.r[1] * p.x + a.r[4] * p.y + a.r[7] * p.z + a.t[1], a.r[2] * p.x + a.r[5] * p.y + a.r[8] * p.z + a.t[2]};
}

/// G4VoxelLimits
struct Limits {
  double lo[3] = {-kInf, -kInf, -kInf}, hi[3] = {kInf, kInf, kInf};
  bool limited(int axis) const { return !(lo[axis] == -kInf && hi[axis] == kInf); }
  void add(int axis, double from, double to) {
    if (from > lo[axis]) { lo[axis] = from; }
    if (to < hi[axis]) { hi[axis] = to; }
  }
};

inline double coord(const P3& p, int axis) { return axis == 0 ? p.x : axis == 1 ? p.y : p.z; }
inline double& coord(P3& p, int axis) { return axis == 0 ? p.x : axis == 1 ? p.y : p.z; }

/// G4BoundingEnvelope: a box, and the rings of corners in it whose prisms, one after the other, hold the solid.
struct Envelope {
  P3 lo, hi;
  const Rings* rings = nullptr;

  Envelope(const P3& a, const P3& b, const Rings* r = nullptr) : lo(a), hi(b), rings(r) {}
  explicit Envelope(const Rings& r) : lo{kInf, kInf, kInf}, hi{-kInf, -kInf, -kInf}, rings(&r) {
    for (const Ring* ring : r) { for (const P3& p : *ring) { grow(p, lo, hi); } }
  }

  static void grow(const P3& p, P3& a, P3& b) {
    for (int k = 0; k < 3; ++k) {
      const double x = coord(p, k);
      if (x < coord(a, k)) { coord(a, k) = x; }
      if (x > coord(b, k)) { coord(b, k) = x; }
    }
  }

  static double scale_of(const Affine& f) {
    if (!f.rotated()) { return 1.; }
    double most = 0;
    // The columns of the G4Transform3D are the rows here.
    for (int k = 0; k < 3; ++k) { most = std::max(most, f.r[3 * k] * f.r[3 * k] + f.r[3 * k + 1] * f.r[3 * k + 1] + f.r[3 * k + 2] * f.r[3 * k + 2]); }
    return most <= 1. ? 1. : std::sqrt(most);
  }

  /// Ends the extent at the limits, a tolerance beyond.
  static void cut(double from, double to, const Limits& l, int axis, double& low, double& high) {
    low = (from - kCarTol < l.lo[axis]) ? l.lo[axis] : from;
    high = (to + kCarTol > l.hi[axis]) ? l.hi[axis] : to;
    low -= kCarTol;
    high += kCarTol;
  }

  /// BoundingBoxVsVoxelLimits. True: the box alone answers, and low > high means that nothing of the solid is there.
  bool box_answers(int axis, const Limits& l, const Affine& f, double& low, double& high) const {
    low = kInf;
    high = -kInf;
    if (!f.rotated()) {
      bool all = true;
      double from[3], to[3];
      for (int k = 0; k < 3; ++k) {
        from[k] = coord(lo, k) + f.t[k];
        to[k] = coord(hi, k) + f.t[k];
        if (from[k] - kCarTol > l.hi[k] || to[k] + kCarTol < l.lo[k]) { return true; }
        all = all && from[k] >= l.lo[k] && to[k] <= l.hi[k];
      }
      if (all) { cut(from[axis], to[axis], l, axis, low, high); return true; }
    }
    const double scale = scale_of(f), delta = kCarTol * scale;
    const P3 center = apply(f, (lo + hi) * 0.5), d = hi - lo;
    const double radius = 0.5 * scale * std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z) + delta;
    for (int k = 0; k < 3; ++k) { if (coord(center, k) - radius > l.hi[k] || coord(center, k) + radius < l.lo[k]) { return true; } }
    return false;
  }

  /// CalculateExtent
  bool extent(int axis, const Limits& l, const Affine& f, double& low, double& high) const {
    low = kInf;
    high = -kInf;
    if (!f.rotated()) {
      double from[3], to[3];
      for (int k = 0; k < 3; ++k) {
        from[k] = coord(lo, k) + f.t[k];
        to[k] = coord(hi, k) + f.t[k];
        if (from[k] - kCarTol > l.hi[k] || to[k] + kCarTol < l.lo[k]) { return false; }
      }
      if (rings == nullptr) { cut(from[axis], to[axis], l, axis, low, high); return true; }
    }
    const double scale = scale_of(f), delta = kCarTol * scale;
    const P3 center = apply(f, (lo + hi) * 0.5), diagonal = hi - lo;
    const double radius = 0.5 * scale * std::sqrt(diagonal.x * diagonal.x + diagonal.y * diagonal.y + diagonal.z * diagonal.z) + delta;
    bool all = true, none = false;
    for (int k = 0; k < 3; ++k) {
      const double c = coord(center, k);
      all = all && c - radius >= l.lo[k] && c + radius <= l.hi[k];
      none = none || c - radius > l.hi[k] || c + radius < l.lo[k];
    }
    if (all) {
      const double cx = f.r[axis], cy = f.r[3 + axis], cz = f.r[6 + axis], cd = f.t[axis];
      double from = kInf, to = -kInf;
      const auto take = [&](double c) {
        if (c < from) { from = c; }
        if (c > to) { to = c; }
      };
      if (rings == nullptr) {
        for (int k = 0; k < 8; ++k) { take(cx * (k & 1 ? hi.x : lo.x) + cy * (k & 2 ? hi.y : lo.y) + cz * (k & 4 ? hi.z : lo.z) + cd); }
      } else {
        for (const Ring* ring : *rings) { for (const P3& p : *ring) { take(p.x * cx + p.y * cy + p.z * cz + cd); } }
      }
      low = from - delta;
      high = to + delta;
      return true;
    }
    if (none) { return false; }

    // Some of it lies across a limit: the prisms are clipped one by one.
    std::vector<Ring> at;
    const auto place = [&](const Ring& ring) {
      at.emplace_back();
      for (const P3& p : ring) { at.back().push_back(f.rotated() ? apply(f, p) : p + P3{f.t[0], f.t[1], f.t[2]}); }
    };
    if (rings == nullptr) {
      place({{lo.x, lo.y, lo.z}, {hi.x, lo.y, lo.z}, {hi.x, hi.y, lo.z}, {lo.x, hi.y, lo.z}});
      place({{lo.x, lo.y, hi.z}, {hi.x, lo.y, hi.z}, {hi.x, hi.y, hi.z}, {lo.x, hi.y, hi.z}});
    } else {
      for (const Ring* ring : *rings) { place(*ring); }
    }
    Limits wide;
    for (int k = 0; k < 3; ++k) { if (l.limited(k)) { wide.add(k, l.lo[k] - delta, l.hi[k] + delta); } }
    P3 a{kInf, kInf, kInf}, b{-kInf, -kInf, -kInf};
    for (std::size_t i = 0; i + 1 < at.size(); ++i) { clip_prism(at[i], at[i + 1], wide, a, b); }
    double from = coord(a, axis), to = coord(b, axis);
    if (from > to) { return false; }
    from -= delta;
    to += delta;
    low = (from < l.lo[axis]) ? l.lo[axis] - kCarTol : from;
    high = (to > l.hi[axis]) ? l.hi[axis] + kCarTol : to;
    return true;
  }

 private:
  using Edge = std::pair<P3, P3>;
  struct Plane {
    double a, b, c, d;
    double distance(const P3& p) const { return a * p.x + b * p.y + c * p.z + d; }
  };

  static void clip_prism(const Ring& A, const Ring& B, const Limits& l, P3& a, P3& b) {
    P3 lo{kInf, kInf, kInf}, hi{-kInf, -kInf, -kInf};
    for (const P3& p : A) { grow(p, lo, hi); }
    for (const P3& p : B) { grow(p, lo, hi); }
    bool all = true, none = false;
    for (int k = 0; k < 3; ++k) {
      all = all && coord(lo, k) >= l.lo[k] && coord(hi, k) <= l.hi[k];
      none = none || coord(lo, k) > l.hi[k] || coord(hi, k) < l.lo[k];
    }
    if (all) { grow(lo, a, b); grow(hi, a, b); return; }
    if (none) { return; }
    if (clip_edges(edges_of(A, B), l, a, b)) { return; }
    // The solid may go round an edge of the limits: those edges, clipped by the planes of the prism. An edge on whose side the prism ends counts not.
    static const int kBelow[3] = {0x988, 0x311, 0x00F}, kAbove[3] = {0x622, 0xC44, 0x0F0};
    int bits = 0;
    for (int k = 0; k < 3; ++k) {
      if (l.lo[k] < coord(lo, k)) { bits |= kBelow[k]; }
      if (l.hi[k] > coord(hi, k)) { bits |= kAbove[k]; }
    }
    if (bits == 0xFFF) { return; }
    clip_limits(bits, l, planes_of(A, B), lo, hi, a, b);
  }

  static std::vector<Edge> edges_of(const Ring& A, const Ring& B) {
    std::vector<Edge> e;
    const std::size_t na = A.size(), nb = B.size();
    if (na == nb) {
      for (std::size_t i = 0, k = na - 1; i < na; k = i++) { e.push_back({A[i], B[i]}); e.push_back({A[i], A[k]}); e.push_back({B[i], B[k]}); }
    } else if (nb == 1) {
      for (std::size_t i = 0, k = na - 1; i < na; k = i++) { e.push_back({A[i], A[k]}); e.push_back({A[i], B[0]}); }
    } else if (na == 1) {
      for (std::size_t i = 0, k = nb - 1; i < nb; k = i++) { e.push_back({B[i], B[k]}); e.push_back({B[i], A[0]}); }
    }
    return e;
  }

  static std::vector<Plane> planes_of(const Ring& A, const Ring& B) {
    const std::size_t na = A.size(), nb = B.size();
    P3 pa, pb;
    for (const P3& p : A) { pa = pa + p; }
    for (const P3& p : B) { pb = pb + p; }
    pa = pa / static_cast<double>(na);
    pb = pb / static_cast<double>(nb);
    const P3 mid = (pa + pb) / 2.;
    std::vector<Plane> out;
    const auto add = [&](const P3& n, const P3& p) {
      if (n.x * n.x + n.y * n.y + n.z * n.z > kCarTol) { out.push_back({n.x, n.y, n.z, -(n.x * p.x + n.y * p.y + n.z * p.z)}); }
    };
    if (na == nb) {
      for (std::size_t i = 0, k = na - 1; i < na; k = i++) { add(cross(B[k] - A[i], A[k] - B[i]), A[i]); }
      add(cross(A[2] - A[0], A[1] - pa), pa);
      add(cross(B[2] - B[0], B[1] - pb), pb);
    } else if (nb == 1) {
      for (std::size_t i = 0, k = na - 1; i < na; k = i++) { add(cross(A[i] - B[0], A[k] - B[0]), B[0]); }
      add(cross(A[2] - A[0], A[1] - pa), pa);
    } else if (na == 1) {
      for (std::size_t i = 0, k = nb - 1; i < nb; k = i++) { add(cross(B[i] - A[0], B[k] - A[0]), A[0]); }
      add(cross(B[2] - B[0], B[1] - pb), pb);
    }
    for (Plane& p : out) {  // to the outside, with a normal of length 1 (HepGeom::Plane3D::normalize)
      const double len = std::sqrt(p.a * p.a + p.b * p.b + p.c * p.c);
      if (len > 0.) { p = {p.a / len, p.b / len, p.c / len, p.d / len}; }
      if (p.distance(mid) > 0) { p = {-p.a, -p.b, -p.c, -p.d}; }
    }
    return out;
  }

  /// Cuts p1 p2 where a distance changes its sign from inside (<= 0) to outside. False: all of it is outside.
  static bool cut_edge(double d1, double d2, P3& p1, P3& p2) {
    if (d1 > 0.) {
      if (d2 > 0.) { return false; }
      p1 = (p2 * d1 - p1 * d2) / (d1 - d2);
    } else if (d2 > 0.) {
      p2 = (p1 * d2 - p2 * d1) / (d2 - d1);
    }
    return true;
  }

  /// ClipEdgesByVoxel: true if some of every edge lies in the limits.
  static bool clip_edges(const std::vector<Edge>& edges, const Limits& l, P3& a, P3& b) {
    bool done = true;
    for (const Edge& e : edges) {
      P3 p1 = e.first, p2 = e.second;
      if (std::abs(p1.x - p2.x) + std::abs(p1.y - p2.y) + std::abs(p1.z - p2.z) < kCarTol) { continue; }
      bool in = true;
      for (int k = 0; k < 3 && in; ++k) {
        in = cut_edge(l.lo[k] - coord(p1, k), l.lo[k] - coord(p2, k), p1, p2) && cut_edge(coord(p1, k) - l.hi[k], coord(p2, k) - l.hi[k], p1, p2);
      }
      if (!in) { done = false; continue; }
      grow(p1, a, b);
      grow(p2, a, b);
    }
    return done;
  }

  /// ClipVoxelByPlanes
  static void clip_limits(int bits, const Limits& l, const std::vector<Plane>& planes, const P3& lo, const P3& hi, P3& a, P3& b) {
    double from[3], to[3];
    for (int k = 0; k < 3; ++k) {
      from[k] = std::max(l.lo[k], coord(lo, k) - 1.);
      to[k] = std::min(l.hi[k], coord(hi, k) + 1.);
    }
    // The corners of the limits as x, y, z bits; the twelve edges in the order of the bits.
    static const int kEdge[12][2] = {{0, 1}, {1, 3}, {3, 2}, {2, 0}, {4, 5}, {5, 7}, {7, 6}, {6, 4}, {0, 4}, {1, 5}, {3, 7}, {2, 6}};
    const auto corner = [&](int c) { return P3{c & 1 ? to[0] : from[0], c & 2 ? to[1] : from[1], c & 4 ? to[2] : from[2]}; };
    for (int i = 0; i < 12; ++i) {
      if (bits & (1 << i)) { continue; }
      P3 p1 = corner(kEdge[i][0]), p2 = corner(kEdge[i][1]);
      bool in = true;
      for (const Plane& p : planes) { if (!cut_edge(p.distance(p1), p.distance(p2), p1, p2)) { in = false; break; } }
      if (in) { grow(p1, a, b); grow(p2, a, b); }
    }
  }
};

// ---------------------------------------------------------------------------------------- G4GeomTools

/// DiskExtent: the box round a piece of a ring.
inline void disk_extent(double rmin, double rmax, double sin_start, double cos_start, double sin_end, double cos_end, P2& lo, P2& hi) {
  lo = {-rmax, -rmax};
  hi = {rmax, rmax};
  if (std::abs(sin_end - sin_start) < kCarTol && std::abs(cos_end - cos_start) < kCarTol) { return; }
  int icase = (cos_end < 0) ? 1 : 0;
  if (sin_end < 0) { icase += 2; }
  if (cos_start < 0) { icase += 4; }
  if (sin_start < 0) { icase += 8; }
  const double s = sin_start, c = cos_start, S = sin_end, C = cos_end;
  switch (icase) {
    case 0: if (S < s) { break; } lo = {rmin * C, rmin * s}; hi = {rmax * c, rmax * S}; break;
    case 1: lo = {rmax * C, std::min(rmin * s, rmin * S)}; hi = {rmax * c, rmax}; break;
    case 2: lo = {-rmax, -rmax}; hi = {std::max(rmax * c, rmax * C), rmax}; break;
    case 3: lo = {-rmax, rmax * S}; hi = {rmax * c, rmax}; break;
    case 4: lo = {-rmax, -rmax}; hi = {rmax, std::max(rmax * s, rmax * S)}; break;
    case 5: if (S > s) { break; } lo = {rmax * C, rmin * S}; hi = {rmin * c, rmax * s}; break;
    case 6: lo = {-rmax, -rmax}; hi = {rmax * C, rmax * s}; break;
    case 7: lo = {-rmax, rmax * S}; hi = {std::max(rmin * c, rmin * C), rmax * s}; break;
    case 8: lo = {std::min(rmin * c, rmin * C), rmax * s}; hi = {rmax, rmax * S}; break;
    case 9: lo = {rmax * C, rmax * s}; hi = {rmax, rmax}; break;
    case 10: if (S < s) { break; } lo = {rmin * c, rmax * s}; hi = {rmax * C, rmin * S}; break;
    case 11: lo = {-rmax, std::min(rmax * s, rmax * S)}; hi = {rmax, rmax}; break;
    case 12: lo = {rmax * c, -rmax}; hi = {rmax, rmax * S}; break;
    case 13: lo = {std::min(rmax * c, rmax * C), -rmax}; hi = {rmax, rmax}; break;
    case 14: lo = {rmax * c, -rmax}; hi = {rmax * C, std::max(rmin * s, rmin * S)}; break;
    case 15: if (S > s) { break; } lo = {rmax * c, rmax * S}; hi = {rmin * C, rmin * s}; break;
  }
}

inline double polygon_area(const Contour& p) {
  const int n = static_cast<int>(p.size());
  if (n < 3) { return 0.0; }
  double area = p[n - 1].x * p[0].y - p[0].x * p[n - 1].y;
  for (int i = 1; i < n; ++i) { area += p[i - 1].x * p[i].y - p[i].x * p[i - 1].y; }
  return area * 0.5;
}

/// CheckSnip: is the corner b of the contour an ear?
inline bool check_snip(const Contour& p, int a, int b, int c, int n, const std::vector<int>& V) {
  const P2 A = p[V[a]], B = p[V[b]], C = p[V[c]];
  if ((B.x - A.x) * (C.y - A.y) - (B.y - A.y) * (C.x - A.x) < kCarTol) { return false; }
  const double x0 = std::min(std::min(A.x, B.x), C.x), x1 = std::max(std::max(A.x, B.x), C.x);
  const double y0 = std::min(std::min(A.y, B.y), C.y), y1 = std::max(std::max(A.y, B.y), C.y);
  for (int i = 0; i < n; ++i) {
    if (i == a || i == b || i == c) { continue; }
    const P2 P = p[V[i]];
    if (P.x < x0 || P.x > x1 || P.y < y0 || P.y > y1) { continue; }
    // PointInTriangle, of a triangle that goes round to the left, as the first line has made sure
    if ((A.x - C.x) * (P.y - C.y) - (A.y - C.y) * (P.x - C.x) < 0. || (B.x - A.x) * (P.y - A.y) - (B.y - A.y) * (P.x - A.x) < 0.
        || (C.x - B.x) * (P.y - B.y) - (C.y - B.y) * (P.x - B.x) < 0.) {
      continue;
    }
    return false;
  }
  return true;
}

/// TriangulatePolygon: three corners a triangle.
inline bool triangulate(const Contour& polygon, Contour& out) {
  out.clear();
  int n = static_cast<int>(polygon.size());
  if (n < 3) { return false; }
  const double area = polygon_area(polygon);
  std::vector<int> V(n), result;
  for (int i = 0; i < n; ++i) { V[i] = area > 0. ? i : (n - 1) - i; }
  int nv = n, count = 2 * nv;
  bool ok = true;
  for (int b = nv - 1; nv > 2;) {
    if ((count--) <= 0) { ok = false; break; }
    const int a = (b < nv) ? b : 0;
    b = (a + 1 < nv) ? a + 1 : 0;
    const int c = (b + 1 < nv) ? b + 1 : 0;
    if (check_snip(polygon, a, b, c, nv, V)) {
      result.push_back(V[a]);
      result.push_back(V[b]);
      result.push_back(V[c]);
      nv--;
      for (int i = b; i < nv; ++i) { V[i] = V[i + 1]; }
      count = 2 * nv;
    }
  }
  if (area < 0.) { std::reverse(result.begin(), result.end()); }
  for (int i : result) { out.push_back(polygon[i]); }
  return ok;
}

/// RemoveRedundantVertices
inline void remove_redundant(Contour& p, double tolerance) {
  const double delta = tolerance * tolerance;
  const int nv = static_cast<int>(p.size());
  int nout = 0;
  for (int i = 0; i < nv; ++i) {
    int prev = 0, next = 0;
    for (int k = 1; k < nv + 1; ++k) {
      prev = i - k;
      if (prev < 0) { prev += nv; }
      if (p[prev].x != kInf) { break; }
    }
    for (int k = 1; k < nv + 1; ++k) {
      next = i + k;
      if (next >= nv) { next -= nv; }
      if (p[next].x != kInf) { break; }
    }
    if (prev == next) { break; }
    const P2 e1{p[prev].x - p[i].x, p[prev].y - p[i].y}, e2{p[next].x - p[i].x, p[next].y - p[i].y}, e3{e2.x - e1.x, e2.y - e1.y};
    const double l1 = e1.x * e1.x + e1.y * e1.y, l2 = e2.x * e2.x + e2.y * e2.y, l3 = e3.x * e3.x + e3.y * e3.y;
    if (l1 <= delta || l2 <= delta || l3 <= delta || std::abs(e1.x * e2.y - e1.y * e2.x) * 0.5 / std::sqrt(std::max(std::max(l1, l2), l3)) <= std::abs(tolerance)) {
      p[i].x = kInf;
      ++nout;
    }
  }
  if (nv - nout < 3) { p.clear(); return; }
  p.erase(std::remove_if(p.begin(), p.end(), [](const P2& q) { return q.x == kInf; }), p.end());
}

/// The corners (r, z) of a G4Polycone or G4Polyhedra as its constructor leaves them (G4ReduciblePolygon): inner radii upside down, then the
/// outer ones, turned if they go round to the right, without doubles and without corners on a straight line. @p sec is (z, rmin, rmax) a plane.
inline Contour rz_corners(const std::vector<double>& sec, double scale) {
  Contour p;
  const std::size_t n = sec.size() / 3;
  for (std::size_t i = n; i-- > 0;) { p.push_back({sec[3 * i + 1] * scale, sec[3 * i]}); }
  for (std::size_t i = 0; i < n; ++i) { p.push_back({sec[3 * i + 2] * scale, sec[3 * i]}); }
  double area = 0;
  for (std::size_t i = 0; i < p.size(); ++i) { const P2 a = p[i], b = p[(i + 1) % p.size()]; area += a.x * b.y - a.y * b.x; }
  if (0.5 * area < -kCarTol) { std::reverse(p.begin(), p.end()); }
  for (std::size_t i = 0; i < p.size() && p.size() > 3;) {  // RemoveDuplicateVertices
    const P2 next = p[i + 1 < p.size() ? i + 1 : 0];
    if (std::fabs(p[i].x - next.x) < kCarTol && std::fabs(p[i].y - next.y) < kCarTol) { p.erase(p.begin() + static_cast<std::ptrdiff_t>(i)); } else { ++i; }
  }
  for (std::size_t i = 0; i < p.size(); ++i) {  // RemoveRedundantVertices
    while (p.size() > 3) {
      const std::size_t k = i + 1 < p.size() ? i + 1 : 0, m = k + 1 < p.size() ? k + 1 : 0;
      if (std::fabs((p[m].x - p[i].x) * (p[k].y - p[i].y) - (p[m].y - p[i].y) * (p[k].x - p[i].x)) > kCarTol * kCarTol) { break; }
      p.erase(p.begin() + static_cast<std::ptrdiff_t>(k));
      if (k < i) { --i; }
    }
  }
  return p;
}

// ---------------------------------------------------------------------------------------- shapes that several solids share

struct Phi {
  double sin_start, cos_start, sin_end, cos_end, delta;
  bool full;  ///< asks for no box round a piece of the ring
};
/// Calls set(k, cos, sin) for the 24 or fewer directions in the middle of the steps, turned on by the rule of the sum as Geant4 turns them.
struct Steps {
  int n;
  double sin_half, cos_half, sin_step, cos_step;
  explicit Steps(double dphi) {
    const double astep = kTwoPi / 24;
    n = (dphi <= astep) ? 1 : static_cast<int>((dphi - kDeg) / astep) + 1;
    set(dphi / n);
  }
  Steps(int steps, double angle) : n(steps) { set(angle); }
  void set(double angle) {
    sin_half = std::sin(0.5 * angle);
    cos_half = std::cos(0.5 * angle);
    sin_step = 2. * sin_half * cos_half;
    cos_step = 1. - 2. * sin_half * sin_half;
  }
  template <typename F>
  void go(double sin_from, double cos_from, F&& f) const {
    double s = sin_from * cos_half + cos_from * sin_half, c = cos_from * cos_half - sin_from * sin_half;
    turn(s, c, static_cast<F&&>(f));
  }
  template <typename F>
  void turn(double s, double c, F&& f) const {
    for (int k = 0; k < n; ++k) {
      f(k, c, s);
      const double was = s;
      s = s * cos_step + c * sin_step;
      c = c * cos_step - was * sin_step;
    }
  }
};

inline Rings all_of(const std::vector<Ring>& r) {
  Rings out;
  for (const Ring& x : r) { out.push_back(&x); }
  return out;
}
inline bool enveloped(int axis, const Limits& l, const Affine& f, double& low, double& high, const P3& lo, const P3& hi, const std::vector<Ring>& rings) {
  const Rings r = all_of(rings);
  return Envelope(lo, hi, &r).extent(axis, l, f, low, high);
}

/// G4Tubs and G4Cons, whose text differs in the radii only.
inline void cone_box(double rmin1, double rmax1, double rmin2, double rmax2, double dz, const Phi& phi, P3& lo, P3& hi) {
  const double rmin = std::min(rmin1, rmin2), rmax = std::max(rmax1, rmax2);
  P2 a{-rmax, -rmax}, b{rmax, rmax};
  if (phi.delta < kTwoPi) { disk_extent(rmin, rmax, phi.sin_start, phi.cos_start, phi.sin_end, phi.cos_end, a, b); }
  lo = {a.x, a.y, -dz};
  hi = {b.x, b.y, dz};
}
inline bool cone(int axis, const Limits& l, const Affine& f, double& low, double& high, double rmin1, double rmax1, double rmin2, double rmax2, double dz, const Phi& phi) {
  P3 lo, hi;
  cone_box(rmin1, rmax1, rmin2, rmax2, dz, phi, lo, hi);
  if (Envelope(lo, hi).box_answers(axis, l, f, low, high)) { return low < high; }
  const Steps st(phi.delta);
  const double rext1 = rmax1 / st.cos_half, rext2 = rmax2 / st.cos_half;
  std::vector<Ring> r;
  if (rmin1 == 0 && rmin2 == 0 && phi.delta == kTwoPi) {
    r.resize(2);
    st.turn(st.sin_half, st.cos_half, [&](int, double c, double s) {
      r[0].push_back({rext1 * c, rext1 * s, -dz});
      r[1].push_back({rext2 * c, rext2 * s, dz});
    });
  } else {
    const auto quad = [&](double c, double s, double r1, double r2) { r.push_back({{rmin2 * c, rmin2 * s, dz}, {rmin1 * c, rmin1 * s, -dz}, {r1 * c, r1 * s, -dz}, {r2 * c, r2 * s, dz}}); };
    quad(phi.cos_start, phi.sin_start, rmax1, rmax2);
    st.go(phi.sin_start, phi.cos_start, [&](int, double c, double s) { quad(c, s, rext1, rext2); });
    quad(phi.cos_end, phi.sin_end, rmax1, rmax2);
  }
  return enveloped(axis, l, f, low, high, lo, hi, r);
}

inline bool orb(int axis, const Limits& l, const Affine& f, double& low, double& high, double radius) {
  const P3 lo{-radius, -radius, -radius}, hi{radius, radius, radius};
  if (Envelope(lo, hi).box_answers(axis, l, f, low, high)) { return low < high; }
  constexpr int kTheta = 8, kPhi = 16;
  const Steps theta(kTheta, kPi / kTheta), phi(kPhi, kTwoPi / kPhi);
  // Geant4 writes the half angles as halfpi / 8 and pi / 16: the same doubles
  const double rtheta = radius / theta.cos_half, rphi = rtheta / phi.cos_half;
  std::vector<P2> xy;
  phi.turn(phi.sin_half, phi.cos_half, [&](int, double c, double s) { xy.push_back({c, s}); });
  std::vector<Ring> r(kTheta);
  theta.turn(theta.sin_half, theta.cos_half, [&](int i, double c, double s) {
    const double z = rtheta * c, rho = rphi * s;
    for (const P2& p : xy) { r[i].push_back({rho * p.x, rho * p.y, z}); }
  });
  return enveloped(axis, l, f, low, high, lo, hi, r);
}

inline void torus_box(double rmax, double rtor, const Phi& phi, P3& lo, P3& hi) {
  const double rint = rtor - rmax, rext = rtor + rmax;
  P2 a{-rext, -rext}, b{rext, rext};
  if (!(phi.delta >= kTwoPi)) { disk_extent(rint, rext, phi.sin_start, phi.cos_start, phi.sin_end, phi.cos_end, a, b); }
  lo = {a.x, a.y, -rmax};
  hi = {b.x, b.y, rmax};
}
inline bool torus(int axis, const Limits& l, const Affine& f, double& low, double& high, double rmin, double rmax, double rtor, const Phi& phi) {
  P3 lo, hi;
  torus_box(rmax, rtor, phi, lo, hi);
  if (Envelope(lo, hi).box_answers(axis, l, f, low, high)) { return low < high; }
  constexpr int kDisk = 16;
  const double rint = rtor - rmax, rext = rtor + rmax;
  const Steps disk(kDisk, kTwoPi / kDisk);
  const double astep = (360 / 24) * kDeg;
  const int kphi = (phi.delta <= astep) ? 1 : static_cast<int>((phi.delta - kDeg) / astep) + 1;
  const Steps st(kphi, phi.delta / kphi);
  P2 rzmin[kDisk], rzmax[kDisk];
  if ((rtor - rmin * disk.sin_half) / st.cos_half > (rtor + rmin * disk.sin_half)) { rmin = 0; }
  rmax /= disk.cos_half;
  disk.turn(disk.sin_half, disk.cos_half, [&](int k, double c, double s) {
    double in = rtor + rmin * c, out = rtor + rmax * c;
    if (c < 0 && rmin > 0) { in /= st.cos_half; }
    if (c > 0) { out /= st.cos_half; }
    rzmin[k] = {in, rmin * s};
    rzmax[k] = {out, rmax * s};
  });
  std::vector<Ring> pols(kDisk + 1, Ring(4));
  const Rings r = all_of(pols);
  low = kInf;
  high = -kInf;
  double s1 = 0, c1 = 0, s2 = 0, c2 = 0;
  for (int i = 0; i < kphi + 1; ++i) {
    if (i == 0) {
      s1 = phi.sin_start;
      c1 = phi.cos_start;
      s2 = s1 * st.cos_half + c1 * st.sin_half;
      c2 = c1 * st.cos_half - s1 * st.sin_half;
    } else {
      s1 = s2;
      c1 = c2;
      s2 = (i == kphi) ? phi.sin_end : s1 * st.cos_step + c1 * st.sin_step;
      c2 = (i == kphi) ? phi.cos_end : c1 * st.cos_step - s1 * st.sin_step;
    }
    for (int k = 0; k < kDisk; ++k) {
      const double r1 = rzmin[k].x, r2 = rzmax[k].x, z1 = rzmin[k].y, z2 = rzmax[k].y;
      pols[k] = {{r1 * c1, r1 * s1, z1}, {r2 * c1, r2 * s1, z2}, {r2 * c2, r2 * s2, z2}, {r1 * c2, r1 * s2, z1}};
    }
    pols[kDisk] = pols[0];
    P2 a, b;
    disk_extent(rint, rext, s1, c1, s2, c2, a, b);
    lo.x = a.x; lo.y = a.y;
    hi.x = b.x; hi.y = b.y;
    double from, to;
    if (!Envelope(lo, hi, &r).extent(axis, l, f, from, to)) { continue; }
    if (from < low) { low = from; }
    if (to > high) { high = to; }
    if (l.lo[axis] > low && l.hi[axis] < high) { break; }
  }
  return low < high;
}

/// A tube with an elliptic cross section, 24 steps, and a cone of it, 48 (G4EllipticalTube, G4EllipticalCone).
inline bool ellipses(int axis, const Limits& l, const Affine& f, double& low, double& high, const P3& lo, const P3& hi, int steps, double x1, double y1, double x2, double y2) {
  if (Envelope(lo, hi).box_answers(axis, l, f, low, high)) { return low < high; }
  const Steps st(steps, kTwoPi / steps);
  std::vector<Ring> r(2);
  st.turn(st.sin_half, st.cos_half, [&](int, double c, double s) {
    r[0].push_back({x1 / st.cos_half * c, y1 / st.cos_half * s, lo.z});
    r[1].push_back({x2 / st.cos_half * c, y2 / st.cos_half * s, hi.z});
  });
  return enveloped(axis, l, f, low, high, lo, hi, r);
}

/// Two bases of four or more corners: G4Trd, G4Para, G4Trap.
inline bool prism(int axis, const Limits& l, const Affine& f, double& low, double& high, const P3& lo, const P3& hi, const Ring& A, const Ring& B) {
  if (Envelope(lo, hi).box_answers(axis, l, f, low, high)) { return low < high; }
  return enveloped(axis, l, f, low, high, lo, hi, {A, B});
}

inline bool box(int axis, const Limits& l, const Affine& f, double& low, double& high, const P3& lo, const P3& hi) { return Envelope(lo, hi).extent(axis, l, f, low, high); }

inline void rz_range(const Contour& c, double& rmin, double& rmax, double& zmin, double& zmax) {
  rmin = zmin = kInf;
  rmax = zmax = -kInf;
  for (const P2& p : c) {
    rmin = std::min(rmin, p.x);
    rmax = std::max(rmax, p.x);
    zmin = std::min(zmin, p.y);
    zmax = std::max(zmax, p.y);
  }
}
inline void polycone_box(const Contour& corners, const Phi& phi, P3& lo, P3& hi) {
  double rmin, rmax, zmin, zmax;
  rz_range(corners, rmin, rmax, zmin, zmax);
  P2 a{-rmax, -rmax}, b{rmax, rmax};
  if (!phi.full) { disk_extent(rmin, rmax, phi.sin_start, phi.cos_start, phi.sin_end, phi.cos_end, a, b); }
  lo = {a.x, a.y, zmin};
  hi = {b.x, b.y, zmax};
}
/// The contour in triangles, going round to the left. False: Geant4 warns and takes the box.
inline bool rz_triangles(Contour c, Contour& triangles) {
  remove_redundant(c, 2 * kCarTol);
  if (polygon_area(c) < 0.) { std::reverse(c.begin(), c.end()); }
  return triangulate(c, triangles);
}
inline bool polycone(int axis, const Limits& l, const Affine& f, double& low, double& high, const Contour& corners, const Phi& phi) {
  P3 lo, hi;
  polycone_box(corners, phi, lo, hi);
  const Envelope whole(lo, hi);
  if (whole.box_answers(axis, l, f, low, high)) { return low < high; }
  Contour tri;
  if (!rz_triangles(corners, tri)) { return whole.extent(axis, l, f, low, high); }
  const Steps st(phi.full ? kTwoPi : phi.delta);
  std::vector<Ring> pols(st.n + 2, Ring(6));
  const Rings r = all_of(pols);
  low = kInf;
  high = -kInf;
  for (std::size_t i = 0; i + 2 < tri.size(); i += 3) {
    double r0[6], z0[6], r1[6];
    for (int k = 0; k < 3; ++k) {
      const P2 e0 = tri[i + k], e1 = tri[k < 2 ? i + k + 1 : i];
      r1[2 * k] = r0[2 * k] = e0.x;
      r1[2 * k + 1] = r0[2 * k + 1] = e1.x;
      z0[2 * k] = e0.y;
      z0[2 * k + 1] = e1.y;
      if (z0[2 * k + 1] - z0[2 * k] <= 0) { continue; }
      r1[2 * k] /= st.cos_half;
      r1[2 * k + 1] /= st.cos_half;
    }
    const auto ring = [&](int k, const double* rad, double c, double s) { for (int j = 0; j < 6; ++j) { pols[k][j] = {rad[j] * c, rad[j] * s, z0[j]}; } };
    ring(0, r0, phi.cos_start, phi.sin_start);
    st.go(phi.sin_start, phi.cos_start, [&](int k, double c, double s) { ring(k + 1, r1, c, s); });
    ring(st.n + 1, r0, phi.cos_end, phi.sin_end);
    double from, to;
    if (!Envelope(r).extent(axis, l, f, from, to)) { continue; }
    if (from < low) { low = from; }
    if (to > high) { high = to; }
    if (l.lo[axis] > low && l.hi[axis] < high) { return true; }
  }
  return low < high;
}

/// @p start is not set back to 0 for the full circle, as a polycone's is: it says where the sides lie.
inline void polyhedra_box(const Contour& corners, double sin_start, double cos_start, double dphi, bool open, int sides, P3& lo, P3& hi) {
  double rmin, rmax, zmin, zmax;
  rz_range(corners, rmin, rmax, zmin, zmax);
  const double sin_step = std::sin(dphi / sides), cos_step = std::cos(dphi / sides);
  double s = sin_start, c = cos_start;
  if (!open) { rmin = 0.; }
  double x0 = rmin * c, x1 = x0, y0 = rmin * s, y1 = y0;
  const auto take = [&](double x, double y) {
    if (x < x0) { x0 = x; }
    if (x > x1) { x1 = x; }
    if (y < y0) { y0 = y; }
    if (y > y1) { y1 = y; }
  };
  for (int k = 0; k < sides + 1; ++k) {
    take(rmax * c, rmax * s);
    if (rmin > 0) { take(rmin * c, rmin * s); }
    const double was = s;
    s = s * cos_step + c * sin_step;
    c = c * cos_step - was * sin_step;
  }
  lo = {x0, y0, zmin};
  hi = {x1, y1, zmax};
}
inline bool polyhedra(int axis, const Limits& l, const Affine& f, double& low, double& high, const Contour& corners, double sin_start, double cos_start, double dphi, bool open, int sides) {
  P3 lo, hi;
  polyhedra_box(corners, sin_start, cos_start, dphi, open, sides, lo, hi);
  const Envelope whole(lo, hi);
  if (whole.box_answers(axis, l, f, low, high)) { return low < high; }
  Contour tri;
  if (!rz_triangles(corners, tri)) { return whole.extent(axis, l, f, low, high); }
  const double sin_step = std::sin(dphi / sides), cos_step = std::cos(dphi / sides);
  std::vector<Ring> pols(sides + 1, Ring(3));
  const Rings r = all_of(pols);
  low = kInf;
  high = -kInf;
  for (std::size_t i = 0; i + 2 < tri.size(); i += 3) {
    double s = sin_start, c = cos_start;
    for (Ring& ring : pols) {
      for (int j = 0; j < 3; ++j) { ring[j] = {tri[i + j].x * c, tri[i + j].x * s, tri[i + j].y}; }
      const double was = s;
      s = s * cos_step + c * sin_step;
      c = c * cos_step - was * sin_step;
    }
    double from, to;
    if (!Envelope(r).extent(axis, l, f, from, to)) { continue; }
    if (from < low) { low = from; }
    if (to > high) { high = to; }
    if (l.lo[axis] > low && l.hi[axis] < high) { break; }
  }
  return low < high;
}

}  // namespace g4gpu::g4::extent
