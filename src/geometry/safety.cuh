// Geant4's isotropic safety: DistanceToOut(p) and DistanceToIn(p), the two without a direction.
//
// THE NUMBER ITSELF IS PHYSICS. It is a lower bound on the way to the surface, and Geant4 asks for no
// more than that; but multiple scattering steps by it (G4UrbanMscModel::ComputeTruePathLengthLimit)
// and moves the end of a step sideways by at most 0.99 of it (G4VMultipleScattering, 11.1.1:339).
// A bound that is sound and smaller than Geant4's gives other steps, less displacement and another
// dose: +3% beside the holes of a plate, while booleans had a safety of zero here (docs/RISK.md
// V1270). So every solid has the formula of its class in Geant4 11.1.1, term by term, also where
// that is crude (a box from outside, a triangle mesh) - never a better one, and never zero in its
// place. tests/test_safety.cu holds the two equal point by point.
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "geometry/navigator.cuh"
#include "geometry/solids.cuh"

namespace g4gpu::geom {

/// Distance from an interior point to the box surface. Exact.
template <typename real_t>
__host__ __device__ inline real_t box_safety_out(const real_t* p, const Vec3<real_t>& q) {
  const real_t sx = p[0] - fabs(q.x), sy = p[1] - fabs(q.y), sz = p[2] - fabs(q.z);
  return fmax(real_t(0), fmin(sx, fmin(sy, sz)));
}

/// Distance from an exterior point to the box, as G4Box::DistanceToIn(p) does it: the
/// largest single-axis overshoot, which underestimates the true distance at corners.
template <typename real_t>
__host__ __device__ inline real_t box_safety_in(const real_t* p, const Vec3<real_t>& q) {
  const real_t dx = fabs(q.x) - p[0], dy = fabs(q.y) - p[1], dz = fabs(q.z) - p[2];
  return fmax(real_t(0), fmax(dx, fmax(dy, dz)));
}

/// Cone with rmin = 0 and full phi: p[0] = rmax at -dz, p[1] = rmax at +dz, p[2] = dz.
/// The lateral distance is the radial gap projected onto the cone normal, which is what
/// G4Cons does with its secRMax factor.
template <typename real_t>
__host__ __device__ inline real_t cons_safety_out(const real_t* p, const Vec3<real_t>& q) {
  const real_t rmax1 = p[0], rmax2 = p[1], dz = p[2];
  const real_t rho = sqrt(q.x * q.x + q.y * q.y);
  const real_t tan_a = (rmax2 - rmax1) / (real_t(2) * dz);
  const real_t sec = sqrt(real_t(1) + tan_a * tan_a);
  const real_t rmax_here = rmax1 + (rmax2 - rmax1) * (q.z + dz) / (real_t(2) * dz);
  const real_t s_lat = (rmax_here - rho) / sec;
  const real_t s_z = dz - fabs(q.z);
  return fmax(real_t(0), fmin(s_lat, s_z));
}

template <typename real_t>
__host__ __device__ inline real_t cons_safety_in(const real_t* p, const Vec3<real_t>& q) {
  const real_t rmax1 = p[0], rmax2 = p[1], dz = p[2];
  const real_t rho = sqrt(q.x * q.x + q.y * q.y);
  const real_t tan_a = (rmax2 - rmax1) / (real_t(2) * dz);
  const real_t sec = sqrt(real_t(1) + tan_a * tan_a);
  const real_t rmax_here = rmax1 + (rmax2 - rmax1) * (q.z + dz) / (real_t(2) * dz);
  const real_t s_lat = (rho - rmax_here) / sec;
  const real_t s_z = fabs(q.z) - dz;
  return fmax(real_t(0), fmax(s_lat, s_z));
}

/// Trapezoid: p[0] = dx1, p[1] = dx2, p[2] = dy1, p[3] = dy2, p[4] = dz. Each sloped face
/// contributes its perpendicular distance, as G4Trd does.
template <typename real_t>
__host__ __device__ inline real_t trd_safety_out(const real_t* p, const Vec3<real_t>& q) {
  const real_t dx1 = p[0], dx2 = p[1], dy1 = p[2], dy2 = p[3], dz = p[4];
  const real_t tan_x = (dx2 - dx1) / (real_t(2) * dz);
  const real_t sec_x = sqrt(real_t(1) + tan_x * tan_x);
  const real_t tan_y = (dy2 - dy1) / (real_t(2) * dz);
  const real_t sec_y = sqrt(real_t(1) + tan_y * tan_y);
  const real_t dx_here = dx1 + (dx2 - dx1) * (q.z + dz) / (real_t(2) * dz);
  const real_t dy_here = dy1 + (dy2 - dy1) * (q.z + dz) / (real_t(2) * dz);
  const real_t s = fmin((dx_here - fabs(q.x)) / sec_x,
                        fmin((dy_here - fabs(q.y)) / sec_y, dz - fabs(q.z)));
  return fmax(real_t(0), s);
}

template <typename real_t>
__host__ __device__ inline real_t trd_safety_in(const real_t* p, const Vec3<real_t>& q) {
  const real_t dx1 = p[0], dx2 = p[1], dy1 = p[2], dy2 = p[3], dz = p[4];
  const real_t tan_x = (dx2 - dx1) / (real_t(2) * dz);
  const real_t sec_x = sqrt(real_t(1) + tan_x * tan_x);
  const real_t tan_y = (dy2 - dy1) / (real_t(2) * dz);
  const real_t sec_y = sqrt(real_t(1) + tan_y * tan_y);
  const real_t dx_here = dx1 + (dx2 - dx1) * (q.z + dz) / (real_t(2) * dz);
  const real_t dy_here = dy1 + (dy2 - dy1) * (q.z + dz) / (real_t(2) * dz);
  const real_t s = fmax((fabs(q.x) - dx_here) / sec_x,
                        fmax((fabs(q.y) - dy_here) / sec_y, fabs(q.z) - dz));
  return fmax(real_t(0), s);
}

/// Radius of the sphere about the solid's origin that holds all of it; 0 where it is not known. For
/// the renderer, which starts a ray there. The transport has no use for it.
template <typename real_t>
__host__ __device__ inline real_t bounding_radius(const Solid<real_t>& s) {
  const real_t* p = s.p;
  switch (s.type) {
    case SolidType::kMesh:
      return sqrt((fabs(p[3]) + p[0]) * (fabs(p[3]) + p[0])
                  + (fabs(p[4]) + p[1]) * (fabs(p[4]) + p[1])
                  + (fabs(p[5]) + p[2]) * (fabs(p[5]) + p[2]));
    case SolidType::kTubs:
      return sqrt(p[1] * p[1] + p[2] * p[2]);
    case SolidType::kConeSection:
      return sqrt(fmax(p[1], p[3]) * fmax(p[1], p[3]) + p[4] * p[4]);
    case SolidType::kOrb:            return p[0];
    case SolidType::kSphere:         return p[1];
    case SolidType::kTorus:          return p[2] + p[1];
    case SolidType::kEllipticalTube: return sqrt(fmax(p[0], p[1]) * fmax(p[0], p[1]) + p[2] * p[2]);
    case SolidType::kEllipsoid:      return fmax(p[0], fmax(p[1], p[2]));
    case SolidType::kEllipticalCone:
      return sqrt(fmax(p[0], p[1]) * (p[2] + p[3]) * fmax(p[0], p[1]) * (p[2] + p[3])
                  + p[3] * p[3]);
    case SolidType::kParaboloid:     return sqrt(fmax(p[1], p[2]) * fmax(p[1], p[2]) + p[0] * p[0]);
    case SolidType::kHype:
      return sqrt((p[1] + fabs(p[3]) * p[4]) * (p[1] + fabs(p[3]) * p[4]) + p[4] * p[4]);
    case SolidType::kPara:
      return fabs(p[0]) + fabs(p[1]) + fabs(p[2])
             + (fabs(p[3]) + fabs(p[4]) + fabs(p[5])) * fabs(p[2]);
    default:
      return real_t(0);  // unknown extent: no useful bound
  }
}

/// The same bound for a solid whose extent lives in the AUX POOL, which the p[]-only form
/// above cannot see.
///
/// kPolycone and kPolyhedra keep their (z, rmin, rmax) sections there, so they fall through
/// that switch to zero - and zero does not mean "no bound needed", it means "no bound". The
/// renderer starts each ray at the solid's bounding sphere so that the quadratic it solves has
/// coefficients of order the solid's size rather than of order the camera distance; a zero
/// bound turns that off silently.
///
/// It cost 61% of the rays at the limb of the builder's own Cone primitive at 1500 mm - the
/// default camera distance - and the shape of the loss is the same signature as the sphere's
/// cancelling discriminant that the origin shift was written for: 100% kept at 200 mm, 93% at
/// 600, 39% at 1500, 17% at 12000. Reported as the cone showing ray-tracing artifacts that
/// depend on the zoom, and it was the SAME BUG as the sphere, reached through a function that
/// had never heard of two of the solid types.
template <typename real_t>
__host__ __device__ inline real_t bounding_radius(const SolidStore<real_t>& store,
                                                  const Solid<real_t>& s, int depth = 0) {
  if (s.type == SolidType::kPolycone || s.type == SolidType::kPolyhedra) {
    if (store.aux == nullptr || s.b < 0) { return real_t(0); }
    real_t r2 = real_t(0);
    // s.b is the number of SEGMENTS, so there are s.b + 1 planes. A bound that read only the
    // segments would miss the last plane, which on a bicone is one of the two widest.
    for (int i = 0; i <= s.b; ++i) {
      const real_t z = store.aux[s.a + 3 * i];
      const real_t rmax = store.aux[s.a + 3 * i + 2];
      const real_t q = z * z + rmax * rmax;
      if (q > r2) { r2 = q; }
    }
    return sqrt(r2);
  }
  // A BOOLEAN IS BOUNDED BY ITS CHILDREN, and it has to be: boolean_dist hands each child the
  // SAME ray origin it was given, so a union of two spheres solves the children's quadratics
  // from wherever the caller started - and with no bound of its own the origin shift never
  // happens. The bound is each child's own bound plus how far its frame is offset, which is an
  // over-estimate for a rotated child and sound in the direction that matters: a shift that
  // stops short of the real surface only leaves a little cancellation, while one that
  // overshoots would skip past a hit.
  if (s.type == SolidType::kUnion || s.type == SolidType::kSubtraction
      || s.type == SolidType::kIntersection) {
    if (store.solids == nullptr || depth >= 8) { return real_t(0); }
    real_t best = real_t(0);
    const int child[2] = {s.a, s.b};
    for (int k = 0; k < 2; ++k) {
      const Solid<real_t>& c = store.solids[child[k]];
      const real_t rc = bounding_radius(store, c, depth + 1);
      if (rc <= real_t(0)) { return real_t(0); }   // one unknown child is an unknown whole
      real_t off = real_t(0);
      if (c.xform >= 0 && store.xforms != nullptr) {
        const Vec3<real_t>& t = store.xforms[c.xform].trans;
        off = sqrt(t.x * t.x + t.y * t.y + t.z * t.z);
      }
      const real_t r = rc + off;
      if (r > best) { best = r; }
    }
    // A subtraction is bounded by its FIRST child alone, but taking the larger of the two is
    // still sound and is one less rule to get wrong.
    return best;
  }
  return bounding_radius(s);
}

// ---------------------------------------------------------------- the solids' formulas in 11.1.1

/// How far (x, y) is behind the nearer face of the wedge [sphi, sphi + dphi], and whether that counts
/// from outside. G4Tubs, G4Cons, G4Sphere and G4Torus share it: the face is the one on the point's side
/// of the middle of the wedge, and it is taken as a whole plane through the axis.
template <typename real_t>
struct WedgeSafety {
  real_t depth;  ///< positive inside the face's plane
  bool outside;  ///< the point is not between the faces: DistanceToIn takes |depth| only then
};
template <typename real_t>
__host__ __device__ inline WedgeSafety<real_t> wedge_safety(real_t sphi, real_t dphi, const Vec3<real_t>& q, real_t rho) {
  const real_t half = real_t(0.5) * dphi, mid = sphi + half;
  const real_t cm = cos(mid), sm = sin(mid);
  WedgeSafety<real_t> w{};
  if (q.y * cm - q.x * sm <= real_t(0)) {
    w.depth = q.y * cos(sphi) - q.x * sin(sphi);
  } else {
    w.depth = q.x * sin(sphi + dphi) - q.y * cos(sphi + dphi);
  }
  w.outside = rho > real_t(0) && (q.x * cm + q.y * sm) / rho < cos(half);
  return w;
}

/// The four radial solids with a wedge, once their radial and z parts are known: @p s is the largest
/// overshoot from outside, the smallest distance from inside.
template <typename real_t>
__host__ __device__ inline real_t with_wedge(real_t s, real_t sphi, real_t dphi, const Vec3<real_t>& q, real_t rho, bool from_inside) {
  if (!phi_is_full(dphi)) {
    const WedgeSafety<real_t> w = wedge_safety(sphi, dphi, q, rho);
    if (from_inside) {
      s = fmin(s, w.depth);
    } else if (w.outside) {
      s = fmax(s, fabs(w.depth));
    }
  }
  return s;
}

/// G4Tubs and G4Cons. The cone's walls count along their normal.
template <typename real_t>
__host__ __device__ inline real_t cone_section_safety(real_t rmin1, real_t rmax1, real_t rmin2, real_t rmax2, real_t dz, real_t sphi,
                                                      real_t dphi, const Vec3<real_t>& q, bool from_inside) {
  const real_t rho = sqrt(q.x * q.x + q.y * q.y);
  const real_t tan_o = (rmax2 - rmax1) * real_t(0.5) / dz;
  real_t s = (rho - (tan_o * q.z + (rmax1 + rmax2) * real_t(0.5))) / sqrt(real_t(1) + tan_o * tan_o);
  if (rmin1 != real_t(0) || rmin2 != real_t(0)) {
    // A hole that closes at one end is left open by 1e-6 mm there (G4Cons::G4Cons, 1000 kRadTolerance).
    const real_t least = real_t(1000) * kTolerance<real_t>();
    rmin1 = (rmin1 == real_t(0)) ? least : rmin1;
    rmin2 = (rmin2 == real_t(0)) ? least : rmin2;
    const real_t tan_i = (rmin2 - rmin1) * real_t(0.5) / dz;
    s = fmax(s, ((tan_i * q.z + (rmin1 + rmin2) * real_t(0.5)) - rho) / sqrt(real_t(1) + tan_i * tan_i));
  }
  s = fmax(s, fabs(q.z) - dz);
  return with_wedge(from_inside ? -s : s, sphi, dphi, q, rho, from_inside);
}

/// G4Sphere, with G4Orb as the case without any cut.
template <typename real_t>
__host__ __device__ inline real_t sphere_safety(const real_t* p, const Vec3<real_t>& q, bool from_inside) {
  const real_t rho2 = q.x * q.x + q.y * q.y;
  const real_t r = sqrt(rho2 + q.z * q.z), rho = sqrt(rho2);
  real_t s = r - p[1];
  if (p[0] != real_t(0)) { s = fmax(s, p[0] - r); }
  s = with_wedge(from_inside ? -s : s, p[2], p[3], q, rho, from_inside);
  const real_t lo = p[4], hi = fmin(lo + p[5], units::pi<real_t>());
  const bool cut_lo = lo > real_t(0), cut_hi = hi < units::pi<real_t>();
  if (cut_lo || cut_hi) {
    if (r <= real_t(0)) { return from_inside ? real_t(0) : s; }
    const real_t theta = acos(q.z / r);
    if (from_inside) {
      real_t d = kInfinity<real_t>();
      if (cut_lo) { d = theta - lo; }
      if (cut_hi) { d = fmin(d, hi - theta); }
      s = fmin(s, r * sin(d));
    } else {
      const real_t d = fmax(lo - theta, theta - hi);
      if (d >= real_t(0)) { s = fmax(s, r * sin(d)); }
    }
  }
  return s;
}

template <typename real_t>
__host__ __device__ inline real_t torus_safety(const real_t* p, const Vec3<real_t>& q, bool from_inside) {
  const real_t rho = sqrt(q.x * q.x + q.y * q.y);
  const real_t pt = sqrt(q.z * q.z + (rho - p[2]) * (rho - p[2]));
  real_t s = pt - p[1];
  if (p[0] != real_t(0) || !from_inside) { s = fmax(s, p[0] - pt); }
  return with_wedge(from_inside ? -s : s, p[3], p[4], q, rho, from_inside);
}

/// G4Para, G4Trap and G4Tet: the furthest of the faces' planes. Positive outside.
template <typename real_t>
__host__ __device__ inline real_t planes_overshoot(const real_t* pl, int n, const Vec3<real_t>& q) {
  real_t s = -kInfinity<real_t>();
  for (int i = 0; i < n; ++i) {
    const real_t* e = pl + 4 * i;
    s = fmax(s, e[0] * q.x + e[1] * q.y + e[2] * q.z - e[3]);
  }
  return s;
}

/// G4EllipticalTube and G4Ellipsoid scale the ellipse to a circle of its smallest semi-axis; from
/// outside the box around the solid counts as well.
template <typename real_t>
__host__ __device__ inline real_t elliptical_tube_safety(const real_t* p, const Vec3<real_t>& q, bool from_inside) {
  const real_t r = fmin(p[0], p[1]);
  const real_t x = q.x * (r / p[0]), y = q.y * (r / p[1]);
  real_t s = fmax(sqrt(x * x + y * y) - r, fabs(q.z) - p[2]);
  if (!from_inside) { s = fmax(s, fmax(fabs(q.x) - p[0], fabs(q.y) - p[1])); }
  return from_inside ? -s : s;
}
template <typename real_t>
__host__ __device__ inline real_t ellipsoid_safety(const real_t* p, const Vec3<real_t>& q, bool from_inside) {
  const real_t r = fmin(fmin(p[0], p[1]), p[2]);
  const real_t zlo = fmax(p[3], -p[2]), zhi = fmin(p[4], p[2]);
  const real_t x = q.x * (r / p[0]), y = q.y * (r / p[1]), z = q.z * (r / p[2]);
  real_t s = fmax(sqrt(x * x + y * y + z * z) - r, fmax(q.z - zhi, zlo - q.z));
  if (!from_inside) {
    // Cut off beyond its middle the solid is narrower than its semi-axes.
    const real_t k = (zlo > real_t(0)) ? zlo / p[2] : (zhi < real_t(0)) ? zhi / p[2] : real_t(0);
    const real_t scale = sqrt((real_t(1) - k) * (real_t(1) + k));
    s = fmax(s, fmax(fabs(q.x) - p[0] * scale, fabs(q.y) - p[1] * scale));
  }
  return from_inside ? -s : s;
}

template <typename real_t>
__host__ __device__ inline real_t elliptical_cone_safety(const real_t* p, const Vec3<real_t>& q, bool from_inside) {
  const real_t a = fmin(p[0], p[1]);
  const real_t h = sqrt(q.x * q.x / (p[0] * p[0]) + q.y * q.y / (p[1] * p[1])) + q.z;
  const real_t s = fmax((h - p[2]) * (a / sqrt(real_t(1) + a * a)), fabs(q.z) - fmin(p[3], p[2]));
  return from_inside ? -s : s;
}

/// G4Paraboloid: from inside the cone through its two rims, from outside a tangent's slope at the point's
/// height, times the radial way.
template <typename real_t>
__host__ __device__ inline real_t paraboloid_safety(const real_t* p, const Vec3<real_t>& q, bool from_inside) {
  const real_t dz = p[0], r1 = p[1], r2 = p[2];
  const real_t rho = sqrt(q.x * q.x + q.y * q.y);
  const real_t sz = fabs(q.z) - dz;
  if (from_inside) {
    const real_t t = (r2 - r1) * real_t(0.5) / dz;
    const real_t s = fmin(-sz, (t * q.z + (r1 + r2) * real_t(0.5) - rho) / sqrt(real_t(1) + t * t));
    return (s < real_t(0.5) * kSurfTolerance<real_t>()) ? real_t(0) : s;
  }
  const real_t k1 = (r2 * r2 - r1 * r1) / real_t(2) / dz, k2 = (r2 * r2 + r1 * r1) / real_t(2);
  const real_t here2 = (q.z - k2) / k1;  // (z - k2) / k1 as it stands there, where the surface has k1 z + k2
  if (here2 < real_t(0)) { return fmax(sz, rho - r2); }
  const real_t here = sqrt(here2);
  if (rho < here) { return sz; }
  const real_t t = real_t(2) * k1 * here;
  return fmax(sz, (rho - here) * fabs(t) / sqrt(real_t(1) + t * t));
}

/// G4Hype's two estimates, to a surface r^2 = r0^2 + tan^2 z^2 from the side of the axis and from the other.
template <typename real_t>
__host__ __device__ inline real_t hype_from_within(real_t r, real_t z, real_t r0, real_t tan2) {
  if (tan2 <= real_t(0)) { return r0 - r; }
  const real_t rh = sqrt(r0 * r0 + z * z * tan2), dz = z * tan2;
  return fabs((r - rh) * rh) / sqrt(rh * rh + dz * dz);
}
template <typename real_t>
__host__ __device__ inline real_t hype_from_without(real_t r, real_t z, real_t r0, real_t tn) {
  if (tn <= real_t(0)) { return r - r0; }
  const real_t tan2 = tn * tn;
  const real_t r1 = sqrt(r0 * r0 + z * z * tan2);
  const real_t z2 = (r * tn + z) / (real_t(1) + tan2);
  const real_t dr = sqrt(r0 * r0 + z2 * z2 * tan2) - r1, dz = z2 - z;
  const real_t len = sqrt(dr * dr + dz * dz);
  return (len <= real_t(0)) ? fabs(r - r1) : fabs((r - r1) * dz) / len;
}
template <typename real_t>
__host__ __device__ inline real_t hype_safety(const real_t* p, const Vec3<real_t>& q, bool from_inside) {
  const real_t half_tol = real_t(0.5) * kSurfTolerance<real_t>();
  const real_t tan_i = fabs(p[2]), tan_o = fabs(p[3]), ti2 = tan_i * tan_i, to2 = tan_o * tan_o;
  const bool hollow = p[0] > real_t(0) || tan_i > real_t(0);
  const real_t z = fabs(q.z), r = sqrt(q.x * q.x + q.y * q.y);
  real_t s;
  if (from_inside) {
    s = fmin(p[4] - z, hype_from_within(r, z, p[1], to2));
    if (hollow) { s = fmin(s, hype_from_without(r, z, p[0], tan_i)); }
  } else {
    const real_t end_i = sqrt(ti2 * p[4] * p[4] + p[0] * p[0]), end_o = sqrt(to2 * p[4] * p[4] + p[1] * p[1]);
    const real_t over = z - p[4];
    if (r < end_o && over > -half_tol && (!hollow || r > end_i)) {
      s = over;  // above an end cap
    } else if (r < end_o && over > -half_tol && over > (end_i - r) * ti2) {
      s = sqrt((end_i - r) * (end_i - r) + over * over);  // nearest to the inner rim
    } else if (r >= end_o && over > -(r - end_o) * to2) {
      s = sqrt((r - end_o) * (r - end_o) + over * over);  // nearest to the outer rim
    } else if (hollow && r * r < ti2 * z * z + p[0] * p[0] + kSurfTolerance<real_t>() * end_i) {
      s = hype_from_within(r, z, p[0], ti2);
    } else {
      s = hype_from_without(r, z, p[1], tan_o);
    }
  }
  return (s < half_tol) ? real_t(0) : s;
}

// ---------------------------------------------------------------- G4Polycone and G4Polyhedra

/// One edge of the polygon in (r, z) that G4Polycone turns about the axis, run through so that the solid
/// lies to its left: its outward normal is (dz, -dr) / length.
template <typename real_t>
struct RzEdge {
  real_t r0, z0, dr, dz, len;
};
template <typename real_t>
__host__ __device__ inline RzEdge<real_t> rz_edge(const real_t* a, int from, const real_t* b, int to, bool turn) {
  RzEdge<real_t> e = turn ? RzEdge<real_t>{b[to], b[0], a[from] - b[to], a[0] - b[0], real_t(0)}
                          : RzEdge<real_t>{a[from], a[0], b[to] - a[from], b[0] - a[0], real_t(0)};
  e.len = sqrt(e.dr * e.dr + e.dz * e.dz);
  return e;
}

/// The squared distance in the plane from (r, z) to the edge, as a segment.
template <typename real_t>
__host__ __device__ inline real_t rz_distance2(const RzEdge<real_t>& e, real_t r, real_t z) {
  const real_t x = r - e.r0, y = z - e.z0;
  const real_t across = (x * e.dz - y * e.dr) / e.len, along = (x * e.dr + y * e.dz) / e.len;
  const real_t past = (along < real_t(0)) ? along : (along > e.len) ? along - e.len : real_t(0);
  return across * across + past * past;
}

/// G4PolyconeSide::Distance: a face counts only from the side asked about, and if it faces away its other
/// half, across the axis, is tried. @p arc is how far the point is outside the wedge, as an angle.
template <typename real_t>
__host__ __device__ inline real_t cone_face_safety(const RzEdge<real_t>& e, real_t rho, real_t z, real_t arc, bool from_inside) {
  for (int k = 0; k < 2; ++k) {
    const real_t x = (k == 0 ? rho : -rho) - e.r0, y = z - e.z0;
    const real_t across = (x * e.dz - y * e.dr) / e.len, along = (x * e.dr + y * e.dz) / e.len;
    if ((from_inside ? -across : across) <= real_t(-0.5) * kSurfTolerance<real_t>()) { continue; }
    const real_t past = (along < real_t(0)) ? along : (along > e.len) ? along - e.len : real_t(0);
    const real_t off = arc * rho;
    return sqrt(across * across + past * past + off * off);
  }
  return kInfinity<real_t>();
}

/// G4PolyhedraSide::Distance with the sides over the full circle: the one side that the point's azimuth
/// falls on and no other, @p x along that side's normal in the plane and @p y along the side. @p th is
/// half a side's width over its distance from the axis.
template <typename real_t>
__host__ __device__ inline real_t flat_face_safety(const RzEdge<real_t>& e, real_t x, real_t y, real_t z, real_t th, bool from_inside) {
  const real_t cx = x - (e.r0 + real_t(0.5) * e.dr), cz = z - (e.z0 + real_t(0.5) * e.dz);  // from the middle of the face
  const real_t across = (cx * e.dz - cz * e.dr) / e.len, along = (cx * e.dr + cz * e.dz) / e.len;
  if ((from_inside ? -across : across) <= real_t(-0.5) * kSurfTolerance<real_t>()) { return kInfinity<real_t>(); }
  const real_t half = real_t(0.5) * e.len, slope = e.dr * th / e.len, width = (e.r0 + real_t(0.5) * e.dr) * th;
  const real_t past = (along < -half) ? along + half : (along > half) ? along - half : real_t(0);
  const real_t beside = fmax(real_t(0), fabs(y) - (width + (along - past) * slope));
  // Beside the face within its height the way to its slanted edge counts, above and below that to its corner.
  const real_t off2 = (past != real_t(0)) ? beside * beside : beside * beside / (real_t(1) + slope * slope);
  return sqrt(across * across + past * past + off2);
}

/// G4VCSGfaceted::DistanceTo: the nearest of the faces that look the right way; the two faces of a wedge
/// have the solid's polygon for an outline (G4PolyPhiFace::Distance).
///
/// The polygon is taken as the program gave it, one edge on each side for each pair of planes. Geant4
/// joins edges that lie on one line; the nearest point is the same.
template <typename real_t>
__host__ __device__ inline real_t polycone_safety(const SolidStore<real_t>& st, const Solid<real_t>& s, const Vec3<real_t>& q, bool from_inside) {
  if (st.aux == nullptr) { return real_t(0); }
  const real_t* const a = st.aux + s.a;
  const bool falling = a[3 * s.b] < a[0], open = !phi_is_full(s.p[1]);
  const real_t rho = sqrt(q.x * q.x + q.y * q.y);
  real_t x = rho, y = real_t(0), th = real_t(0), arc = real_t(0);
  const int sides = (s.type == SolidType::kPolyhedra) ? static_cast<int>(s.p[2] + real_t(0.5)) : 0;
  if (sides > 0 || open) {
    const real_t twopi = units::twopi<real_t>();
    real_t phi = atan2(q.y, q.x) - s.p[0];
    phi -= twopi * floor(phi / twopi);
    if (sides > 0) {
      const real_t step = twopi / real_t(sides);
      int side = static_cast<int>(phi / step);
      if (side >= sides) { side = sides - 1; }
      const real_t mid = s.p[0] + (real_t(side) + real_t(0.5)) * step;
      const real_t c = cos(mid), n = sin(mid);
      x = q.x * c + q.y * n;
      y = q.y * c - q.x * n;
      th = tan(real_t(0.5) * step);
    } else if (phi > s.p[1]) {
      arc = fmin(phi - s.p[1], twopi - phi);
    }
  }
  // The two faces of the wedge: how deep the point is behind each and where it falls in its plane.
  real_t deep[2] = {real_t(0), real_t(0)}, in_r[2] = {real_t(0), real_t(0)};
  real_t rim2[2] = {kInfinity<real_t>(), kInfinity<real_t>()};
  bool on[2] = {false, false};
  if (open) {
    for (int k = 0; k < 2; ++k) {
      const real_t phi = s.p[0] + (k == 0 ? real_t(0) : s.p[1]), c = cos(phi), n = sin(phi);
      const real_t behind = (k == 0) ? q.y * c - q.x * n : q.x * n - q.y * c;
      deep[k] = from_inside ? behind : -behind;
      in_r[k] = q.x * c + q.y * n;
    }
  }
  real_t best = kInfinity<real_t>();
  const auto edge = [&](const RzEdge<real_t>& e) {
    if (e.len <= kSurfTolerance<real_t>()) { return; }  // the same point twice
    if (e.r0 > real_t(0) || e.r0 + e.dr > real_t(0)) {  // along the axis there is no face
      best = fmin(best, sides > 0 ? flat_face_safety(e, x, y, q.z, th, from_inside) : cone_face_safety(e, rho, q.z, arc, from_inside));
    }
    if (open) {
      for (int k = 0; k < 2; ++k) { rim2[k] = fmin(rim2[k], rz_distance2(e, in_r[k], q.z)); }
    }
  };
  edge(rz_edge(a, 1, a, 2, falling));
  for (int i = 0; i < s.b; ++i) {
    const real_t* const lo = a + 3 * i;
    const real_t* const hi = lo + 3;
    edge(rz_edge(lo, 2, hi, 2, falling));
    edge(rz_edge(lo, 1, hi, 1, !falling));
    if (open && hi[0] != lo[0]) {
      const real_t t = (q.z - lo[0]) / (hi[0] - lo[0]);
      for (int k = 0; k < 2; ++k) {
        if (t >= real_t(0) && t <= real_t(1) && in_r[k] >= lo[1] + t * (hi[1] - lo[1]) && in_r[k] <= lo[2] + t * (hi[2] - lo[2])) { on[k] = true; }
      }
    }
  }
  edge(rz_edge(a + 3 * s.b, 1, a + 3 * s.b, 2, !falling));
  if (open) {
    for (int k = 0; k < 2; ++k) {
      if (deep[k] < real_t(-0.5) * kSurfTolerance<real_t>()) { continue; }
      const real_t d = fmax(real_t(0), deep[k]);
      best = fmin(best, on[k] ? d : sqrt(d * d + rim2[k]));
    }
  }
  return (best < real_t(0.5) * kSurfTolerance<real_t>()) ? real_t(0) : best;
}

// ---------------------------------------------------------------- the rest

/// G4TessellatedSolid::DistanceToIn(p): once it has cut the solid into voxels it answers with the way to
/// the box around them, which is 0 for every point in the box, outside the solid or not; the facets'
/// boxes stand out by ten tolerances (G4Voxelizer::BuildVoxelLimits). A solid that is not cut has
/// the distance to its nearest facet. mesh.cuh says which it is, and when the box reaches to the origin.
template <typename real_t>
__host__ __device__ inline real_t mesh_safety_in(const SolidStore<real_t>& st, const Solid<real_t>& s, const Vec3<real_t>& q) {
  if (s.b == 0) { return mesh_safety(st, s, q); }
  const real_t c[3] = {q.x, q.y, q.z};
  real_t d2 = real_t(0);
  for (int k = 0; k < 3; ++k) {
    real_t lo = s.p[3 + k] - s.p[k], hi = s.p[3 + k] + s.p[k];
    if (s.b < 0) { lo = fmin(lo, real_t(0)); hi = fmax(hi, real_t(0)); }
    const real_t d = fmax(real_t(0), fmax(lo - c[k], c[k] - hi) - real_t(10) * kSurfTolerance<real_t>());
    d2 += d * d;
  }
  return sqrt(d2);
}

/// Inside the box of a voxel grid: the way to the nearest wall of the point's own cell. For Geant4 each
/// cell is a volume, and in the regular navigation of a phantom the cell's box answers
/// (G4RegularNavigation::ComputeSafety), also where the next cell has the same material.
///
/// Every step in a phantom asks this, so it divides once. Lengths are counted in 1/n of a millimetre, n the
/// cells along the axis: a cell is then as wide as the whole grid. Single precision finds the nearest wall
/// to within one, and where it was the other wall of the cell, the remainder says so.
template <typename real_t>
__host__ __device__ inline real_t grid_cell_safety(const real_t* p, const Vec3<real_t>& q) {
  const real_t c[3] = {q.x, q.y, q.z};
  real_t least = kInfinity<real_t>(), cells = real_t(1);
  for (int k = 0; k < 3; ++k) {
    const real_t from = c[k] + p[k], size = real_t(2) * p[k];
    if (!(from > real_t(0) && from < size)) { return real_t(0); }
    const int count = static_cast<int>(p[3 + k] + real_t(0.5));
    const real_t n = static_cast<real_t>(count < 1 ? 1 : count);
    const int wall = static_cast<int>(static_cast<float>(from) / static_cast<float>(size) * static_cast<float>(n) + 0.5f);
    real_t d = fabs(from * n - static_cast<real_t>(wall) * size);
    if (d > p[k]) { d = fabs(size - d); }
    if (d * cells < least * n) { least = d; cells = n; }
  }
  return least / cells;
}

/// Every solid that is not composed of others, from outside and from inside. Two functions of their own,
/// called and not repeated in each place that asks: the safety stands in every stepping kernel, and the
/// boolean's functions below call themselves, so what they hold is paid for on the stack at each level.
template <typename real_t>
__host__ __device__ __noinline__ inline real_t plain_safety(const SolidStore<real_t>& st, const Solid<real_t>& s, const Vec3<real_t>& q,
                                                            bool from_inside) {
  const real_t* const p = s.p;
  real_t d = real_t(0);
  switch (s.type) {
    case SolidType::kBox: return from_inside ? box_safety_out(p, q) : box_safety_in(p, q);
    case SolidType::kCons: return from_inside ? cons_safety_out(p, q) : cons_safety_in(p, q);
    case SolidType::kTrd: return from_inside ? trd_safety_out(p, q) : trd_safety_in(p, q);
    case SolidType::kTubs: d = cone_section_safety(p[0], p[1], p[0], p[1], p[2], p[3], p[4], q, from_inside); break;
    case SolidType::kConeSection: d = cone_section_safety(p[0], p[1], p[2], p[3], p[4], p[5], p[6], q, from_inside); break;
    case SolidType::kOrb: d = from_inside ? p[0] - sqrt(dot(q, q)) : sqrt(dot(q, q)) - p[0]; break;
    case SolidType::kSphere: d = sphere_safety(p, q, from_inside); break;
    case SolidType::kTorus: d = torus_safety(p, q, from_inside); break;
    case SolidType::kPara: {
      real_t pl[24];
      const real_t over = planes_overshoot(pl, para_planes(p, pl), q);
      d = from_inside ? -over : over;
      break;
    }
    case SolidType::kTrap:
    case SolidType::kTet: {
      if (st.aux == nullptr) { break; }
      const real_t over = planes_overshoot(st.aux + s.a, s.b, q);
      d = from_inside ? -over : over;
      break;
    }
    case SolidType::kEllipticalTube: d = elliptical_tube_safety(p, q, from_inside); break;
    case SolidType::kEllipsoid: d = ellipsoid_safety(p, q, from_inside); break;
    case SolidType::kEllipticalCone: d = elliptical_cone_safety(p, q, from_inside); break;
    case SolidType::kParaboloid: d = paraboloid_safety(p, q, from_inside); break;
    case SolidType::kHype: d = hype_safety(p, q, from_inside); break;
    case SolidType::kPolycone:
    case SolidType::kPolyhedra: d = polycone_safety(st, s, q, from_inside); break;
    case SolidType::kMesh: d = from_inside ? mesh_safety(st, s, q) : mesh_safety_in(st, s, q); break;
    case SolidType::kVoxelGrid:
      // From outside the box, and past its wall - a cell that is not there, or one that the volume asking
      // outranks - again the cell's walls: beyond them the grid may own the space.
      d = from_inside ? grid_cell_safety(p, q) : box_safety_in(p, q);
      if (!from_inside && d <= real_t(0)) { d = grid_cell_safety(p, q); }
      break;
    default: break;
  }
  return fmax(real_t(0), d);
}

/// `inside` for the boolean's rules, with Geant4's own band: half a tolerance outside a face is still
/// on it. Out of line for the same reason as plain_safety.
template <typename real_t>
__host__ __device__ __noinline__ inline bool operand_holds(const SolidStore<real_t>& st, const Solid<real_t>& s, const Vec3<real_t>& q) {
  return inside(st, s, q, real_t(0.5) * kSurfTolerance<real_t>());
}

template <typename real_t>
__host__ __device__ inline bool is_boolean(const Solid<real_t>& s) {
  return s.type == SolidType::kUnion || s.type == SolidType::kSubtraction || s.type == SolidType::kIntersection;
}

/// True where the solid's two numbers also say on which side the point is: DistanceToIn(p) is zero in
/// the solid and DistanceToOut(p) is zero outside it. Not so in Geant4 for a phi cut, a tube of hyperbolas
/// or a polycone, to name three.
template <typename real_t>
__host__ __device__ inline bool safety_tells_side(const Solid<real_t>& s, bool from_inside) {
  switch (s.type) {
    case SolidType::kBox:
    case SolidType::kCons:
    case SolidType::kTrd:
    case SolidType::kOrb:
    case SolidType::kPara:
    case SolidType::kTrap:
    case SolidType::kTet: return true;
    case SolidType::kTubs: return phi_is_full(s.p[4]);
    case SolidType::kUnion:
    case SolidType::kSubtraction: return from_inside;  // boolean_safety says zero outside
    default: return false;
  }
}

/// True if @p q is in the operand @p c, whose own number from that side is @p d. `inside` is asked only
/// where the number does not say it: it goes through the whole tree below, at every level again.
template <typename real_t>
__host__ __device__ inline bool operand_has(const SolidStore<real_t>& st, const Solid<real_t>& c, const Vec3<real_t>& q, real_t d, bool from_inside) {
  if (safety_tells_side(c, from_inside)) { return from_inside ? d > real_t(0) : d <= real_t(0.5) * kSurfTolerance<real_t>(); }
  return operand_holds(st, c, q);
}

/// G4UnionSolid, G4SubtractionSolid and G4IntersectionSolid: which operand answers, and from which side.
///
/// `inside` counts the surface as inside, where Geant4 has a third answer; the two differ only within
/// 1e-9 mm of an operand's face.
///
/// CALLS ITSELF, once for each boolean on the way down, at most kMaxBooleanDepth deep. All that is large
/// is in functions of their own.
template <typename real_t>
__host__ __device__ __noinline__ inline real_t boolean_safety(const SolidStore<real_t>& st, const Solid<real_t>& s, const Vec3<real_t>& q,
                                                              bool from_inside) {
  const bool subtraction = s.type == SolidType::kSubtraction, both_out = from_inside && !subtraction;
  real_t d[2] = {real_t(0), real_t(0)};
  bool in[2] = {false, false};
  for (int k = 0; k < 2; ++k) {
    const Solid<real_t>& c = st.solids[k == 0 ? s.a : s.b];
    const Vec3<real_t> v = (c.xform >= 0 && st.xforms != nullptr) ? to_local(st.xforms[c.xform], q) : q;
    // The way out of the solid leads out of the first operand and, of a subtraction, into the second.
    const bool out = from_inside != (subtraction && k == 1);
    d[k] = is_boolean(c) ? boolean_safety(st, c, v, out) : plain_safety(st, c, v, out);
    // A union from outside and an intersection from inside ask both and take the less.
    if (s.type == SolidType::kUnion ? !from_inside : both_out) { continue; }
    in[k] = operand_has(st, c, q, d[k], out);
    if (subtraction && k == 0 && !in[0]) { return from_inside ? real_t(0) : d[0]; }
  }
  if (s.type == SolidType::kUnion) {
    return from_inside ? fmax(in[0] ? d[0] : real_t(0), in[1] ? d[1] : real_t(0)) : fmin(d[0], d[1]);
  }
  if (subtraction) {
    if (from_inside) { return in[1] ? real_t(0) : fmin(d[0], d[1]); }
    return in[1] ? d[1] : d[0];
  }
  return in[0] == in[1] ? fmin(d[0], d[1]) : in[0] ? d[1] : d[0];
}

/// DistanceToOut(p) of 11.1.1, @p q in the solid's own frame.
template <typename real_t>
__host__ __device__ inline real_t safety_out(const SolidStore<real_t>& st,
                                             const Solid<real_t>& s, const Vec3<real_t>& q) {
  if (s.type == SolidType::kBox) { return box_safety_out(s.p, q); }
  return is_boolean(s) ? boolean_safety(st, s, q, true) : plain_safety(st, s, q, true);
}

/// DistanceToIn(p) of 11.1.1, @p q in the solid's own frame.
template <typename real_t>
__host__ __device__ inline real_t safety_in(const SolidStore<real_t>& st,
                                            const Solid<real_t>& s, const Vec3<real_t>& q) {
  if (s.type == SolidType::kBox) { return box_safety_in(s.p, q); }
  return is_boolean(s) ? boolean_safety(st, s, q, false) : plain_safety(st, s, q, false);
}

/// The way to the daughters of @p v, or to the walls of a slice: G4VoxelSafety, G4ParameterisedNavigation and G4NormalNavigation. A function of its own,
/// for a program asks for the safety in several places.
/// @param here  the point in the frame of @p v
/// @param out   the way out of @p v
template <typename real_t>
__host__ __device__ __noinline__ inline real_t daughters_safety(const Geometry<real_t>& g, const Volume<real_t>& v, const Vec3<real_t>& p, const Vec3<real_t>& here,
                                                                real_t out, real_t most) {
  const int* const own = g.daughter + v.daughters;
  const auto ask = [&](int i) {
    const Volume<real_t>& u = g.volumes[own[i]];
    return safety_in(g.store, u.solid, to_local(u.xform, p));
  };
  const real_t x[3] = {here.x, here.y, here.z};
  if (v.slices >= 0 && v.copies) { return copies_safety(g.slices, v.slices, x, ask); }
  if (v.slices == kAlwaysOnWall) { return real_t(0); }
  if (v.slices >= 0) {
    if (out <= real_t(0.5) * kSurfTolerance<real_t>()) { return real_t(0); }  // on its own wall G4VoxelSafety asks nobody
    SeenDaughters seen;
    return placed_safety<0>(g.slices, v.slices, x, real_t(0), out, most, seen, ask);
  }
  real_t s = out;
  for (int i = v.n_daughters - 1; i >= 0; --i) { s = fmin(s, ask(i)); }
  return s;
}

/// Safety within volume @p vol: G4Navigator::ComputeSafety, the way out of the volume or into a daughter,
/// whichever is less.
///
/// In a scene of layers the volumes asked are those that could take over somewhere in this one: all that
/// outrank it. Where every volume names its mother they are the daughters alone, as in Geant4, and the
/// others are not only superfluous. A sister never comes nearer than the volume's own wall, but its
/// DistanceToIn(p) may say so: a triangle mesh answers 0 for every point in its bounding box, a box that
/// touches a sphere from within says less than the sphere does.
///
/// @param most  the length beyond which the caller has no use for the answer (pMaxLength). Where Geant4 looks through its slices it stops there, and the
///              answer may be longer than the way to a daughter.
template <typename real_t>
__host__ __device__ inline real_t compute_safety(const Geometry<real_t>& g, int vol,
                                                 const Vec3<real_t>& p,
                                                 real_t most = real_t(1e30)) {
  if (vol < 0) { return real_t(0); }
  const Volume<real_t>& v = g.volumes[vol];
#ifndef __CUDA_ARCH__
  // A Geometry put together by hand that forgets the two tables would get another answer than Geant4's, and nothing would say so. The engine's own are
  // looked at before the upload (FlatScene::lost_table).
  if ((v.n_daughters > 0 && g.daughter == nullptr) || (v.slices >= 0 && g.slices.header == nullptr)) {
    std::printf("FATAL: compute_safety: volume %d has daughters or slices, and the Geometry was given no Geometry::daughter or ::slices\n", vol);
    std::exit(2);
  }
#endif
  const Vec3<real_t> here = to_local(v.xform, p);
  real_t s = safety_out(g.store, v.solid, here);
  if (v.n_daughters >= 0 && g.daughter != nullptr) { return fmax(real_t(0), fmin(s, daughters_safety(g, v, p, here, s, most))); }
  // By the highest layer that the other volume has anywhere, as step_to_boundary: of a grid whose classes
  // have layers of their own, some cells may come first where the volume's own layer does not.
  const long long own = v.mother == kNoMother ? volume_rank_at(g, vol, p) : 0;
  for (int i = 0; i < g.n_volumes; ++i) {
    const Volume<real_t>& u = g.volumes[i];
    if (i == vol || (v.mother == kNoMother ? !could_outrank(g, i, own) : u.mother != vol)) { continue; }
    s = fmin(s, safety_in(g.store, u.solid, to_local(u.xform, p)));
  }
  return fmax(real_t(0), s);
}

}  // namespace g4gpu::geom
