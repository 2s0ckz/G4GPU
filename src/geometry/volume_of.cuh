// The volume of a solid, in mm^3.
//
// Needed to turn an energy deposit into a dose, which is the one place a geometric quantity
// feeds directly into a reported physics number - example B1's answer is edep divided by the
// mass of Shape2, and a 1% error in that volume is a 1% error in the dose.
//
// Closed forms where they exist. Monte Carlo integration where they do not, which is every
// boolean solid: a subtraction has no analytic
// volume, and estimating one by subtracting the operands' volumes is wrong whenever they only
// partly overlap. The estimator reports its own statistical uncertainty so that a caller can
// see when it is not good enough, rather than being handed a number with no error bar.
#pragma once
#include <cmath>
#include "core/rng.cuh"
#include "geometry/solids.cuh"

namespace g4gpu::geom {

/// A box, in the solid's own frame, that contains all of it.
template <typename real_t>
struct SolidBox {
  real_t lo[3], hi[3];
};

/// How much farther from the axis a polyhedra's corners are than the middle of its faces.
template <typename real_t>
__host__ inline real_t corner_factor(const Solid<real_t>& s) {
  const real_t turn = phi_is_full(s.p[1]) ? units::twopi<real_t>() : s.p[1];
  return real_t(1) / cos(real_t(0.5) * turn / s.p[2]);
}

/// Closed-form volume, or a negative number when there is not one.
template <typename real_t>
__host__ inline real_t analytic_volume(const Solid<real_t>& s) {
  const real_t* p = s.p;
  const real_t pi = units::pi<real_t>();
  const real_t twopi = units::twopi<real_t>();
  switch (s.type) {
    case SolidType::kMesh:
      // Computed on the host when the mesh was closed, by the divergence theorem: exact for a
      // closed mesh, and cheaper and more accurate than sampling it. See geometry/bvh_build.hh.
      return s.p[6];
    case SolidType::kBox:
    case SolidType::kVoxelGrid:   // a box that happens to hold a material per cell
      return real_t(8) * p[0] * p[1] * p[2];
    case SolidType::kTrd:
      // The prismatoid formula: (h/3)(A1 + A2 + sqrt(A1 A2)) does not apply, because the
      // cross-section is a rectangle whose sides vary independently. Integrating
      // 4 x(z) y(z) over z gives this.
      return (real_t(2) * p[4] / real_t(3))
             * (real_t(4) * p[0] * p[2] + real_t(4) * p[1] * p[3]
                + real_t(2) * (p[0] * p[3] + p[1] * p[2]));
    case SolidType::kCons: {
      // Solid cone frustum, full phi: integral of pi r(z)^2.
      const real_t r1 = p[0], r2 = p[1], dz = p[2];
      return (pi * real_t(2) * dz / real_t(3)) * (r1 * r1 + r1 * r2 + r2 * r2);
    }
    case SolidType::kTubs: {
      const real_t frac = p[4] / twopi;
      return frac * pi * (p[1] * p[1] - p[0] * p[0]) * real_t(2) * p[2];
    }
    case SolidType::kConeSection: {
      const real_t frac = p[6] / twopi;
      const real_t dz = p[4];
      const real_t outer = (pi * real_t(2) * dz / real_t(3))
                           * (p[1] * p[1] + p[1] * p[3] + p[3] * p[3]);
      const real_t inner = (pi * real_t(2) * dz / real_t(3))
                           * (p[0] * p[0] + p[0] * p[2] + p[2] * p[2]);
      return frac * (outer - inner);
    }
    case SolidType::kOrb:
      return (real_t(4) / real_t(3)) * pi * p[0] * p[0] * p[0];
    case SolidType::kSphere: {
      // Integral over the phi wedge and theta band of r^2 sin(theta) dr dtheta dphi.
      const real_t r3 = (p[1] * p[1] * p[1] - p[0] * p[0] * p[0]) / real_t(3);
      const real_t dcos = cos(p[4]) - cos(p[4] + p[5]);
      return p[3] * r3 * dcos;
    }
    case SolidType::kTorus: {
      const real_t frac = p[4] / twopi;
      // 2 pi^2 R (rmax^2 - rmin^2), from Pappus' theorem.
      return frac * real_t(2) * pi * pi * p[2] * (p[1] * p[1] - p[0] * p[0]);
    }
    case SolidType::kEllipticalTube:
      return pi * p[0] * p[1] * real_t(2) * p[2];
    case SolidType::kEllipsoid: {
      // Integral of pi a b (1 - z^2/c^2) between the two z cuts.
      const real_t a = p[0], b = p[1], c = p[2];
      const real_t z1 = fmax(p[3], -c), z2 = fmin(p[4], c);
      if (z2 <= z1) { return real_t(0); }
      const auto f = [&](real_t z) { return z - z * z * z / (real_t(3) * c * c); };
      return pi * a * b * (f(z2) - f(z1));
    }
    case SolidType::kEllipticalCone: {
      // x^2/a^2 + y^2/b^2 = (zmax - z)^2, so the cross-section area is pi a b (zmax - z)^2.
      const real_t a = p[0], b = p[1], zm = p[2], zc = p[3];
      const auto f = [&](real_t z) {
        const real_t u = zm - z;
        return -u * u * u / real_t(3);
      };
      return pi * a * b * (f(zc) - f(-zc));
    }
    case SolidType::kParaboloid: {
      // r^2 = k1 z + k2; the cross-section area is pi r^2, linear in z, so the mean of the
      // end areas times the length.
      const real_t dz = p[0];
      return pi * (p[1] * p[1] + p[2] * p[2]) * dz;
    }
    case SolidType::kPara: return real_t(8) * p[0] * p[1] * p[2];  // a sheared box
    case SolidType::kHype: {
      // Between two z planes r^2 = r0^2 + tan^2 z^2, outside and, if there is one, inside.
      const auto f = [&](real_t r0, real_t t) { return real_t(2) * pi * p[4] * (r0 * r0 + t * t * p[4] * p[4] / real_t(3)); };
      return f(p[1], p[3]) - (quadric_of(s).has_inner ? f(p[0], p[2]) : real_t(0));
    }
    default:
      return real_t(-1);
  }
}

/// The volume of a polycone or a polyhedra: a section is a frustum of the cross-section's shape, and that grows with the square of the radius.
/// By 4,000,000 points until 2026-12-25, in a cube that a polyhedra of 3 or 4 sides reaches out of: 15% and 4% too little mass for a flat one,
/// and its dose too high by as much (docs/RISK.md V1268).
template <typename real_t>
__host__ inline real_t sections_volume(const SolidStore<real_t>& st, const Solid<real_t>& s) {
  if (st.aux == nullptr) { return real_t(0); }
  const real_t turn = phi_is_full(s.p[1]) ? units::twopi<real_t>() : s.p[1];
  // The area at radius 1: of a sector of the circle, or of the triangles whose height it is.
  const real_t area = s.type == SolidType::kPolyhedra ? s.p[2] * tan(real_t(0.5) * turn / s.p[2]) : real_t(0.5) * turn;
  real_t v = real_t(0);
  for (int i = 0; i < s.b; ++i) {
    const real_t* const a = st.aux + s.a + 3 * i;
    const auto square = [&](int k) { return a[k] * a[k] + a[k] * a[k + 3] + a[k + 3] * a[k + 3]; };
    v += area * fabs(a[3] - a[0]) / real_t(3) * (square(2) - square(1));
  }
  return v;
}

/// Calls @p see with each corner that the planes of a trap or a tet have on plane @p i.
template <typename real_t, typename See>
__host__ inline void corners_on(const real_t* pl, int n, int i, const See& see) {
  real_t size = real_t(0);
  for (int j = 0; j < n; ++j) { size = fmax(size, fabs(pl[4 * j + 3])); }
  const auto normal = [&](int j) { return Vec3<real_t>{pl[4 * j], pl[4 * j + 1], pl[4 * j + 2]}; };
  for (int j = 0; j < n; ++j) {
    for (int k = j + 1; k < n; ++k) {
      if (j == i || k == i) { continue; }
      const Vec3<real_t> a = normal(i), b = normal(j), c = normal(k);
      const real_t det = dot(a, cross(b, c));
      if (fabs(det) < real_t(1e-9)) { continue; }
      const Vec3<real_t> x = (real_t(1) / det) * (pl[4 * i + 3] * cross(b, c) + pl[4 * j + 3] * cross(c, a) + pl[4 * k + 3] * cross(a, b));
      if (planes_inside(pl, n, x, real_t(1e-9) * size)) { see(x); }
    }
  }
}

/// The volume of what the planes of a trap or a tet have between them, unit normals outwards: a third of each face's area times its distance from the origin.
/// The corners of a face are the points where two others meet it and no plane cuts them off.
template <typename real_t>
__host__ inline real_t planes_volume(const real_t* pl, int n) {
  constexpr int kMost = 6;
  if (n > kMost) { return real_t(-1); }
  real_t v = real_t(0);
  for (int i = 0; i < n; ++i) {
    const Vec3<real_t> a{pl[4 * i], pl[4 * i + 1], pl[4 * i + 2]};
    const Vec3<real_t> u = normalize(cross(fabs(a.x) < real_t(0.7) ? Vec3<real_t>{1, 0, 0} : Vec3<real_t>{0, 1, 0}, a)), w = cross(a, u);
    real_t at[kMost * kMost][2], angle[kMost * kMost], cx = real_t(0), cy = real_t(0);
    int m = 0;
    corners_on(pl, n, i, [&](const Vec3<real_t>& x) {
      at[m][0] = dot(x, u);
      at[m][1] = dot(x, w);
      cx += at[m][0];
      cy += at[m][1];
      ++m;
    });
    if (m < 3) { continue; }
    cx /= real_t(m);
    cy /= real_t(m);
    for (int j = 0; j < m; ++j) { angle[j] = atan2(at[j][1] - cy, at[j][0] - cx); }
    real_t area = real_t(0);
    for (int j = 0; j < m; ++j) {  // the triangle to the next corner round the middle; the same corner twice is one of no area
      int next = j;
      real_t gap = kInfinity<real_t>();
      for (int k = 0; k < m; ++k) {
        real_t g = angle[k] - angle[j];
        if (g < real_t(0) || (g == real_t(0) && k <= j)) { g += units::twopi<real_t>(); }
        if (k != j && g < gap) { gap = g; next = k; }
      }
      area += real_t(0.5) * ((at[j][0] - cx) * (at[next][1] - cy) - (at[j][1] - cy) * (at[next][0] - cx));
    }
    v += area * pl[4 * i + 3] / real_t(3);
  }
  return v;
}

/// Monte Carlo volume, with the statistical uncertainty in @p rel_error.
///
/// @param b  a box that contains the solid. The tighter it is the smaller the error: in a cube a plate of 300 x 300 x 1 mm with a hole was 1.2% off.
template <typename real_t>
__host__ inline real_t sampled_volume(const SolidStore<real_t>& st, const Solid<real_t>& s,
                                      const SolidBox<real_t>& b, real_t& rel_error,
                                      int n_samples = 4000000) {
  Philox<real_t> rng(0x5EEDu, 0u);
  long long hits = 0;
  for (int i = 0; i < n_samples; ++i) {
    const real_t x = rng.uniform(), y = rng.uniform(), z = rng.uniform();
    const Vec3<real_t> q{b.lo[0] + x * (b.hi[0] - b.lo[0]), b.lo[1] + y * (b.hi[1] - b.lo[1]), b.lo[2] + z * (b.hi[2] - b.lo[2])};
    if (inside(st, s, q)) { ++hits; }
  }
  const real_t box = (b.hi[0] - b.lo[0]) * (b.hi[1] - b.lo[1]) * (b.hi[2] - b.lo[2]);
  const real_t f = static_cast<real_t>(hits) / static_cast<real_t>(n_samples);
  rel_error = (hits > 0) ? sqrt((real_t(1) - f) / static_cast<real_t>(hits)) : real_t(1);
  return f * box;
}

/// A bound on each *coordinate* of any point the solid contains: |x|, |y| and |z| are all at
/// most this. Used to size the axis-aligned sampling box below.
///
/// **Not a bounding radius.** A box of (30, 40, 50) returns 50 and reaches 71.4 mm from its
/// origin at the corner. Anything that wants a bounding sphere - a navigator that skips a
/// volume whose sphere excludes the point, say - must multiply by sqrt(3); `to_local` is a
/// rotation about `xform.trans` and so preserves length, which makes a local sphere of radius
/// R exactly a world sphere of radius R about the placement.
///
/// The contract is checked in `tests/test_solids.cu`, over all thirty solids the oracle
/// covers, which is worth having because two of the cases below are admitted guesses. It also
/// prints the measured |p|/extent ratio: the worst is 1.364 (a Trd), so sqrt(3) = 1.732 has
/// room, and the Trap and Tet bounds are 4x and 2.4x looser than they need to be.
template <typename real_t>
__host__ inline real_t solid_half_extent(const SolidStore<real_t>& st, const Solid<real_t>& s) {
  const real_t* p = s.p;
  switch (s.type) {
    case SolidType::kMesh:
      // The bounding box, offset from the solid's origin: p[0..2] are its half-extents and
      // p[3..5] its centre, so this is the farthest corner.
      return fmax(fabs(p[3]) + p[0], fmax(fabs(p[4]) + p[1], fabs(p[5]) + p[2]));
    case SolidType::kBox:
    case SolidType::kVoxelGrid:
      // A voxel grid IS a box as far as any bound is concerned: p[0..2] are its half extent
      // and every cell is inside it. Leaving it out - which is how it was for the whole life
      // of the type - dropped it through to the `default` below, which returns ZERO, and a
      // bound of zero is not conservative in either direction. What that silently broke:
      //
      //   * same-layer overlap detection. Its cheap first stage compares centre separation
      //     against the sum of the two bounding radii, so a phantom with radius 0 only
      //     registered when the other volume's centre was nearly on top of its own. Reported
      //     as the check "only firing if there is substantial overlap", which is what a test
      //     that can only see the middle of a volume looks like from outside.
      //   * the mass of anything scored on a grid, because solid_volume falls back to
      //     sampling a box of this size and a box of side zero has no volume. A dose is
      //     energy over mass.
      //   * the camera's idea of how large the scene is, so a phantom framed the view around
      //     everything except itself.
      return fmax(p[0], fmax(p[1], p[2]));
    case SolidType::kTrd:
      return fmax(fmax(p[0], p[1]), fmax(fmax(p[2], p[3]), p[4]));
    case SolidType::kCons:
      return fmax(fmax(p[0], p[1]), p[2]);
    case SolidType::kTet:
    case SolidType::kTrap:
    case SolidType::kPara: {
      // Bound from the plane offsets: no vertex can be farther than the largest offset
      // divided by the smallest normal component, and the offsets themselves are a safe
      // over-estimate for a unit-normal plane set.
      real_t e = real_t(0);
      if (s.type == SolidType::kPara) {
        return (fabs(p[0]) + fabs(p[1]) + fabs(p[2]))
               * (real_t(1) + fabs(p[3]) + fabs(p[4]) + fabs(p[5]));
      }
      if (st.aux != nullptr) {
        for (int i = 0; i < s.b; ++i) { e = fmax(e, fabs(st.aux[s.a + 4 * i + 3])); }
      }
      return e * real_t(4);  // a plane offset bounds the inradius, not the circumradius
    }
    case SolidType::kUnion:
    case SolidType::kSubtraction:
    case SolidType::kIntersection: {
      if (st.solids == nullptr) { return real_t(0); }
      const real_t ea = solid_half_extent(st, st.solids[s.a]);
      const real_t eb = solid_half_extent(st, st.solids[s.b]);
      real_t off = real_t(0);
      const Solid<real_t>& rhs = st.solids[s.b];
      if (rhs.xform >= 0 && st.xforms != nullptr) {
        const Vec3<real_t>& t = st.xforms[rhs.xform].trans;
        off = sqrt(dot(t, t));
      }
      return fmax(ea, eb + off);
    }
    case SolidType::kPolycone:
    case SolidType::kPolyhedra: {
      real_t e = real_t(0);
      if (st.aux != nullptr) {
        for (int i = 0; i <= s.b; ++i) {
          e = fmax(e, fabs(st.aux[s.a + 3 * i]));      // |z|
          e = fmax(e, fabs(st.aux[s.a + 3 * i + 2]));  // rmax
        }
      }
      // A polyhedra's corners are farther out than its faces, twice as far with 3 sides. It was 1.2 times for each until 2026-12-25 (docs/RISK.md V1268).
      return e * (s.type == SolidType::kPolyhedra ? corner_factor(s) : real_t(1));
    }
    default: {
      // Curved solids: the bounding radius already computed for the safety estimate.
      const real_t* q = s.p;
      switch (s.type) {
        case SolidType::kTubs:           return fmax(q[1], q[2]);
        case SolidType::kConeSection:    return fmax(fmax(q[1], q[3]), q[4]);
        case SolidType::kOrb:            return q[0];
        case SolidType::kSphere:         return q[1];
        case SolidType::kTorus:          return q[2] + q[1];
        case SolidType::kEllipticalTube: return fmax(fmax(q[0], q[1]), q[2]);
        case SolidType::kEllipsoid:      return fmax(fmax(q[0], q[1]), q[2]);
        case SolidType::kEllipticalCone:
          return fmax(fmax(q[0], q[1]) * (q[2] + q[3]), q[3]);
        case SolidType::kParaboloid:     return fmax(fmax(q[1], q[2]), q[0]);
        case SolidType::kHype:
          return fmax(q[1] + fabs(q[3]) * q[4], q[4]);
        default: return real_t(0);
      }
    }
  }
}

/// The box round a solid; the operands of a boolean are taken one by one. For a sphere it is the whole ball's, whatever is cut out of it.
template <typename real_t>
__host__ inline SolidBox<real_t> solid_box(const SolidStore<real_t>& st, const Solid<real_t>& s) {
  const real_t* const p = s.p;
  const auto about = [](real_t x, real_t y, real_t z) { return SolidBox<real_t>{{-x, -y, -z}, {x, y, z}}; };
  switch (s.type) {
    case SolidType::kBox:
    case SolidType::kVoxelGrid: return about(p[0], p[1], p[2]);
    case SolidType::kTrd: return about(fmax(p[0], p[1]), fmax(p[2], p[3]), p[4]);
    case SolidType::kCons: return about(fmax(p[0], p[1]), fmax(p[0], p[1]), p[2]);
    case SolidType::kTubs: return about(p[1], p[1], p[2]);
    case SolidType::kConeSection: return about(fmax(p[1], p[3]), fmax(p[1], p[3]), p[4]);
    case SolidType::kTorus: return about(p[2] + p[1], p[2] + p[1], p[1]);
    case SolidType::kEllipticalTube: return about(p[0], p[1], p[2]);
    case SolidType::kEllipsoid: {
      SolidBox<real_t> b = about(p[0], p[1], p[2]);
      b.lo[2] = fmin(fmax(p[3], -p[2]), p[2]);
      b.hi[2] = fmax(b.lo[2], fmin(p[4], p[2]));
      return b;
    }
    case SolidType::kEllipticalCone: return about(p[0] * (p[2] + p[3]), p[1] * (p[2] + p[3]), p[3]);
    case SolidType::kHype: {
      const real_t r = sqrt(p[1] * p[1] + p[3] * p[3] * p[4] * p[4]);
      return about(r, r, p[4]);
    }
    case SolidType::kPara: return about(p[0] + p[1] * fabs(p[3]) + p[2] * fabs(p[4]), p[1] + p[2] * fabs(p[5]), p[2]);
    case SolidType::kTrap:
    case SolidType::kTet: {
      if (st.aux == nullptr) { break; }
      const real_t beyond = kInfinity<real_t>();  // not `far`: windows.h makes that word empty, and the viewer includes it
      SolidBox<real_t> b{{beyond, beyond, beyond}, {-beyond, -beyond, -beyond}};
      for (int i = 0; i < s.b; ++i) {
        corners_on(st.aux + s.a, s.b, i, [&b](const Vec3<real_t>& x) {
          const real_t at[3] = {x.x, x.y, x.z};
          for (int k = 0; k < 3; ++k) {
            b.lo[k] = fmin(b.lo[k], at[k]);
            b.hi[k] = fmax(b.hi[k], at[k]);
          }
        });
      }
      return b;
    }
    case SolidType::kParaboloid: return about(fmax(p[1], p[2]), fmax(p[1], p[2]), p[0]);
    case SolidType::kMesh: {
      SolidBox<real_t> b;
      for (int k = 0; k < 3; ++k) { b.lo[k] = p[3 + k] - p[k]; b.hi[k] = p[3 + k] + p[k]; }
      return b;
    }
    case SolidType::kPolycone:
    case SolidType::kPolyhedra: {
      if (st.aux == nullptr) { break; }
      real_t r = real_t(0), low = kInfinity<real_t>(), high = -kInfinity<real_t>();
      for (int i = 0; i <= s.b; ++i) {
        const real_t* const a = st.aux + s.a + 3 * i;
        low = fmin(low, a[0]);
        high = fmax(high, a[0]);
        r = fmax(r, a[2]);
      }
      if (s.type == SolidType::kPolyhedra) { r *= corner_factor(s); }
      return SolidBox<real_t>{{-r, -r, low}, {r, r, high}};
    }
    case SolidType::kUnion:
    case SolidType::kSubtraction:
    case SolidType::kIntersection: {
      if (st.solids == nullptr) { break; }
      SolidBox<real_t> a = placed_box(st, st.solids[s.a]);
      if (s.type == SolidType::kSubtraction) { return a; }
      const SolidBox<real_t> b = placed_box(st, st.solids[s.b]);
      const bool both = s.type == SolidType::kIntersection;
      for (int k = 0; k < 3; ++k) {
        a.lo[k] = both ? fmax(a.lo[k], b.lo[k]) : fmin(a.lo[k], b.lo[k]);
        a.hi[k] = fmax(a.lo[k], both ? fmin(a.hi[k], b.hi[k]) : fmax(a.hi[k], b.hi[k]));
      }
      return a;
    }
    default: break;
  }
  const real_t e = solid_half_extent(st, s);
  return about(e, e, e);
}

/// The same in the frame of the boolean that has the solid as an operand.
template <typename real_t>
__host__ inline SolidBox<real_t> placed_box(const SolidStore<real_t>& st, const Solid<real_t>& s) {
  const SolidBox<real_t> b = solid_box(st, s);
  if (s.xform < 0 || st.xforms == nullptr) { return b; }
  const Transform<real_t>& x = st.xforms[s.xform];
  const real_t trans[3] = {x.trans.x, x.trans.y, x.trans.z};
  SolidBox<real_t> r;
  for (int k = 0; k < 3; ++k) {
    r.lo[k] = r.hi[k] = trans[k];
    for (int m = 0; m < 3; ++m) {  // the matrix takes the parent's frame to the solid's
      const real_t n = x.identity ? real_t(m == k ? 1 : 0) : x.rot[3 * m + k];
      r.lo[k] += n * (n > real_t(0) ? b.lo[m] : b.hi[m]);
      r.hi[k] += n * (n > real_t(0) ? b.hi[m] : b.lo[m]);
    }
  }
  return r;
}

/// Volume of a solid, mm^3. Closed form where one exists, Monte Carlo otherwise.
template <typename real_t>
__host__ inline real_t solid_volume(const SolidStore<real_t>& st, const Solid<real_t>& s) {
  const real_t v = analytic_volume(s);
  if (v >= real_t(0)) { return v; }
  if (s.type == SolidType::kPolycone || s.type == SolidType::kPolyhedra) { return sections_volume(st, s); }
  if ((s.type == SolidType::kTrap || s.type == SolidType::kTet) && st.aux != nullptr) { return planes_volume(st.aux + s.a, s.b); }
  real_t err = 0;
  return sampled_volume(st, s, solid_box(st, s), err);
}

}  // namespace g4gpu::geom
