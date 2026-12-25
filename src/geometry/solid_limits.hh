// What a solid asks of the engine's geometry, counted before a run. Host code.
//
// The distance routines of solids.cuh have fixed limits, and each answers "no surface" where it is reached: the solid is then not there for a
// ray, and nothing says so (docs/RISK.md V1260). Until 25 December 2026 a plate with five holes subtracted one after the other was never entered
// from outside. So the solids are counted here, by the same rule as the routines, and G4Solids.hh refuses by name what would reach a limit.
#pragma once
#include <algorithm>
#include "geometry/solids.cuh"

namespace g4gpu::geom {

inline bool is_boolean(SolidType t) { return t == SolidType::kUnion || t == SolidType::kSubtraction || t == SolidType::kIntersection; }

/// How often a line can cross the surface of a solid, at most: boolean_dist stops at each crossing of its operands that does not change the whole.
/// A convex solid has one way in and one way out. A convex part cut out of it, or a phi or theta cut wider than half a turn, adds another pair;
/// a torus is met by a line in up to four points, a hyperboloid between two planes too. A section of a polycone is a cone's.
template <typename real_t>
int most_crossings(const SolidStore<real_t>& st, const Solid<real_t>& s) {
  const auto cut = [](real_t dphi) { return phi_is_full(dphi) ? 0 : 2; };
  switch (s.type) {
    case SolidType::kUnion:
    case SolidType::kSubtraction:
    case SolidType::kIntersection: return most_crossings(st, st.solids[s.a]) + most_crossings(st, st.solids[s.b]);
    case SolidType::kTubs: return 2 + (s.p[0] > 0 ? 2 : 0) + cut(s.p[4]);
    case SolidType::kConeSection: return 2 + (s.p[0] > 0 || s.p[2] > 0 ? 2 : 0) + cut(s.p[6]);
    case SolidType::kSphere: return 2 + (s.p[0] > 0 ? 2 : 0) + cut(s.p[3]) + (quadric_of(s).has_theta ? 4 : 0);
    case SolidType::kTorus: return 4 + (s.p[0] > 0 ? 4 : 0) + cut(s.p[4]);
    case SolidType::kHype: return 4 + (quadric_of(s).has_inner ? 2 : 0);
    case SolidType::kPolycone:
    case SolidType::kPolyhedra: {
      int n = 0;
      for (int i = 0; i < s.b; ++i) {
        const real_t* a = st.aux + s.a + 3 * i;
        n += 2 + (a[1] > 0 || a[4] > 0 ? 2 : 0) + cut(s.p[1]);
      }
      return n;
    }
    default: return 2;  // box, trd, trap, tet, para, orb, elliptical tube and cone, ellipsoid, paraboloid. A mesh is no operand.
  }
}

}  // namespace g4gpu::geom
