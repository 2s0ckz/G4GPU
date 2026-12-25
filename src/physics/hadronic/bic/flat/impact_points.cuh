// The impact points of a Binary cascade's set-up, tested side by side (docs/RISK.md V1018, V1019).
//
// WHY. `G4BinaryCascade::ApplyYourself` (G4BinaryCascade.cc, `collisionLoopMaxCount`) throws the
// primary at the nucleus up to 200 times until one throw collides. A pion near threshold misses
// nearly always, and one lane that throws 200 times holds up the whole launch: the misses were
// 86% of the flat rounds of pi- 100 MeV in water.
//
// WHY NO DIGIT MOVES. The primary is a proton, a neutron or a charged pion, none of which
// `G4KineticTrack` decays, so a throw that misses draws the point on the sphere and nothing else.
// The leader draws the next points in Geant4's order with a COPY of the generator; the lanes only
// ask which of them would collide. The misses before the first that does are then skipped: the
// generator is moved past exactly their draws, and Geant4's loop goes on at the point after them,
// which it draws and works out itself, with the code that has always done it. So what a set-up
// leaves in the record is written by that code alone, and a trial that says "collides" where the
// loop then finds none costs time and nothing else. The last of the 200 is always the loop's own.
//
// WHAT A TRIAL MAY TOUCH. It reads the target list the loop's last throw built (the nucleus does
// not change between throws, so neither does the list), the primary's record there and the shared
// channel tables, and writes nothing but its lane's own variables. The point is handed to it: the
// position in the record is the last throw's.
//
// THE CREW, as V301's: lane 0 runs the cascade, the other lanes of its warp wait at a
// `__syncwarp`. Lane 0 may wait at another `__syncwarp` than they do (PTX `bar.warp.sync`, sm_70),
// it must dismiss them before it leaves the kernel, and nothing may point into its frame: a lane
// cannot read another lane's local memory.
#ifndef G4GPU_BIC_FLAT_IMPACT_POINTS_CUH
#define G4GPU_BIC_FLAT_IMPACT_POINTS_CUH

#include <cfloat>

#include "physics/hadronic/bic/cascade_find.cuh"
#include "physics/hadronic/bic/cascade_propagate.cuh"

namespace g4gpu::bic::flat {

/// What every trial of one cascade reads. Both pointers are to device memory.
struct PointTrial {
  const CascadeTrack* pool = nullptr;  ///< the target list and the primary, as the last throw left them
  int n_pool = 0;
  int primary = -1;                    ///< the primary's place in the pool
  CascadeBuffers* buffers = nullptr;   ///< all pairs built (`FlatEnv::buffers`), so only read
};

/// Would the primary, thrown at @p position, be given a collision? `flat_find_collisions` for one
/// track without its list: true at the first pair that gets a time, and true wherever that function
/// could do something else than find none (a pion with a partner to be absorbed by still needs a
/// second one, a table that is missing), so that Geant4's loop decides those itself.
__host__ __device__ inline bool point_collides(const PointTrial& t,
                                               const Vec3<double>& position) {
  const CascadeTrack& pro = t.pool[t.primary];
  imr::AbsorptionRefusal aref;
  imr::ScatterRefusal sref;
  const bool pion = CascadeSpecies::is_pion(pro.pdg);
  for (int i = 0; i < t.n_pool; ++i) {
    const CascadeTrack& tgt = t.pool[i];
    if (tgt.list != kListTarget) { continue; }
    const imr::MesonBaryonBuffers* mb = nullptr;
    if (pion) {
      if (imr::time_to_absorption(pro.pdg, tgt.pdg, pro.charge, tgt.charge, position, tgt.position,
                                  pro.momentum, pro.momentum, tgt.momentum, pro.actual_mass(),
                                  tgt.actual_mass(), aref) != DBL_MAX) {
        return true;
      }
      const int slot = t.buffers->find_meson(pro.pdg, tgt.pdg);
      if (slot < 0) { return true; }
      mb = &t.buffers->meson[slot];
    }
    const imr::TimeToInteraction tt = imr::scatterer_time_to_interaction(
        pro.pdg, tgt.pdg, pro.charge, tgt.charge, position, tgt.position, pro.momentum,
        pro.momentum, tgt.momentum, pro.actual_mass(), tgt.actual_mass(), pro.pdg_mass,
        tgt.pdg_mass, sref, mb);
    if (tt.time != DBL_MAX) { return true; }
  }
  return false;
}

/// One lane, as Geant4: every throw is the loop's.
struct OneByOne {
  static constexpr int kWidth = 0;
};

inline constexpr int kPointLanes = 32;

/// What the lanes of one warp share, in the block's `__shared__` memory. Written by lane 0 before
/// the first barrier of a call, except `collides`, whose k-th entry is lane k's.
struct PointCrew {
  PointTrial trial;
  int n;                               ///< points of this call, 0: the crew may go
  Vec3<double> point[kPointLanes];
  int collides[kPointLanes];
};

#ifdef __CUDACC__
/// The other lanes of the leader's warp.
struct WarpPoints {
  static constexpr int kWidth = kPointLanes;
  PointCrew* crew;

  __device__ static void meet() {
#ifdef __CUDA_ARCH__
    __syncwarp();
#endif
  }
  __device__ void share(int lane, const PointTrial& t) const {
    if (lane < crew->n) { crew->collides[lane] = point_collides(t, crew->point[lane]) ? 1 : 0; }
  }
  /// Lane 0: where the points of the next call go.
  __device__ Vec3<double>* points() const { return crew->point; }
  /// Lane 0: the first of those @p n points that collides, or @p n.
  __device__ int first(const PointTrial& t, int n) const {
    crew->trial = t;
    crew->n = n;
    meet();
    share(0, t);
    meet();
    for (int k = 0; k < n; ++k) {
      if (crew->collides[k]) { return k; }
    }
    return n;
  }
  /// Lanes 1 to 31, until `dismiss`.
  __device__ void serve(int lane) const {
    for (;;) {
      meet();
      if (crew->n == 0) { return; }
      const PointTrial t = crew->trial;
      share(lane, t);
      meet();
    }
  }
  /// Lane 0, before it leaves the kernel.
  __device__ void dismiss() const {
    crew->n = 0;
    meet();
  }
};
#endif

/// Skips the misses that follow a throw that missed. @p left is how many throws Geant4's loop still
/// has; returns how many of them are done with. The generator is then where the loop would have it.
template <typename Points, typename Rng>
__host__ __device__ inline int skip_misses(const Points& points, const PointTrial& t, double radius,
                                           const Vec3<double>& momentum, int left, Rng& rng) {
  int skipped = 0;
  while (left - 1 - skipped > 0) {
    int n = left - 1 - skipped;  // the last throw is the loop's own
    if (n > Points::kWidth) { n = Points::kWidth; }
    Vec3<double>* point = points.points();
    Rng ahead = rng;
    for (int k = 0; k < n; ++k) { point[k] = get_sphere_point(radius, momentum, ahead); }
    const int miss = points.first(t, n);
    if (miss == n) {
      rng = ahead;
    } else {
      for (int k = 0; k < miss; ++k) { get_sphere_point(radius, momentum, rng); }
    }
    skipped += miss;
    if (miss < n) { break; }
  }
  return skipped;
}

}  // namespace g4gpu::bic::flat

#endif
