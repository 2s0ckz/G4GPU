// The search for the collisions of a new track over the nucleus, by the lanes of a warp (docs/RISK.md V1018, V1025).
//
// WHY. `G4BinaryCascade::FindCollisions` asks every target nucleon, for every track a collision made, whether and when the two meet.
// On Pb-208 that is three quarters of what a cascade does between two moves, and the whole launch waits for its slowest lane.
//
// WHY NO DIGIT MOVES. The question draws nothing and reads only the track and the nucleon, so the nucleons can be asked in any order.
// The ANSWERS must go into the collision list in the order of the target list, because `GetNextCollision` takes the first of equal
// times: the leader adds them, row by row and lane by lane, which is that order. The one thing the thread path's loop carries from
// nucleon to nucleon is `ScatterRefusal::meson_baryon`: once set, every later nucleon is refused. A lane that sees it says so and the
// leader does the whole track again with the loop itself.
//
// THE CREW is impact_points.cuh's: the others wait at a `__syncwarp`, nothing points into lane 0's frame, lane 0 dismisses them.
#ifndef G4GPU_BIC_FLAT_COLLISION_SEARCH_CUH
#define G4GPU_BIC_FLAT_COLLISION_SEARCH_CUH

#include <cfloat>

#include "physics/hadronic/bic/cascade_find.cuh"

namespace g4gpu::bic::flat {

inline constexpr int kSearchLanes = 32;
inline constexpr int kSearchRows = 32;  ///< a lane's answers are bits of one word, so a pool of 1,024 tracks at most

/// What the lanes read. All pointers are to memory every lane can reach.
struct SearchTask {
  const CascadeTrack* pool = nullptr;
  int n_pool = 0;
  int track = -1;
  CascadeBuffers* buffers = nullptr;  ///< all pairs built, so only read
  bool absorb = true;
  double* absorb_time = nullptr;      ///< by place in the pool, valid where a bit says so
  double* scatter_time = nullptr;
  int* partner = nullptr;
};

struct SearchCrew {
  SearchTask task;
  int go = 0;
  unsigned int absorbs[kSearchLanes];   ///< bit r of lane l: the track in place 32 r + l of the pool
  unsigned int scatters[kSearchLanes];
  int by_the_loop[kSearchLanes];
};

/// `find_and_fill_cluster` (im_r/absorption.cuh) over the pool itself instead of a copy of the target list: the same candidates in the
/// same order, the same strict `<`. Returns the partner's place in the pool, or -1.
__host__ __device__ inline int absorption_partner(const SearchTask& t, int first) {
  const CascadeTrack& tgt = t.pool[first];
  const int charge_sum = static_cast<int>(tgt.charge) + static_cast<int>(t.pool[t.track].charge);
  double min = DBL_MAX;
  int partner = -1;
  for (int j = 0; j < t.n_pool; ++j) {
    if (j == first || t.pool[j].list != kListTarget) { continue; }
    const int c = static_cast<int>(t.pool[j].charge);
    if (charge_sum + c > 2 || charge_sum + c < 0) { continue; }
    const Vec3<double> sum = tgt.position + t.pool[j].position;
    const double d = std::sqrt(g4gpu::mag2(sum));
    if (d < min) {
      min = d;
      partner = j;
    }
  }
  return partner;
}

/// One lane's nucleons: every 32nd place of the pool, from its own number on. `schedule_absorption` and `schedule_scattering`
/// (cascade_find.cuh) without the list.
__host__ __device__ inline void search_lane(const SearchTask& t, int lane, SearchCrew& crew) {
  const CascadeTrack& pro = t.pool[t.track];
  const bool pion = CascadeSpecies::is_pion(pro.pdg);
  unsigned int absorbs = 0, scatters = 0;
  int by_the_loop = 0;
  imr::AbsorptionRefusal aref;
  imr::ScatterRefusal sref;
  for (int i = lane, row = 0; i < t.n_pool; i += kSearchLanes, ++row) {
    const CascadeTrack& tgt = t.pool[i];
    if (tgt.list != kListTarget) { continue; }
    const imr::MesonBaryonBuffers* mb = nullptr;
    if (pion) {
      if (t.absorb) {
        const double time = imr::time_to_absorption(pro.pdg, tgt.pdg, pro.charge, tgt.charge, pro.position, tgt.position, pro.momentum,
                                                    pro.momentum, tgt.momentum, pro.actual_mass(), tgt.actual_mass(), aref);
        if (time != DBL_MAX) {
          const int partner = absorption_partner(t, i);
          if (partner >= 0) {
            t.absorb_time[i] = time;
            t.partner[i] = partner;
            absorbs |= 1u << row;
          }
        }
      }
      const int slot = t.buffers->find_meson(pro.pdg, tgt.pdg);
      if (slot < 0) { by_the_loop = 1; break; }
      mb = &t.buffers->meson[slot];
    }
    const imr::TimeToInteraction tt = imr::scatterer_time_to_interaction(
        pro.pdg, tgt.pdg, pro.charge, tgt.charge, pro.position, tgt.position, pro.momentum, pro.momentum, tgt.momentum, pro.actual_mass(),
        tgt.actual_mass(), pro.pdg_mass, tgt.pdg_mass, sref, mb);
    if (sref.meson_baryon) { by_the_loop = 1; break; }
    if (tt.time == DBL_MAX) { continue; }
    t.scatter_time[i] = tt.time;
    scatters |= 1u << row;
  }
  crew.absorbs[lane] = absorbs;
  crew.scatters[lane] = scatters;
  crew.by_the_loop[lane] = by_the_loop;
}

/// The answers into the list, in the pool's order: all absorptions, then all scatterings, as `theImR` holds the two.
/// Returns false when the loop has to do this track itself; nothing is added then.
__host__ __device__ inline bool add_found(BicCascadeState& st, imr::CollisionList& colls, const SearchTask& t, const SearchCrew& crew) {
  for (int l = 0; l < kSearchLanes; ++l) {
    if (crew.by_the_loop[l]) { return false; }
  }
  imr::ScatterRefusal cref;
  for (int kind = 0; kind < 2; ++kind) {
    const unsigned int* found = kind == 0 ? crew.absorbs : crew.scatters;
    unsigned int any = 0;
    for (int l = 0; l < kSearchLanes; ++l) { any |= found[l]; }
    for (int row = 0; any != 0; ++row, any >>= 1) {
      if ((any & 1u) == 0) { continue; }
      for (int lane = 0; lane < kSearchLanes; ++lane) {
        if (((found[lane] >> row) & 1u) == 0) { continue; }
        const int i = row * kSearchLanes + lane;
        if (kind == 0) {
          colls.add(t.absorb_time[i] + st.current_time, t.track, i, kGenAbsorption, cref, t.partner[i]);
        } else {
          colls.add(t.scatter_time[i] + st.current_time, t.track, i, kGenScatterer, cref);
        }
      }
    }
  }
  return true;
}

/// One lane, as Geant4: the thread path's loops.
struct SearchAlone {
  static constexpr bool kCrew = false;
};

/// The host's stand-in for the warp: 32 lanes one after another.
struct SearchInTurn {
  static constexpr bool kCrew = true;
  SearchCrew* crew;
  double *absorb_time, *scatter_time;
  int* partner;
  __host__ __device__ void run(const SearchTask& t) const {
    for (int l = kSearchLanes - 1; l >= 0; --l) { search_lane(t, l, *crew); }
  }
};

#ifdef __CUDACC__
struct SearchWarp {
  static constexpr bool kCrew = true;
  SearchCrew* crew;  ///< in the block's shared memory
  double *absorb_time, *scatter_time;
  int* partner;
  __device__ static void meet() {
#ifdef __CUDA_ARCH__
    __syncwarp();
#endif
  }
  __device__ void run(const SearchTask& t) const {
    crew->task = t;
    crew->go = 1;
    meet();
    search_lane(t, 0, *crew);
    meet();
  }
  __device__ void serve(int lane) const {
    for (;;) {
      meet();
      if (crew->go == 0) { return; }
      const SearchTask t = crew->task;
      search_lane(t, lane, *crew);
      meet();
    }
  }
  __device__ void dismiss() const {
    crew->go = 0;
    meet();
  }
};
#endif

}  // namespace g4gpu::bic::flat

#endif
