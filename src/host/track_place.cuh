// Where a track belongs in a launch, and how a primary becomes a track: the two pieces the two-copy loop
// (host/transport_run_engine.cuh) and the seat scheduler (host/seat_table.cuh) must do alike, so that a
// run gives the same digits with either.
#pragma once
#include "core/track_buffer.cuh"
#include "geometry/navigator.cuh"
#include "physics/source.cuh"

namespace g4gpu::host {

// The sort of docs/RISK.md V291: species, then the material the track's volume is made of, then the
// binary exponent of its energy. The note at `count_species` has the measurement.
inline constexpr int kSortMaterials = 8;
inline constexpr int kSortEnergyBins = 32;
inline constexpr int kSortKeys = kSortMaterials * kSortEnergyBins;

/// The bucket within a species: 0 when the keyed sort is off. The energy bin is
/// `ilogb(ekin) + 10` clamped to [0, 31] - a binary decade from 1 keV (2^-10 MeV) to 2 TeV,
/// one integer instruction rather than a logarithm.
template <typename real_t>
__device__ __forceinline__ int sort_subkey(const TrackBuffer<real_t>& pool,
                                           const geom::Volume<real_t>* volumes, int i,
                                           int keyed) {
  if (keyed == 0) { return 0; }
  const int v = pool.volume[i];
  int m = (v >= 0) ? volumes[v].material : kSortMaterials - 1;
  m = (m < 0 || m >= kSortMaterials) ? kSortMaterials - 1 : m;
  if (keyed == 2) { return m * kSortEnergyBins; }
  const real_t e = pool.ekin[i];
  int eb = (e > real_t(0)) ? ilogb(e) + 10 : 0;
  eb = eb < 0 ? 0 : (eb >= kSortEnergyBins ? kSortEnergyBins - 1 : eb);
  if (keyed == 3) { return eb; }
  return m * kSortEnergyBins + eb;
}

/// Writes primary `i` of a window into a place that is the caller's.
template <typename real_t>
__device__ __forceinline__ void seed_primary(TrackBuffer<real_t>& pool, int slot,
                                             const geom::Geometry<real_t>& geometry,
                                             const Primary<real_t>& p, unsigned int key_base,
                                             int i) {
  // The per-track RNG key is the primary's position in the run's random stream, so the shower a
  // primary produces is reproducible for a given seed even though the primary itself was generated
  // on the host from Geant4's engine. THE SEED IS NOT IN IT (P64, docs/RISK.md V1122): it was,
  // as `seed ^ position`, and two seeds that differed in low bits ran the same showers. It is the
  // generator's own key, `scene.run_key`.
  //
  // key_base is a position in the WHOLE stream, not in this batch and not in this run. Two
  // things fold into it and both were bugs before they were folded in:
  //
  //   the batch offset   With the batch-local index every batch replayed the same set of
  //                      streams - event 0 of the second batch drew exactly what event 0 of
  //                      the first had - so a 2M-event run in two batches was two correlated
  //                      halves rather than 2M independent showers. Unseen because the batch
  //                      was a fixed 1048576 and nothing varied it; automatic sizing changed
  //                      the batch and B1 moved from 0.019 to 0.450 sigma against Geant4.
  //
  //   the run offset     Without it, the second BeamOn of a process drew the same streams as
  //                      the first. B1 still differed between the two, because its gun draws
  //                      two host random numbers per event and the host engine carries on -
  //                      so the primaries differed while every shower repeated. A generator
  //                      that draws nothing repeated exactly. See G4RunManager::stream_pos_.
  //
  // Note `event[slot] = i` below: the SCORING index stays batch-local, because it indexes the
  // per-event score array. Only the key is global. Conflating the two is what made the first
  // of those two bugs invisible.
  const unsigned int key = primary_rng_key(key_base + static_cast<unsigned int>(i));
  // P64: a generator can hand over a NaN as well as the physics can (a sqrt of a negative in the
  // user's own GeneratePrimaries).
  if (pool.nonfinite != nullptr && !finite_track(p.pos, p.dir, p.ekin, p.t0)) {
    note_nonfinite(pool.nonfinite, i, static_cast<int>(p.particle), 0, 0u, key,
                   static_cast<double>(p.ekin));
  }
  // On a face the track begins beyond it; its vertex stays where the generator put it.
  Vec3<real_t> at = p.pos;
  pool.volume[slot] = geom::start_volume(geometry, at, p.dir);
  pool.x[slot] = at.x;      pool.y[slot] = at.y;      pool.z[slot] = at.z;
  pool.dx[slot] = p.dir.x;  pool.dy[slot] = p.dir.y;  pool.dz[slot] = p.dir.z;
  pool.ekin[slot] = p.ekin;
  pool.event[slot] = i;
  pool.species[slot] = static_cast<int>(p.particle);
  pool.rng_key[slot] = key;
  pool.step[slot] = 0u;
  pool.msc_tlimit[slot] = real_t(0);
  pool.msc_tlimitmin[slot] = real_t(0);

  // The G4Track block for a primary. A primary has no parent and no creating process, which
  // is what Geant4 reports too - GetParentID() 0 and GetCreatorProcess() null - and its clock
  // starts at the vertex time the generator asked for rather than at zero, so a stepping
  // action reading GetGlobalTime() sees the gun's clock.
  //
  // The nuclide goes in with it (P30): a `kGenericIon` primary from `/gun/ion Z A` carries
  // `ion_za_of(Z, A)` on its record, and that one field is what makes it the same track a
  // secondary C12 is - see seed_track_slot. Zero for every other species.
  seed_track_slot(pool, slot, p.pos, p.dir, p.ekin, pool.volume[slot], p.t0, p.ion_za, p.weight);
}

}  // namespace g4gpu::host
