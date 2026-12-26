// What the two-copy loop gives up (docs/RISK.md V1030, V1033). A number alone says neither how much energy is missing from the dose nor whether the
// track would have ended: so each is named, with what it did in its last steps, and all of it is weighed against the beam. The seats have a ledger.
#pragma once
#include <cmath>
#include <cstdio>
#include <type_traits>
#include <vector>

#include "core/fatal.hh"
#include "core/particle.cuh"
#include "core/track_buffer.cuh"
#include "host/progress.hh"
#include "host/transport_run.cuh"
#include "physics/source.cuh"

namespace g4gpu::host {

struct AbandonedTrack {
  int species = 0, event = 0, volume = 0;
  unsigned key = 0, step = 0;
  double ekin = 0, x = 0, y = 0, z = 0, dx = 0, dy = 0, dz = 0, length = 0, time = 0, weight = 1;
};

/// One array of the pool, a piece at a time, so that the host never holds a second copy of six million entries.
template <typename T, typename Set>
void read_array(const T* from, int n, Set set) {
  constexpr int kPiece = 1 << 20;
  std::vector<std::remove_const_t<T>> h(static_cast<std::size_t>(n < kPiece ? n : kPiece));
  for (int at = 0; at < n && from != nullptr; at += kPiece) {
    const int m = n - at < kPiece ? n - at : kPiece;
    G4GPU_CUDA_CHECK(cudaMemcpy(h.data(), from + at, sizeof(T) * static_cast<std::size_t>(m), cudaMemcpyDeviceToHost));
    for (int i = 0; i < m; ++i) { set(static_cast<std::size_t>(at + i), h[static_cast<std::size_t>(i)]); }
  }
}

/// Where all `n` live tracks of `v` are.
template <typename real_t>
std::vector<Place> places_of(const TrackBuffer<real_t>& v, int n) {
  std::vector<Place> out(static_cast<std::size_t>(n));
  read_array(v.event, n, [&](std::size_t i, auto a) { out[i].event = a; });
  read_array(v.rng_key, n, [&](std::size_t i, auto a) { out[i].key = a; });
  read_array(v.step, n, [&](std::size_t i, auto a) { out[i].step = a; });
  read_array(v.ekin, n, [&](std::size_t i, auto a) { out[i].ekin = a; });
  read_array(v.x, n, [&](std::size_t i, auto a) { out[i].x = a; });
  read_array(v.y, n, [&](std::size_t i, auto a) { out[i].y = a; });
  read_array(v.z, n, [&](std::size_t i, auto a) { out[i].z = a; });
  return out;
}

struct GivenUp {
  long long tracks = 0;
  double ekin = 0, available = 0;  ///< MeV; `available` with the tracks' weights and what their masses can set free (`available_energy`)
};

/// Names the first eight of the `n` tracks left in `v` and adds up all. The place and the direction have all their digits, so that a track can be put to
/// the geometry again, here or in Geant4. `before` is where the tracks were some rounds earlier.
template <typename real_t>
GivenUp name_abandoned(const TrackBuffer<real_t>& v, int n, long long first_event, const std::vector<Place>& before) {
  GivenUp all;
  all.tracks = n;
  if (n <= 0) { return all; }
  std::vector<int> species(static_cast<std::size_t>(n));
  std::vector<double> ekin(species.size()), weight(species.size(), 1.0);
  read_array(v.species, n, [&](std::size_t i, auto a) { species[i] = a & kSeatSpeciesMask; });
  read_array(v.ekin, n, [&](std::size_t i, auto a) { ekin[i] = a; });
  read_array(v.weight, n, [&](std::size_t i, auto a) { weight[i] = a; });
  for (std::size_t i = 0; i < species.size(); ++i) {
    all.ekin += ekin[i];
    all.available += weight[i] * available_energy(static_cast<ParticleType>(species[i]), ekin[i]);
  }
  const int shown = n < 8 ? n : 8;
  std::vector<AbandonedTrack> t(static_cast<std::size_t>(shown));
  read_array(v.event, shown, [&](std::size_t i, auto a) { t[i].event = a; });
  read_array(v.volume, shown, [&](std::size_t i, auto a) { t[i].volume = a; });
  read_array(v.rng_key, shown, [&](std::size_t i, auto a) { t[i].key = a; });
  read_array(v.step, shown, [&](std::size_t i, auto a) { t[i].step = a; });
  read_array(v.x, shown, [&](std::size_t i, auto a) { t[i].x = a; });
  read_array(v.y, shown, [&](std::size_t i, auto a) { t[i].y = a; });
  read_array(v.z, shown, [&](std::size_t i, auto a) { t[i].z = a; });
  read_array(v.dx, shown, [&](std::size_t i, auto a) { t[i].dx = a; });
  read_array(v.dy, shown, [&](std::size_t i, auto a) { t[i].dy = a; });
  read_array(v.dz, shown, [&](std::size_t i, auto a) { t[i].dz = a; });
  read_array(v.track_length, shown, [&](std::size_t i, auto a) { t[i].length = a; });
  read_array(v.global_time, shown, [&](std::size_t i, auto a) { t[i].time = a; });
  for (std::size_t i = 0; i < t.size(); ++i) {
    const AbandonedTrack& a = t[i];
    std::printf("ABANDONED: %s of %.6g MeV in event %lld, volume %d, at (%.17g, %.17g, %.17g) mm along (%.17g, %.17g, %.17g), step %u, %.6g mm and %.6g ns behind it",
                particle_name(static_cast<ParticleType>(species[i])), ekin[i], first_event + a.event, a.volume, a.x, a.y, a.z, a.dx, a.dy, a.dz, a.step, a.length, a.time);
    for (const Place& b : before) {
      if (b.key != a.key || b.event != a.event || b.step >= a.step) { continue; }
      std::printf("; in the last %u steps it lost %.6g MeV and got %.3g mm away", a.step - b.step, b.ekin - ekin[i],
                  std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z)));
      break;
    }
    std::printf(" (docs/RISK.md V1033)\n");
  }
  if (n > shown) { std::printf("ABANDONED: and %d more\n", n - shown); }
  return all;
}

/// Says what the run has lost so far, always, and ends it without a dose when that is more than `kMostGivenUp` of the beam: a dose that is short of what
/// nobody named looks exactly like a good one. The beam is this window's primaries, taken for the run's `n_events`.
template <typename real_t>
void refuse_given_up(const RunStats& st, const Primary<real_t>* primaries, int n, long long n_events, bool allowed) {
  double beam = 0;
  for (int i = 0; i < n; ++i) { beam += primaries[i].weight * available_energy(primaries[i].particle, primaries[i].ekin); }
  beam *= static_cast<double>(n_events) / n;
  const double share = beam > 0 ? st.abandoned_available / beam : 1.0;
  if (share <= kMostGivenUp) {
    std::printf("given up: %lld tracks with %.6g MeV, which no dose has, %.2g of the beam's energy; less than %.0e, so the run goes on (docs/RISK.md V1033)\n",
                st.abandoned, st.abandoned_energy, share, kMostGivenUp);
    return;
  }
  std::printf("\n*** %lld TRACKS WERE GIVEN UP ***\n\n"
              "    They stopped getting anywhere, or held up those that did, and their %.6g MeV\n"
              "    were never deposited. That is %.3g of the beam's energy, and more than %.0e\n"
              "    is not a measurement: the dose from this run would be TOO LOW.\n\n"
              "    The first of them are named above. Call AllowDroppedTracks(true) if a short\n"
              "    answer is genuinely what you want (docs/RISK.md V1033).\n\n",
              st.abandoned, st.abandoned_energy, share, kMostGivenUp);
  if (!allowed) { seats::leave(3); }
}

}  // namespace g4gpu::host
