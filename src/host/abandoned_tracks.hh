// What the old loop gives up at its bound of iterations (docs/RISK.md V1030). A number alone says neither how much energy is missing from the dose nor
// whether the track would have ended: so each is named, with what it did in its last steps. The seats have no such bound (docs/RISK.md V1000).
#pragma once
#include <cmath>
#include <cstdio>
#include <type_traits>
#include <vector>

#include "core/particle.cuh"
#include "core/track_buffer.cuh"
#include "host/transport_run.cuh"

namespace g4gpu::host {

struct AbandonedTrack {
  int species = 0, event = 0, volume = 0;
  unsigned key = 0, step = 0;
  double ekin = 0, x = 0, y = 0, z = 0, dx = 0, dy = 0, dz = 0, length = 0, time = 0;
};

/// The first `most` of the `n` tracks alive in `v`.
template <typename real_t>
std::vector<AbandonedTrack> read_tracks(const TrackBuffer<real_t>& v, int n, int most) {
  std::vector<AbandonedTrack> out(static_cast<std::size_t>(n < most ? n : most));
  const auto get = [&](const auto* from, auto set) {
    using T = std::remove_const_t<std::remove_pointer_t<decltype(from)>>;
    std::vector<T> h(out.size());
    if (h.empty()) { return; }
    G4GPU_CUDA_CHECK(cudaMemcpy(h.data(), from, sizeof(T) * h.size(), cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < h.size(); ++i) { set(out[i], h[i]); }
  };
  get(v.species, [](AbandonedTrack& t, int a) { t.species = a & kSeatSpeciesMask; });
  get(v.event, [](AbandonedTrack& t, int a) { t.event = a; });
  get(v.volume, [](AbandonedTrack& t, int a) { t.volume = a; });
  get(v.rng_key, [](AbandonedTrack& t, unsigned a) { t.key = a; });
  get(v.step, [](AbandonedTrack& t, unsigned a) { t.step = a; });
  get(v.ekin, [](AbandonedTrack& t, real_t a) { t.ekin = a; });
  get(v.x, [](AbandonedTrack& t, real_t a) { t.x = a; });
  get(v.y, [](AbandonedTrack& t, real_t a) { t.y = a; });
  get(v.z, [](AbandonedTrack& t, real_t a) { t.z = a; });
  get(v.dx, [](AbandonedTrack& t, real_t a) { t.dx = a; });
  get(v.dy, [](AbandonedTrack& t, real_t a) { t.dy = a; });
  get(v.dz, [](AbandonedTrack& t, real_t a) { t.dz = a; });
  get(v.track_length, [](AbandonedTrack& t, real_t a) { t.length = a; });
  get(v.global_time, [](AbandonedTrack& t, real_t a) { t.time = a; });
  return out;
}

/// The place and the direction have all their digits, so that the track can be put to the geometry again, here or in Geant4.
/// Names them and returns the kinetic energy of all `n`. `before` is what was alive some iterations earlier.
template <typename real_t>
double name_abandoned(const TrackBuffer<real_t>& v, int n, long long first_event, const std::vector<AbandonedTrack>& before) {
  const std::vector<AbandonedTrack> now = read_tracks(v, n, n);
  double sum = 0;
  int shown = 0;
  for (const AbandonedTrack& t : now) {
    sum += t.ekin;
    if (++shown > 8) { continue; }
    std::printf("ABANDONED at the iteration limit: %s of %.6g MeV in event %lld, volume %d, at (%.17g, %.17g, %.17g) mm along (%.17g, %.17g, %.17g), step %u, %.6g mm and %.6g ns behind it",
                particle_name(static_cast<ParticleType>(t.species)), t.ekin, first_event + t.event, t.volume, t.x, t.y, t.z, t.dx, t.dy, t.dz, t.step, t.length, t.time);
    for (const AbandonedTrack& b : before) {
      if (b.key != t.key || b.event != t.event || b.step >= t.step) { continue; }
      std::printf("; in the last %u steps it lost %.6g MeV and went %.6g mm along its path, %.6g mm from where it was", t.step - b.step, b.ekin - t.ekin,
                  t.length - b.length, std::sqrt((t.x - b.x) * (t.x - b.x) + (t.y - b.y) * (t.y - b.y) + (t.z - b.z) * (t.z - b.z)));
      break;
    }
    std::printf(" (docs/RISK.md V1030)\n");
  }
  if (n > 8) { std::printf("ABANDONED: and %d more\n", n - 8); }
  return sum;
}

}  // namespace g4gpu::host
