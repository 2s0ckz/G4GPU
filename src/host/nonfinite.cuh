// P64: a run that made a number that is not one ends here, and says which event made it.
//
// Until P64 one NaN deposit among a million events printed "-nan(ind) picoGy" with exit code 0, and
// one NaN track born outside every scoring volume printed a finite dose that was missing it
// (docs/RISK.md V1121). Nothing is skipped or zeroed: which events a sum holds would then depend on
// how they came out, and that is a biased sample.
//
// WHERE IT LOOKS, and what each costs:
//   * every track as it is written into the pool - primaries when seeded, secondaries at birth, the
//     survivors of each step - in the kernels: one sum and one comparison a track-step
//     (`TrackBuffer::append`). This is the one that names the particle and the step, and the only
//     one that sees a track outside every scoring volume;
//   * every event's score of every scorer and its carried-away energy, when the batch closes, on
//     the host, before any of them is added to a sum or shown to a user action;
//   * the run's own sums - the voxel cells, the refusal ledgers, the neutron time cut's energy -
//     when it ends. No event number is left in those; the first two checks name the event unless
//     the number was made in that one addition.
#ifndef G4GPU_HOST_NONFINITE_CUH
#define G4GPU_HOST_NONFINITE_CUH

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "core/fatal.hh"
#include "core/particle.cuh"
#include "core/track_buffer.cuh"

namespace g4gpu::host {

/// The exit code. 1 is a CUDA error, 2 a refused input, 3 a run that lost tracks, 5 a random stream that
/// ran out (core/rng.cuh).
inline constexpr int kExitNonFinite = 4;

/// The indices i below n whose v[i] is not finite, at most `keep` of them, and their count.
inline long long find_nonfinite(const double* v, std::size_t n, std::vector<std::size_t>& first,
                                std::size_t keep = 8) {
  long long count = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (std::isfinite(v[i])) { continue; }
    ++count;
    if (first.size() < keep) { first.push_back(i); }
  }
  return count;
}

/// What a run says of itself in every one of the messages: enough to run the event again.
struct RunPosition {
  unsigned long long seed = 0;
  long long stream_pos = 0;  ///< the run's first primary in the seed's stream
};

[[noreturn]] inline void stop_nonfinite(const std::string& where) {
  std::printf("\n*** FATAL: THIS RUN MADE A NUMBER THAT IS NOT FINITE ***\n\n%s\n"
              "    The run stops: no dose is printed, because a sum that holds a NaN is one and a\n"
              "    sum that leaves the event out is a biased one. This is a defect of the port or of\n"
              "    a primary generator, not of the machine: the same event does it every time.\n"
              "    docs/RISK.md V1121.\n\n",
              where.c_str());
  std::fflush(stdout);
  seats::leave(kExitNonFinite);
}

/// "event 12 of this run (position 12 in the stream of seeds 61453 0)".
inline std::string name_event(const RunPosition& r, long long event) {
  char s[160];
  std::snprintf(s, sizeof s, "event %lld of this run (position %lld in the stream of seeds %u %u)",
                event, r.stream_pos + event, static_cast<unsigned>(r.seed),
                static_cast<unsigned>(r.seed >> 32));
  return s;
}

/// The pool's record: a track that was written with a non-finite energy, position, direction or
/// time. `base` is the window's first event.
inline void check_tracks(const NonFiniteTrack& t, const RunPosition& r, long long base) {
  if (t.count == 0) { return; }
  char s[512];
  std::snprintf(s, sizeof s,
                "    %d track%s, the first a %s of %g MeV at step %u (random key %08x, made by\n"
                "    process %d, 0 is a primary) in\n    %s.",
                t.count, t.count == 1 ? "" : "s",
                particle_name(static_cast<ParticleType>(t.species)), t.ekin, t.step, t.rng_key,
                t.creator_process, name_event(r, base + t.event).c_str());
  stop_nonfinite(s);
}

/// One row of per-event numbers of a closed window: a scorer's, or the carried-away energy.
inline void check_events(const char* what, const double* v, int n, const RunPosition& r,
                         long long base) {
  std::vector<std::size_t> first;
  const long long count = find_nonfinite(v, static_cast<std::size_t>(n), first);
  if (count == 0) { return; }
  std::string s = "    " + std::string(what) + ": " + std::to_string(count) + " event"
                  + (count == 1 ? "" : "s") + ".";
  for (std::size_t i : first) {
    char b[64];
    std::snprintf(b, sizeof b, "\n    %g in ", v[i]);
    s += b + name_event(r, base + static_cast<long long>(i));
  }
  stop_nonfinite(s);
}

/// One array of run-length sums, whose entries `name(i)` names.
template <typename Name>
inline void check_sums(const char* what, const double* v, std::size_t n, Name name) {
  std::vector<std::size_t> first;
  const long long count = find_nonfinite(v, n, first);
  if (count == 0) { return; }
  std::string s = "    " + std::string(what) + ": " + std::to_string(count) + " of "
                  + std::to_string(n) + ".";
  for (std::size_t i : first) {
    char b[64];
    std::snprintf(b, sizeof b, "\n    %g in ", v[i]);
    s += b + std::string(name(i));
  }
  s += "\n    The run keeps these as sums, so the event is not known.";
  stop_nonfinite(s);
}

/// TEST ONLY. `G4GPU_TEST_NONFINITE=<what>:<index>` puts one NaN into `<what>` where the engine
/// itself would have made it, so that the stop can be seen (tests/test_nonfinite.cu): `track` and
/// `score`, `carried` take an event of the run; `voxel` a cell; `refused` a species; `hadronic` a
/// refusal; `neutron` nothing. Returns the index, or -1 when this is not what was asked for.
inline long long test_nonfinite_at(const char* what) {
  const char* v = std::getenv("G4GPU_TEST_NONFINITE");
  if (v == nullptr) { return -1; }
  const std::string s(v);
  const std::size_t c = s.find(':');
  if (s.substr(0, c) != what) { return -1; }
  return (c == std::string::npos) ? 0 : std::atoll(s.c_str() + c + 1);
}

}  // namespace g4gpu::host

#endif
