// Bertini's repeats as numbered rounds, so that many threads can play the rounds of one reaction (docs/RISK.md V1183).
//
// G4InuclCollider::collide plays a cascade up to 100 times until one is on shell; G4CascadeInterface::ApplyYourself starts that over up to 20
// times while the event looks elastic. Round m = 100 * try + repeat. A slow kaon needs hundreds, and a launch waits for its slowest thread.
//
// In Geant4 each round goes on with the generator where the one before left it. Here round 0 does that and every later round
// has a stream of its own, keyed by the reaction and m. The rounds share nothing else, so the law is Geant4's; and which round is the first to
// succeed can be found in any order, by any number of threads, with one answer.
#pragma once
#include "core/rng.cuh"

namespace g4gpu::physics::hadronic::bert {

constexpr int kRoundsPerTry = 100;                   ///< G4InuclCollider::collide's itry_max
constexpr int kRounds = 20 * kRoundsPerTry;          ///< times G4CascadeInterface::maximumTries

/// Which rounds one call plays, and what became of them.
struct RoundWindow {
  int from = 0;           ///< the first; every round before it is known to be lost
  int to = kRounds;       ///< stop before this one
  bool pending = false;   ///< out: stopped at `to` or beyond, with no reaction yet
  int at = -1;            ///< out: the last round whose event was on shell
};

/// The stream of round @p m > 0. A generator without a key, the tapes of the host tests, goes on as Geant4's does.
template <typename Rng>
__host__ __device__ inline void round_stream(Rng&, const Rng&, int) {}
template <typename R, int B>
__host__ __device__ inline void round_stream(Philox<R, B>& rng, const Philox<R, B>& reaction, int m) {
  // Purpose 5 is nobody else's. The factor is odd, so no two rounds of a reaction have one key.
  rng = Philox<R, B>::of(reaction.run_key(), reaction.event_word(), reaction.counter_word(1) + static_cast<uint32_t>(m) * 0x9E3779B1u,
                         reaction.counter_word(2), static_cast<RngPurpose>(5u));
}

/// What one thread finds in round m, as a number whose minimum over all threads is the answer: 2 m where the call ends there, 2 m + 1
/// where the event was on shell and is thrown away with the rest of its hundred. kNothingFound: lost.
constexpr int kNothingFound = 0x7f7f7f7f;            // what memset(0x7f) leaves
__host__ __device__ inline int round_found(const RoundWindow& w) {
  return !w.pending ? 2 * w.from : w.at >= 0 ? 2 * w.from + 1 : kNothingFound;
}
/// Where the search goes on after rounds [from, end) with the minimum @p found; @p done says that the call ends in the round returned.
__host__ __device__ inline int round_next(int end, int found, bool& done) {
  done = found != kNothingFound && found % 2 == 0;
  if (found == kNothingFound) { return end; }
  return done ? found / 2 : (found / 2 / kRoundsPerTry + 1) * kRoundsPerTry;
}

}  // namespace g4gpu::physics::hadronic::bert
