// Philox4x32-10 counter-based RNG: a track's stream is a function of what the track IS, so it is
// independent of scheduling order and reproducible run to run.
//
// WHAT TELLS TWO DRAWS APART, and where each lives (P64, docs/RISK.md V1122, V1123). Philox maps a
// 128-bit counter to 128 random bits, one to one, under a 64-bit key. So two draws are the same
// draw only if every field below agrees, and each field has bits of its own:
//
//   key words      the run: its two seeds, and the events' position above 2^32 (`RunKey`)
//   counter 3      the event, its position in the run's stream (32 bits; the key has the rest)
//   counter 1      the track's key within its event (32 bits)
//   counter 2      the track's step (32 bits; for a nucleus of the factory 24, and the lane's 8)
//   counter 0      the purpose (4 bits), the factory's tag (9), and the block (28, or 19 there)
//
// Until V1122 the seed was XORed into the track key, where it only permuted the events. Until V1123
// the event was not there at all: it was the primary's track key, and a secondary's 32-bit hash of it
// could be another event's - T / 2^32 of a run's T tracks, and two tracks with one key are nearly the
// same track. Now a key can only repeat inside one event.
//
// EVERY generator built from a track is `track_rng(scene, p, purpose)`, and a nucleus the factory
// builds for a cascade takes the cascade's run key and event. The (event, track, purpose) constructor
// is the host tests' and the tapes': recorded streams, which do not move.
//
// THE BLOCK HAS AN END: 2^28 blocks of four draws a step, 2^19 a nucleus's lane and phase. A draw past it
// is another stream's, so the program stops by name (`rng_stream_ended`): in the factory at the draw; for a
// track once, where its stream ends (`RngEnd`, and the flat drain's two exits), because the check in every
// draw cost the steps time and a step's outcome reaches nobody before its end (docs/RISK.md V1123).
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
namespace g4gpu {

__host__ __device__ inline uint32_t mulhi32(uint32_t a, uint32_t b) {
#ifdef __CUDA_ARCH__
  return __umulhi(a, b);
#else
  return static_cast<uint32_t>((static_cast<uint64_t>(a) * b) >> 32);
#endif
}

/// 32-bit avalanche finalizer (the "lowbias32" constants). Used to derive a deterministic,
/// well-separated RNG key for a secondary from its parent, so a track's stream never depends
/// on nondeterministic scheduling. See docs/RISK.md, reproducibility.
__host__ __device__ inline uint32_t mix32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

/// Deterministic RNG key for a secondary. Distinct parents, distinct steps, and distinct
/// child slots within one step all yield uncorrelated keys. The key has 32 bits and is told apart from
/// another EVENT's by the counter's event word, so only tracks of one event can share one: n of them
/// have n^2 / 2^33 pairs, 0.003 for a shower of 5,000 tracks. docs/RISK.md V1123.
__host__ __device__ inline uint32_t child_rng_key(uint32_t parent_key, uint32_t parent_step,
                                                  uint32_t child_index) {
  return mix32(parent_key ^ mix32(parent_step * 0x9E3779B9u + child_index + 1u));
}

/// The seed every stream in this repository was recorded at.
inline constexpr uint32_t kDefaultRunSeed = 0xF00Du;

/// Philox's two key words for one run. Default-constructed it is the default seed's, which is what
/// every host test, tape and oracle comparison draws from.
struct RunKey {
  uint32_t k0 = 0xA341316Cu;
  uint32_t k1 = 0xC8013EA4u;
};

/// The run key of a seed: the first number of `/random/setSeeds` in the low word, the second in
/// the high one. One to one, so two different seeds never have the same key; and
/// `kDefaultRunSeed` gives the default key, so the default seed's runs are what they always were.
/// `position` is where in the stream the events are: the counter's event word holds 32 bits of it and
/// comes round again after 4.3e9 primaries in one process (15 minutes of the 6 MeV photon gate), so
/// what is above them goes in here.
__host__ __device__ inline RunKey run_key_of(uint64_t seed, uint64_t position = 0) {
  RunKey k;
  k.k0 ^= static_cast<uint32_t>(seed) ^ kDefaultRunSeed;
  k.k1 ^= static_cast<uint32_t>(seed >> 32) ^ (static_cast<uint32_t>(position >> 32) * 0x9E3779B9u);
  return k;
}

/// A primary's track key: its position in the run's stream. The constant is the default seed's old
/// `seed ^ position`, kept so that seed's showers did not move, and it is the same for every seed.
/// Distinct positions below 2^32 have distinct keys.
__host__ __device__ inline uint32_t primary_rng_key(uint32_t position) {
  return kDefaultRunSeed ^ position;
}

/// What a stream is for: the counter's top four bits. A track draws under one of the first five at
/// each step, a nucleus of the factory under one of the last four.
enum class RngPurpose : uint32_t {
  kGamma = 0u,
  kLepton = 1u,
  kHadron = 2u,
  kNeutral = 3u,
  kInteraction = 4u,
  kNucleusTypes = 8u,
  kNucleusPositions = 9u,
  kNucleusMomenta = 10u,
  kNucleusRotation = 11u,
};

/// The exit code of a random stream that ran out (host/nonfinite.cuh lists the others).
inline constexpr int kExitRngStream = 5;
inline constexpr const char* kRngStreamEnded =
    "FATAL: a random stream was drawn past its last block. The next draw would be another track's, so\n"
    "       the program stops. A step or a nucleus has made more draws than src/core/rng.cuh allows it;\n"
    "       that is a loop that does not end, or a limit to widen there (docs/RISK.md V1123).\n";

/// No draw is handed out and nothing goes on. On the card the kernel traps and the next CUDA call
/// reports it; `G4GPU_CUDA_CHECK` gives that error this name.
__host__ __device__ inline void rng_stream_ended() {
#ifdef __CUDA_ARCH__
  __trap();
#else
  std::printf("\n%s", kRngStreamEnded);
  std::fflush(stdout);
  std::exit(kExitRngStream);
#endif
}

template <typename real_t, int kBlockBits = 28, bool kStopAtDraw = (kBlockBits < 28)>
class Philox {
 public:
  /// Blocks 0 .. kLastBlock - 1 are drawn. With `kStopAtDraw` kLastBlock stops the program, so the block
  /// never carries into the bits above it; without, the carry is what `ran_past` sees.
  static constexpr uint32_t kLastBlock = (1u << kBlockBits) - 1u;

  /// Three words as they are. For the host tests, the tapes and the standalone programs.
  __host__ __device__ Philox(uint32_t event, uint32_t track, uint32_t purpose = 0,
                             RunKey run = RunKey{})
      : ctr_{0u, event, track, purpose}, key_{run.k0, run.k1}, idx_(4) {}

  /// The stream of one track's step (or one lane of a nucleus): every field in its own bits.
  __host__ __device__ static Philox of(RunKey run, uint32_t event, uint32_t track_key,
                                       uint32_t step, RngPurpose purpose, uint32_t tag = 0u) {
    Philox r(track_key, step, event, run);
    r.ctr_[0] = (static_cast<uint32_t>(purpose) << 28) | (tag << kBlockBits);
    return r;
  }

  /// The run key and the event this generator draws under, for a stream derived from it.
  __host__ __device__ RunKey run_key() const {
    RunKey k;
    k.k0 = key_[0];
    k.k1 = key_[1];
    return k;
  }
  /// Has this stream of `of` drawn past its blocks? The count goes on into the purpose's bits, and comes
  /// round after 2^32 blocks: 1.7e10 draws in one step.
  __host__ __device__ bool ran_past(RngPurpose purpose, uint32_t tag = 0u) const {
    return (ctr_[0] >> kBlockBits) != ((static_cast<uint32_t>(purpose) << (28 - kBlockBits)) | tag);
  }
  __host__ __device__ uint32_t event_word() const { return ctr_[3]; }

  /// Blocks drawn so far, and one word of the next block's counter: for the tests that count draws
  /// and that hold the layout above.
  __host__ __device__ uint32_t blocks() const { return ctr_[0] & kLastBlock; }
  __host__ __device__ uint32_t counter_word(int i) const { return ctr_[i]; }
  /// Moves to block @p b. Tests only: how else would one reach the last.
  __host__ __device__ void set_block(uint32_t b) {
    ctr_[0] = (ctr_[0] & ~kLastBlock) | (b & kLastBlock);
    idx_ = 4;
  }

  /// Uniform in (0,1). Never returns exactly 0 or 1, so log() and division are safe.
  __host__ __device__ real_t uniform() {
    if (idx_ >= 4) { advance(); idx_ = 0; }
    return uniform_from_word(buf_[idx_++]);
  }

  /// The word-to-(0,1) map, a static so a test can hand it the two extreme words. In double,
  /// `(r + 0.5) * 2^-32` is exact and lies in [2^-33, 1 - 2^-33]. In float the same expression
  /// ROUNDS: a word above 2^32 - 2^8 converts to 2^32, the half is lost, and the product is
  /// exactly 1.0f - which RandGaussQ turns into a NaN (docs/RISK.md V186) - so the float map
  /// keeps the top 23 bits, so that the half-offset sum has 24 significant bits, which is what a
  /// float carries exactly (24 bits plus the half is 25, and rounds back up to 1.0f - measured):
  /// `((r >> 9) + 0.5) * 2^-23` lies in [2^-24, 1 - 2^-24]. The double map is unchanged, and
  /// every recorded stream in this repository depends on it staying so.
  __host__ __device__ static real_t uniform_from_word(uint32_t r) {
    if constexpr (sizeof(real_t) == 4) {
      return (real_t(r >> 9) + real_t(0.5)) * real_t(1.1920928955078125e-07);  // /2^23
    } else {
      return (real_t(r) + real_t(0.5)) * real_t(2.3283064365386963e-10);  // /2^32
    }
  }

 private:
  __host__ __device__ void advance() {
    if constexpr (kStopAtDraw) {
      if ((ctr_[0] & kLastBlock) == kLastBlock) { rng_stream_ended(); }
    }
    uint32_t c[4] = {ctr_[0], ctr_[1], ctr_[2], ctr_[3]};
    uint32_t k[2] = {key_[0], key_[1]};
    for (int r = 0; r < 10; ++r) {
      const uint32_t hi0 = mulhi32(0xD2511F53u, c[0]), lo0 = 0xD2511F53u * c[0];
      const uint32_t hi1 = mulhi32(0xCD9E8D57u, c[2]), lo1 = 0xCD9E8D57u * c[2];
      c[0] = hi1 ^ c[1] ^ k[0];
      c[1] = lo1;
      c[2] = hi0 ^ c[3] ^ k[1];
      c[3] = lo0;
      k[0] += 0x9E3779B9u;
      k[1] += 0xBB67AE85u;
    }
    for (int i = 0; i < 4; ++i) { buf_[i] = c[i]; }
    ++ctr_[0];  // next block in this track's stream
  }

  uint32_t ctr_[4];
  uint32_t key_[2];
  uint32_t buf_[4]{};
  int idx_;
};

/// The generator of track @p p at its step, for @p purpose. `scene.event_base` is the window's first
/// event in the run's stream; `p.event` is the window's own index, which the scores use.
template <typename real_t, typename SceneT, typename TrackT>
__host__ __device__ inline Philox<real_t> track_rng(const SceneT& scene, const TrackT& p,
                                                    RngPurpose purpose) {
  return Philox<real_t>::of(scene.run_key, scene.event_base + static_cast<uint32_t>(p.event),
                            p.rng_key, p.step, purpose);
}

/// Stands beside a track's generator and looks at it once, on every way out of the kernel.
template <typename Rng>
struct RngEnd {
  const Rng& rng;
  RngPurpose purpose;
  __host__ __device__ ~RngEnd() {
    if (rng.ran_past(purpose)) { rng_stream_ended(); }
  }
};

}  // namespace g4gpu

