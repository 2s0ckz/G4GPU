// Philox4x32-10 counter-based RNG. Keyed by (event, track, purpose) so a track's
// stream is independent of scheduling order and reproducible run to run.
//
// WHERE THE RUN'S SEED GOES (P64, docs/RISK.md V1122). Into Philox's own key words, `RunKey`, and
// nowhere else. The counter holds what tells two draws of ONE run apart - the block, the track's
// key, its step, the purpose - and until P64 the seed was in there too, as `seed ^ event` in the
// primary's track key: an XOR with a small constant only permutes the events 0..N-1, so two runs
// whose seeds differed below the bits N spans ran the same showers in another order. Philox's
// output for one key is a bijection of the counter and for another key an unrelated one, so two
// seeds share nothing at any number of events.
//
// EVERY generator built from a track takes the run key: `Philox(p.rng_key, p.step, purpose,
// scene.run_key)`, and a nucleus the factory builds for a cascade that cascade's
// (`Philox::run_key`). A site that left it out would draw the default seed's numbers whatever the
// seed is; tests/test_seeds.cu reads the sources for one.
#pragma once
#include <cstdint>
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
/// child slots within one step all yield uncorrelated keys. The key has 32 bits, so tracks of one
/// run do collide: with N tracks a given one shares its key with another with probability about
/// N / 2^32, 2.3% at 1e8 tracks and 21% at 1e9. Two tracks with one key draw the same numbers at
/// equal step counts. Each one's own distribution is right, so no mean is biased; what they lose
/// is independence of each other, and the variance of a sum over the run grows by at most that same
/// fraction N / 2^32 - reached only if the pairs were also the same particle at the same energy and
/// place. docs/RISK.md V1122 weighs a wider key.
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
/// `position` is where in the stream the events are: a primary's track key holds 32 bits of it and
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

template <typename real_t>
class Philox {
 public:
  __host__ __device__ Philox(uint32_t event, uint32_t track, uint32_t purpose = 0,
                             RunKey run = RunKey{})
      : ctr_{0u, event, track, purpose}, key_{run.k0, run.k1}, idx_(4) {}

  /// The run key this generator draws under, for a stream derived from it.
  __host__ __device__ RunKey run_key() const {
    RunKey k;
    k.k0 = key_[0];
    k.k1 = key_[1];
    return k;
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

}  // namespace g4gpu
