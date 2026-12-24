#pragma once
//
// The bremsstrahlung and pair production of pions, kaons, protons and antiprotons (Geant4's hBrems and hPairProd,
// which QBBC gives to exactly these six) are not transported. Every run counts the tracks for which that matters, so
// that no run leaves it out in silence (docs/RISK.md V1058).

#include <cuda_runtime.h>

#include <cstring>

#include "core/particle.cuh"

namespace g4gpu {

constexpr int kMissingRadiativeRows = 6;
constexpr ParticleType kMissingRadiativeType[kMissingRadiativeRows] = {
    ParticleType::kPionPlus,  ParticleType::kPionMinus, ParticleType::kKaonPlus,
    ParticleType::kKaonMinus, ParticleType::kProton,    ParticleType::kAntiProton};
__host__ __device__ constexpr int missing_radiative_row(ParticleType t) {
  return t == ParticleType::kPionPlus     ? 0
         : t == ParticleType::kPionMinus  ? 1
         : t == ParticleType::kKaonPlus   ? 2
         : t == ParticleType::kKaonMinus  ? 3
         : t == ParticleType::kProton     ? 4
         : t == ParticleType::kAntiProton ? 5
                                          : -1;
}

struct MissingRadiative {
  double from[kMissingRadiativeRows];  ///< MeV; above it more than 0.1% of the energy loss is missing
  int count[kMissingRadiativeRows];    ///< tracks that began above it
  unsigned long long highest[kMissingRadiativeRows];  ///< the bits of the highest energy; positive doubles sort as integers
};

/// Called on a track's FIRST step, where its energy is the highest it will have: one atomic a track, none a step.
template <ParticleType kType>
__host__ __device__ inline void note_missing_radiative(MissingRadiative* m, unsigned int step, double ekin) {
  if constexpr (missing_radiative_row(kType) >= 0) {
    constexpr int row = missing_radiative_row(kType);
    if (step != 0u || m == nullptr || !(ekin > m->from[row])) { return; }
    unsigned long long bits = 0;
    std::memcpy(&bits, &ekin, sizeof bits);
#ifdef __CUDA_ARCH__
    atomicAdd(&m->count[row], 1);
    atomicMax(&m->highest[row], bits);
#else
    ++m->count[row];
    if (bits > m->highest[row]) { m->highest[row] = bits; }
#endif
  }
}

}  // namespace g4gpu
