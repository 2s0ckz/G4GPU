#pragma once
//
// Lines a run ends with, about physics rather than about the machine: which loss tables were used (docs/RISK.md V1057).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "core/track_buffer.cuh"
#include "physics/em/hadron_ionisation.cuh"
#include "physics/em/hadron_range.cuh"
#include "physics/em/muon_radiative.cuh"

namespace g4gpu::host {

/// Does the choice of loss tables (V1057) reach this species? The four whose range table lost its spline in 11.1.1, those
/// that read theirs, and mu+, pi+, K+ and the proton through the rates of their two radiative processes.
template <typename real_t>
__host__ inline bool loss_tables_matter(ParticleType t) {
  if (t == ParticleType::kElectron || t == ParticleType::kPositron || particle_def<real_t>(t).charge == real_t(0)) { return false; }
  return em::radiative_row(t) >= 0
         || !em::hadron_table_uses_spline(em::hadron_species_of<real_t>(t), em::LossTables::k11_1_1);
}

/// @param peak_live tracks of each species alive at once, by `species_index`.
template <typename real_t>
__host__ inline void print_loss_tables(const int* peak_live, std::FILE* out = stdout) {
  bool any = false;
  for (int t = 0; t < static_cast<int>(ParticleType::kNumTypes); ++t) {
    const int sp = species_index(static_cast<ParticleType>(t));
    any = any || (sp >= 0 && peak_live[sp] > 0 && loss_tables_matter<real_t>(static_cast<ParticleType>(t)));
  }
  if (!any) { return; }
  std::fprintf(out, "loss tables of muons and negative hadrons: %s\n",
               em::loss_tables_choice() == em::LossTables::kRepaired
                   ? "as repaired in Geant4 11.1.2 (G4GPU_LOSS_TABLES=11.1.1 for the released ones)"
                   : "of Geant4 11.1.1 as released, with its problem 2531 (G4GPU_LOSS_TABLES)");
}

/// Whose depth depends on the length of the steps (docs/RISK.md V1245): all charged particles but electrons.
template <typename real_t>
__host__ inline void print_step_range(const int* peak_live, std::FILE* out = stdout) {
  for (int t = 0; t < static_cast<int>(ParticleType::kNumTypes); ++t) {
    const ParticleType type = static_cast<ParticleType>(t);
    const int sp = species_index(type);
    if (sp < 0 || peak_live[sp] <= 0 || type == ParticleType::kElectron || type == ParticleType::kPositron || particle_def<real_t>(type).charge == real_t(0)) { continue; }
    std::fprintf(out, "energy loss of muons, hadrons and ions: %s\n",
                 em::step_range_choice() == em::StepRange::kRepaired
                     ? "50 points per decade, linLossLimit 1e-6 (G4GPU_STEP_RANGE=11.1.1 for Geant4's 7 and 0.01)"
                     : "7 points per decade as in Geant4, short steps go up to 1.4 mm too deep (G4GPU_STEP_RANGE=repaired)");
    return;
  }
}

}  // namespace g4gpu::host
