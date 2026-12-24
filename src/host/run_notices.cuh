#pragma once
//
// Lines a run ends with, about physics rather than about the machine: what hadrons lose by radiation and this port
// leaves out (docs/RISK.md V1058), and which loss tables were used (V1057).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "core/missing_radiative.cuh"
#include "core/track_buffer.cuh"
#include "physics/em/hadron_ionisation.cuh"
#include "physics/em/hadron_range.cuh"
#include "physics/em/muon_radiative.cuh"

namespace g4gpu::host {

/// hBrems and hPairProd as a share of the whole energy loss of species @p t at @p e, in the material where it is largest.
template <typename real_t>
__host__ inline double missing_radiative_share(const data::Material<real_t>* mats, int n, ParticleType t, double e) {
  double worst = 0;
  for (int m = 0; m < n; ++m) {
    const real_t k = static_cast<real_t>(e);
    const double lost = double(em::h_brem_dedx<real_t>(mats[m], t, k, k)) + double(em::mu_pair_dedx<real_t>(mats[m], t, k, k));
    const double kept = double(em::bethe_bloch_dedx<real_t>(mats[m], t, k, k));
    if (lost + kept > 0) { worst = std::max(worst, lost / (lost + kept)); }
  }
  return worst;
}

/// The energies above which the share passes 0.1%, and empty counters. The share rises with energy above 100 MeV.
template <typename real_t>
__host__ inline MissingRadiative make_missing_radiative(const data::Material<real_t>* mats, int n) {
  MissingRadiative r{};
  for (int i = 0; i < kMissingRadiativeRows; ++i) {
    if (i % 2 == 1) { r.from[i] = r.from[i - 1]; continue; }  // the sign does not enter
    double lo = std::log(1e2), hi = std::log(1e8);
    for (int k = 0; k < 16; ++k) {
      const double mid = 0.5 * (lo + hi);
      (missing_radiative_share<real_t>(mats, n, kMissingRadiativeType[i], std::exp(mid)) > 1e-3 ? hi : lo) = mid;
    }
    r.from[i] = std::exp(hi);
  }
  return r;
}

template <typename real_t>
__host__ inline void print_missing_radiative(const MissingRadiative& r, const data::Material<real_t>* mats, int n,
                                             std::FILE* out = stdout) {
  for (int i = 0; i < kMissingRadiativeRows; ++i) {
    if (r.count[i] <= 0) { continue; }
    double e = 0;
    std::memcpy(&e, &r.highest[i], sizeof e);
    std::fprintf(out,
                 "missing energy loss: %d %s began above %.3g GeV, the highest at %.4g GeV: the energy loss of these tracks is up "
                 "to %.2g%% too small, because this port has no bremsstrahlung or pair production of hadrons\n",
                 r.count[i], particle_name(kMissingRadiativeType[i]), r.from[i] / 1000, e / 1000,
                 100 * missing_radiative_share<real_t>(mats, n, kMissingRadiativeType[i], e));
  }
}

/// Does the choice of loss tables (V1057) reach this species? The four whose range table lost its spline in 11.1.1, those
/// that read theirs, and mu+ through the rates of its two radiative processes.
template <typename real_t>
__host__ inline bool loss_tables_matter(ParticleType t) {
  if (t == ParticleType::kElectron || t == ParticleType::kPositron || particle_def<real_t>(t).charge == real_t(0)) { return false; }
  return t == ParticleType::kMuonPlus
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

}  // namespace g4gpu::host
