// The e+- discrete rates as Geant4 11.1.1 draws them: the lambda tables of `eIoni` and `eBrem`
// and the INTEGRAL APPROACH of G4VEnergyLossProcess and G4VEmProcess (P44, docs/RISK.md V351,
// closing the half of V78 that a lepton uses).
//
// WHAT GEANT4 DOES, and what this port did until P44.
//
// `G4VEnergyLossProcess::PostStepGetPhysicalInteractionLength` does not evaluate the model's
// cross section at the pre-step energy. It reads its LAMBDA TABLE - a `G4PhysicsLogVector` per
// couple, built by `G4EmTableUtil::BuildLambdaTable` from the model on the EM parameters' grid,
// splined - and not at the pre-step energy either: `ComputeLambdaForScaledEnergy` takes the
// largest value the cross section can reach over the energies the step will pass through
// ("preStepLambda"), and `PostStepDoIt` then REJECTS the interaction with probability
// `1 - lambda(E_post)/preStepLambda`:
//
//     // Integral approach                                   G4VEnergyLossProcess.cc:1002
//     if (fXSType != fEmNoIntegral) {
//       G4double lx = GetLambdaForScaledEnergy(postStepScaledEnergy, logFinalT + logMassRatio);
//       lx = std::max(lx, 0.0);
//       if(preStepLambda*G4UniformRand() >= lx) { return &fParticleChange; }
//     }
//
// That is thinning: an interaction process of rate preStepLambda, each point kept with the
// ratio of the true rate there to the majorant, which samples the rate lambda(E(s)) ALONG the
// step rather than lambda(E_pre) over all of it. The port drew `-log(u)/sigma_model(E_pre)`.
// Above the cross section's peak the rate RISES as the particle slows - a Moller cross section
// with a fixed cut goes as ~1/(beta^2 E) - so the pre-step value is the minimum over the step and
// every step under-produced. In a dense material, where the e- cut is 280-460 keV, the discrete
// share of the loss is small and so is the error; in a GAS, where the cut is the 990 eV floor,
// almost all of a 100 keV electron's loss is delta rays above the cut and the error is the dose:
// V350's tape counts 4.1% fewer delta rays in air per 100 keV electron than Geant4, which is the
// air row's -1.5% (V341) together with the boundary deposit of V351's first commit.
//
// WHAT IS TRANSCRIBED, function by function (11.1.1):
//
//   G4VEnergyLossProcess::BuildLambdaTable    scale = 7*lrint(log10(1e8/1e-4))/ln(1e12)
//   G4EmTableUtil::BuildLambdaTable           emin = MinPrimaryEnergy (2*cut for e- eIoni, cut
//                                             for e+ eIoni and for eBrem); startNull when that
//                                             is above minKinEnergy (0.1 keV - always, the cut
//                                             floor is 990 eV); emax 100 TeV; max(bin, 5);
//                                             splined (`spline` defaults to true)
//   G4EmModelManager::FillLambdaVector        the model's CrossSection(e, cut, DBL_MAX); eBrem's
//                                             two models joined at 1 GeV by `(1 + del/e)`, which
//                                             is `data::brems_dedx_xs`'s own boundary factor
//   G4EmUtility::FindCrossSectionMax          eIoni's peak per couple (fEmOnePeak)
//   G4EmUtility::FillPeaksStructure           eBrem's two peaks (fEmTwoPeaks), with
//                                             SetLambdaTable's fall-backs to one peak and to
//                                             fEmIncreasing
//   ComputeLambdaForScaledEnergy              the majorant, below
//   PostStepDoIt's rejection                  `accept`, below
//   G4VEmProcess, fEmDecreasing               e+ annihilation in flight (G4eplusAnnihilation:
//                                             no table, `SetCrossSectionType(fEmDecreasing)`):
//                                             majorant at lambdaFactor*E, rejection at E_post
//   G4VEmProcess, CoulombScat                 seven nodes a decade from 100 MeV, LINEAR (fEmIncreasing;
//                                             P52, docs/RISK.md V1061)
//
// THE ENERGY OF THE MAJORANT TRAVELS WITH THE TRACK (docs/RISK.md V1065). Geant4 keeps `preStepLambda` and `mfpKinEnergy`
// from step to step and takes new ones when the energy leaves the window they were made for. While the value is a majorant
// of the rate over the step, thinning samples the same process whichever it is. Where a step loses more than the window the
// rate is the majorant's, and then it matters which one it is. The interaction length is redrawn each step, which is exact.
#pragma once
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <vector>

#include "data/brems_data.cuh"
#include "data/g4spline.hh"
#include "data/material_rows.cuh"
#include "data/materials.cuh"
#include "data/rayleigh_data.cuh"
#include "physics/em/annihilation.cuh"
#include "physics/em/coulomb_scattering.cuh"
#include "physics/em/electron_processes.cuh"
#include "physics/em/em_element_selector.cuh"
#include "physics/em/em_lambda_table.cuh"
#include "physics/em/gamma_processes.cuh"
#include "physics/em/pair_production.cuh"

namespace g4gpu::em {

/// Nodes a lambda vector can have. The longest is a vector from the 990 eV cut floor to 100 TeV:
/// `lrint(84/ln(1e12) * ln(1e8/9.9e-4))` = 77 bins, 78 nodes. The builder refuses more by name.
constexpr int kLepLamMaxNodes = 96;

/// `G4EmParameters::LambdaFactor()`, 0.8 by default (printed by every Geant4 run as "X-section
/// factor for integral approach 0.8").
template <typename real_t> __host__ __device__ constexpr real_t kLambdaFactor() {
  return real_t(0.8);
}

/// One `G4PhysicsLogVector`, on the device. `LogVecHost` is the host builder of the same object. @p kNodes: room for that many.
template <typename real_t, int kNodes = kLepLamMaxNodes>
struct LepLamVec {
  int n = 0;  ///< nodes; 0 = no vector (no rate)
  bool spline = false;
  real_t edge_min = 0, edge_max = 0, inv_dbin = 0, log_emin = 0;
  real_t e[kNodes];
  real_t v[kNodes];
  real_t d2[kNodes];

  /// `G4PhysicsVector::LogVectorValue(e, loge)` - `LogVecHost::log_value` line for line.
  /// `Value(e)` is the same number: for a log vector `GetBin` is `ComputeLogVectorBin(G4Log(e))`.
  __host__ __device__ real_t value(real_t en, real_t loge) const {
    if (n == 0) { return real_t(0); }
    if (en > edge_min && en < edge_max) {
      const int idxmax = n - 2;
      int idx = static_cast<int>((loge - log_emin) * inv_dbin);
      if (idx > idxmax) { idx = idxmax; }
      const real_t x1 = e[idx];
      const real_t dl = e[idx + 1] - x1;
      const real_t y1 = v[idx];
      const real_t dy = v[idx + 1] - y1;
      const real_t b = (en - x1) / dl;
      real_t res = y1 + b * dy;
      if (spline) {
        const real_t c0 = (real_t(2) - b) * d2[idx];
        const real_t c1 = (real_t(1) + b) * d2[idx + 1];
        res += (b * (b - real_t(1))) * (c0 + c1) * (dl * dl * (real_t(1) / real_t(6)));
      }
      return res;
    }
    return (en <= edge_min) ? v[0] : v[n - 1];
  }
};

/// `G4TwoPeaksXS`.
template <typename real_t>
struct LepTwoPeaks {
  real_t e1peak, e1deep, e2peak, e2deep, e3peak;
};

/// `G4CrossSectionType` and `G4HadXSType` in one: the two enumerate the same five shapes.
enum class XsShape : int { kNone = 0, kIncreasing, kDecreasing, kOnePeak, kTwoPeaks };

/// THE INTEGRAL APPROACH'S CHOICE OF ENERGY: `G4VEnergyLossProcess::ComputeLambdaForScaledEnergy`,
/// `G4VEmProcess::ComputeIntegralLambda` and `G4HadronicProcess::UpdateCrossSectionAndMFP`, which
/// are one function written three times. Returns the energy `preStepLambda` belongs to and leaves it
/// in @p cached - Geant4's `mfpKinEnergy`, where <= 0 stands for its DBL_MAX ("none").
///
/// @param e        the (scaled) kinetic energy at the start of the step
/// @param epeak    kOnePeak's peak, DBL_MAX where the material has none
/// @param pk       kTwoPeaks' structure
/// @param decreasing_floor  `minKinEnergy` of G4HadronicProcess's fHadDecreasing; 0 for a
///                 G4VEmProcess, whose fEmDecreasing has none
template <typename real_t>
__host__ __device__ inline real_t integral_energy(XsShape shape, real_t epeak,
                                                  const LepTwoPeaks<real_t>& pk, real_t e,
                                                  real_t decreasing_floor, real_t& cached) {
  const real_t lf = kLambdaFactor<real_t>();
  const real_t inv = real_t(1) / lf;
  const bool none = !(cached > real_t(0));
  // "e*invLambdaFactor < mfpKinEnergy" and "e < mfpKinEnergy", with none = DBL_MAX.
  const bool far_below = none || (e * inv < cached);
  const bool below = none || (e < cached);
  if (shape == XsShape::kIncreasing) {
    if (far_below) { cached = e; }
    return cached;
  }
  if (shape == XsShape::kDecreasing) {
    if (none || (below && cached > decreasing_floor)) { cached = fmax(e * lf, decreasing_floor); }
    return cached;
  }
  if (shape == XsShape::kOnePeak) {
    if (e <= epeak) {
      if (far_below) { cached = e; }
    } else if (below) {
      cached = fmax(epeak, e * lf);
    }
    return cached;
  }
  if (shape == XsShape::kTwoPeaks) {
    const bool at_or_below = none || (e <= cached);
    if (e <= pk.e1peak) {
      if (far_below) { cached = e; }
    } else if (e <= pk.e1deep) {
      if (at_or_below || cached >= pk.e1deep) { cached = fmax(pk.e1peak, e * lf); }
    } else if (e <= pk.e2peak) {
      if (far_below) { cached = e; }
    } else if (e <= pk.e2deep) {
      if (at_or_below || cached >= pk.e2deep) { cached = fmax(pk.e2peak, e * lf); }
    } else if (e <= pk.e3peak) {
      if (far_below) { cached = e; }
    } else if (at_or_below) {
      cached = fmax(pk.e3peak, e * lf);
    }
    return cached;
  }
  return e;  // no integral approach: the cross section at the step's own energy, nothing carried
}

/// eIoni, eBrem and CoulombScat of e- [0] and e+ [1] in one material.
template <typename real_t>
struct LeptonLambdaRow {
  LepLamVec<real_t> ioni[2];
  LepLamVec<real_t> brem[2];
  LepLamVec<real_t> coul[2];
  real_t ioni_epeak[2];  ///< `theEnergyOfCrossSectionMax`, DBL_MAX: none
  real_t brem_epeak[2];  ///< the same, when eBrem fell back to one peak
  LepTwoPeaks<real_t> brem_peaks[2];
};

/// The rows, and the processes' cross-section types, which Geant4 decides from all materials together.
template <typename real_t>
struct LeptonLambdaTables : data::MaterialRows<LeptonLambdaTables<real_t>, LeptonLambdaRow<real_t>> {
  int n_materials = 0;
  XsShape ioni_type[2];
  XsShape brem_type[2];

  /// `GetLambdaForScaledEnergy`: the vector's value (`fFactor` is 1 without biasing; the mass
  /// ratio of an e+- is 1, so the scaled energy is the kinetic energy).
  __host__ __device__ static real_t lam(const LepLamVec<real_t>& vec, real_t e) {
    return vec.value(e, log(e));
  }

  /// `preStepLambda`, 1/mm: the table at the energy `ComputeLambdaForScaledEnergy` picks. @p cached is that energy, the
  /// one of the step before on entry, <= 0 for none.
  __host__ __device__ real_t ioni_majorant(int mat, bool pos, real_t e, real_t& cached) const {
    const int p = pos ? 1 : 0;
    const LeptonLambdaRow<real_t>& t = this->row(mat);
    return lam(t.ioni[p], integral_energy(ioni_type[p], t.ioni_epeak[p], t.brem_peaks[p], e, real_t(0), cached));
  }
  __host__ __device__ real_t brem_majorant(int mat, bool pos, real_t e, real_t& cached) const {
    const int p = pos ? 1 : 0;
    const LeptonLambdaRow<real_t>& t = this->row(mat);
    return lam(t.brem[p], integral_energy(brem_type[p], t.brem_epeak[p], t.brem_peaks[p], e, real_t(0), cached));
  }
  __host__ __device__ real_t coul_majorant(int mat, bool pos, real_t e, real_t& cached) const {
    return lam(this->row(mat).coul[pos ? 1 : 0],
               integral_energy(XsShape::kIncreasing, real_t(0), LepTwoPeaks<real_t>{}, e, real_t(0), cached));
  }

  /// CoulombScat after the step. This and `coul_majorant` only from the model's activation limit, 100 MeV, up - the caller's.
  __host__ __device__ real_t coul_at(int mat, bool pos, real_t e) const {
    return lam(this->row(mat).coul[pos ? 1 : 0], e);
  }
  /// `lx` of the rejection: the table at the POST-step energy.
  __host__ __device__ real_t ioni_post(int mat, bool pos, real_t e) const {
    return (e > real_t(0)) ? fmax(lam(this->row(mat).ioni[pos ? 1 : 0], e), real_t(0)) : real_t(0);
  }
  __host__ __device__ real_t brem_post(int mat, bool pos, real_t e) const {
    return (e > real_t(0)) ? fmax(lam(this->row(mat).brem[pos ? 1 : 0], e), real_t(0)) : real_t(0);
  }
};

/// G4eplusAnnihilation, `fEmDecreasing` and no table: `ComputeIntegralLambda`'s
/// `preStepLambda = GetCurrentLambda(e*lambdaFactor)` - the model, through `ComputeCurrentLambda` - taken anew
/// when the energy falls below that one.
template <typename real_t>
__host__ __device__ inline real_t annihilation_majorant(const data::Material<real_t>& m,
                                                        real_t e, real_t& cached) {
  return annihilation_xs(m, integral_energy(XsShape::kDecreasing, real_t(0), LepTwoPeaks<real_t>{}, e, real_t(0), cached));
}

/// The rejection itself: `preStepLambda*G4UniformRand() >= lx` means NO interaction.
template <typename real_t, typename Rng>
__host__ __device__ inline bool integral_accept(real_t pre_step_lambda, real_t lx, Rng& rng) {
  return !(pre_step_lambda * rng.uniform() >= fmax(lx, real_t(0)));
}

// ------------------------------------------------------------------------------- host builder

/// `G4EmTableUtil::BuildLambdaTable` for one couple of a G4VEnergyLossProcess, into `out`. With @p min_kin
/// = the process's own `minKinEnergy` and no spline it is the overload for a G4VEmProcess.
/// `xs(e)` is the model's `CrossSection(couple, particle, e, cut, DBL_MAX)`, 1/mm.
template <typename real_t, typename XsFn>
__host__ inline bool build_eloss_lambda_vec(double min_primary_energy, XsFn xs,
                                            LepLamVec<real_t>& out, bool spline = true,
                                            double min_kin = kEmParamMinKinEnergy) {
  double scale = kEmParamMaxKinEnergy / kEmParamMinKinEnergy;
  const int nbin = kEmParamBinsPerDecade * g4_lrint(std::log10(scale));
  scale = nbin / std::log(scale);
  bool start_null = true;
  double emin = min_primary_energy;
  if (min_kin > emin) {
    emin = min_kin;
    start_null = false;
  }
  double emax = kEmParamMaxKinEnergy;
  if (emax <= emin) { emax = 2 * emin; }
  int bin = g4_lrint(scale * std::log(emax / emin));
  if (bin < 5) { bin = 5; }
  LogVecHost h;
  h.make(emin, emax, bin, spline);
  if (h.n() > kLepLamMaxNodes) {
    std::printf("FATAL: an e+- lambda vector of %d nodes is past kLepLamMaxNodes = %d\n", h.n(),
                kLepLamMaxNodes);
    return false;
  }
  for (int j = 0; j < h.n(); ++j) {
    double cross = xs(h.e[static_cast<std::size_t>(j)]);
    if (j == 0 && start_null) { cross = 0.0; }
    h.v[static_cast<std::size_t>(j)] = (cross > 0.0) ? cross : 0.0;
  }
  h.fill_second_derivatives();
  out.n = h.n();
  out.spline = h.spline;
  out.edge_min = static_cast<real_t>(h.edge_min);
  out.edge_max = static_cast<real_t>(h.edge_max);
  out.inv_dbin = static_cast<real_t>(h.inv_dbin);
  out.log_emin = static_cast<real_t>(h.log_emin);
  for (int j = 0; j < h.n(); ++j) {
    out.e[j] = static_cast<real_t>(h.e[static_cast<std::size_t>(j)]);
    out.v[j] = static_cast<real_t>(h.v[static_cast<std::size_t>(j)]);
    out.d2[j] = h.spline ? static_cast<real_t>(h.d2[static_cast<std::size_t>(j)]) : real_t(0);
  }
  return true;
}

/// `G4EmUtility::FindCrossSectionMax` over one process's vectors (one per couple). Returns
/// false - Geant4's null pointer - when no vector has a peak. @p vec(m) and @p epeak(m) are the vector of a material and the place
/// for its answer.
template <typename real_t, typename Vec, typename Peak>
__host__ inline bool find_cross_section_max(Vec vec, int n, Peak epeak) {
  bool is_peak = false;
  for (int i = 0; i < n; ++i) {
    epeak(i) = static_cast<real_t>(DBL_MAX);
    const auto& pv = vec(i);
    double xs = 0.0, ee = 0.0;
    for (int j = 0; j < pv.n; ++j) {
      const double e = pv.e[j];
      const double ss = pv.v[j];
      if (ss >= xs) {
        xs = ss;
        ee = e;
        continue;
      }
      is_peak = true;
      epeak(i) = static_cast<real_t>(ee);
      break;
    }
  }
  return is_peak;
}

/// `G4EmUtility::FillPeaksStructure`, without the base-material loop (B1 and every scene this
/// engine builds has no base materials: `GetBaseMaterialFlag()` is false). Returns false - the
/// null pointer - when no vector has a deep. @p out(m) is the place for a material's peaks.
template <typename real_t, typename Vec, typename Peaks>
__host__ inline bool fill_peaks_structure(Vec vec, int n, Peaks out) {
  bool is_deep = false;
  for (int i = 0; i < n; ++i) {
    const auto& pv = vec(i);
    double ee = 0.0, xs = 0.0;
    double e1peak = DBL_MAX, e1deep = DBL_MAX, e2peak = DBL_MAX, e2deep = DBL_MAX,
           e3peak = DBL_MAX;
    for (int j = 0; j < pv.n; ++j) {
      const double e = pv.e[j];
      const double ss = pv.v[j];
      if (e1peak == DBL_MAX) {
        if (ss >= xs) {
          xs = ss;
          ee = e;
          continue;
        } else {
          e1peak = ee;
        }
      }
      if (e1deep == DBL_MAX) {
        if (ss <= xs) {
          xs = ss;
          ee = e;
          continue;
        } else {
          e1deep = ee;
          is_deep = true;
        }
      }
      if (e2peak == DBL_MAX) {
        if (ss >= xs) {
          xs = ss;
          ee = e;
          continue;
        } else {
          e2peak = ee;
        }
      }
      if (e2deep == DBL_MAX) {
        if (ss <= xs) {
          xs = ss;
          ee = e;
          continue;
        } else {
          e2deep = ee;
          break;
        }
      }
      if (e3peak == DBL_MAX) {
        if (ss >= xs) {
          xs = ss;
          ee = e;
          continue;
        } else {
          e3peak = ee;
        }
      }
    }
    out(i) = LepTwoPeaks<real_t>{static_cast<real_t>(e1peak), static_cast<real_t>(e1deep),
                                 static_cast<real_t>(e2peak), static_cast<real_t>(e2deep),
                                 static_cast<real_t>(e3peak)};
  }
  return is_deep;
}

/// The four processes' tables for every material of the scene. `sb` must hold the
/// Seltzer-Berger tables of every element of `mats` (the brems model needs them).
template <typename real_t>
__host__ inline bool build_lepton_lambda_tables(const data::Material<real_t>* mats, int n,
                                                const data::SBTableSet<real_t>& sb,
                                                LeptonLambdaTables<real_t>& out) {
  out.need(n, "the e+- lambda tables");
  out.n_materials = n;
  const bool made = data::for_each_material(n, [&](int m) {
    const data::Material<real_t>& mat = mats[m];
    LeptonLambdaRow<real_t>& row = out.row(m);
    for (int p = 0; p < 2; ++p) {
      const bool pos = (p == 1);
      // eIoni: the secondary is an electron for both species, so the electron cut.
      const double ecut = static_cast<double>(mat.cut_electron);
      const double ioni_min = pos ? ecut : 2.0 * ecut;  // G4eIonisation::MinPrimaryEnergy
      if (!build_eloss_lambda_vec<real_t>(
              ioni_min,
              [&](double e) {
                return static_cast<double>(
                    delta_ray_xs<real_t>(mat, static_cast<real_t>(e), pos, mat.cut_electron));
              },
              row.ioni[p])) {
        return false;
      }
      // eBrem: G4VEnergyLossProcess::MinPrimaryEnergy, the gamma cut.
      const data::BremsBoundary<real_t> bnd = data::brems_boundary<real_t>(mat, sb, pos);
      if (!build_eloss_lambda_vec<real_t>(
              static_cast<double>(mat.cut_gamma),
              [&](double e) {
                real_t dedx = 0, xs = 0;
                data::brems_dedx_xs<real_t>(mat, sb, bnd, static_cast<real_t>(e), pos, dedx, xs);
                return static_cast<double>(xs);
              },
              row.brem[p])) {
        return false;
      }
      // CoulombScat: `SetMinKinEnergy(100 MeV)`, and its MinPrimaryEnergy, which is above that only
      // where there is little but hydrogen (203 MeV in pure hydrogen).
      const ParticleType t = pos ? ParticleType::kPositron : ParticleType::kElectron;
      if (!build_eloss_lambda_vec<real_t>(
              static_cast<double>(coulomb_process_min_primary_energy<real_t>(
                  units::electron_mass_c2<real_t>(), mat.inv_a23)),
              [&](double e) {
                return static_cast<double>(
                    coulomb_xs_per_volume<real_t>(mat, t, static_cast<real_t>(e),
                                                  coulomb_secondary_cut(mat.range_cut_proton), real_t(-1),
                                                  real_t(-1)));
              },
              row.coul[p], /*spline=*/false,
              static_cast<double>(kMscEnergyLimit<real_t>()))) {
        return false;
      }
    }
    return true;
  });
  if (!made) { return false; }
  for (int p = 0; p < 2; ++p) {
    const auto ioni = [&](int m) -> const LepLamVec<real_t>& { return out.row(m).ioni[p]; };
    const auto brem = [&](int m) -> const LepLamVec<real_t>& { return out.row(m).brem[p]; };
    // eIoni: fEmOnePeak (G4VEnergyLossProcess's default), and fEmIncreasing if no couple peaks.
    out.ioni_type[p] = find_cross_section_max<real_t>(ioni, n, [&](int m) -> real_t& { return out.row(m).ioni_epeak[p]; })
                           ? XsShape::kOnePeak
                           : XsShape::kIncreasing;
    // eBrem: fEmTwoPeaks; SetLambdaTable falls back to one peak, then to increasing.
    if (fill_peaks_structure<real_t>(brem, n, [&](int m) -> LepTwoPeaks<real_t>& { return out.row(m).brem_peaks[p]; })) {
      out.brem_type[p] = XsShape::kTwoPeaks;
      for (int m = 0; m < n; ++m) { out.row(m).brem_epeak[p] = static_cast<real_t>(DBL_MAX); }
    } else {
      out.brem_type[p] = find_cross_section_max<real_t>(brem, n, [&](int m) -> real_t& { return out.row(m).brem_epeak[p]; })
                             ? XsShape::kOnePeak
                             : XsShape::kIncreasing;
    }
  }
  return true;
}

}  // namespace g4gpu::em
