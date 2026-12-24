// The discrete rates of muons, hadrons and ions as Geant4 11.1.1 draws them: the lambda tables of
// muIoni, muBrems, muPairProd, hIoni, ionIoni and CoulombScat, and the INTEGRAL APPROACH with the
// one number it carries from step to step (P52, docs/RISK.md V1040-, closing V78 for these species).
// `em/lepton_lambda.cuh` is the e+- half and its header explains the scheme; this file is what
// differs for a heavy particle.
//
// WHICH TABLE A PARTICLE READS (from each process's constructor and InitialiseEnergyLossProcess):
//
//   muIoni      mu- and mu+ each their own; splined; from MinPrimaryEnergy (tmax = the e- cut)
//   muBrems     ONE process on both muons (G4EmBuilder), its table built for mu+; not splined
//               (`SetSpline(false)`); from 100 MeV
//   muPairProd  the same, from 850 MeV
//   hIoni       proton, anti_proton, pi+-, K+- each their own; every other species its BASE
//               particle's at E*massRatio, times chargeSqRatio - the deuteron and the triton read
//               the PROTON's (`hadron_base_particle`)
//   ionIoni     alpha its own, with no factor (CheckIon excludes it by name); He3 and every nucleus
//               GenericIon's at E*massRatio, times the effective charge squared refreshed each step
//   CoulombScat one per charge pair for mu, pi, K (the vector of the positive one); p and
//               anti_proton each their own; not splined; a tabulated zero at its first node
//
//   muBrems, muPairProd, hBrems, hPairProd: one per mass (`radiative_row`)
//
// THE CACHE IS PHYSICS HERE. lepton_lambda.cuh draws every step against a fresh majorant and says
// why that is the same distribution: any majorant thins to the same process. That holds only where
// the cross section has the shape its TYPE says. For these species it often has not:
//
//   * CoulombScat is `fEmIncreasing` for every particle and its cross section FALLS with energy
//     above a few MeV to a few tens of MeV;
//   * hIoni, muIoni and ionIoni are `fEmOnePeak` and rise again above a deep (a proton in water from
//     1.7 GeV, a muon from 190 MeV);
//   * d, t, He3, alpha and every ion have `fHadIncreasing` elastic and inelastic cross sections, and
//     a nucleus's inelastic cross section rises as it slows; K-, anti_proton and the anti-nuclei
//     have `fHadDecreasing` ones.
//
// There `preStepLambda` is BELOW the true rate, the rejection cannot add what was not drawn, and
// the rate Geant4 applies is `min(preStepLambda, lambda(E_post))` with `preStepLambda` the value at
// the energy it was last computed for - up to 1/0.8 of the current one. Triton 100 MeV/n in water:
// 1.0% less dose than with the cross section at every step's own energy, on Geant4's own switch
// (`G4HadronicParameters::SetEnableIntegralInelasticXS`). So the scheme is carried whole.
//
// WHAT IS CARRIED IS AN ENERGY AND NOT A CROSS SECTION. `mfpKinEnergy` and `preStepLambda` are set
// together, always as `preStepLambda = lambda(mfpKinEnergy)` in the current material, and both are
// forgotten when the material changes. So the energy alone determines the pair, and evaluating the
// table (or the hadronic cross section) at it costs what evaluating it at the track's energy did.
//
// The interaction length is still redrawn every step: each of these processes charges a step at the
// length it was taken with, so the redraw is exact (`TrackState::ngp_left`'s note).
#pragma once
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "physics/em/coulomb_scattering.cuh"
#include "physics/em/hadron_delta.cuh"
#include "physics/em/hadron_range.cuh"
#include "physics/em/lepton_lambda.cuh"
#include "physics/em/muon_radiative.cuh"

namespace g4gpu::em {

/// `G4HadronicProcess::minKinEnergy`, 1 MeV: `fHadDecreasing`'s floor and the first energy of the
/// peak search.
template <typename real_t> __host__ __device__ constexpr real_t kHadIntegralMinEnergy() {
  return real_t(1);
}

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

// ---------------------------------------------------------------------------------- the rows

constexpr int kNumHadIoniRows = 10;
constexpr int kNumHadCoulRows = 5;
constexpr int kNumHadPeakRows = 4;

/// The ionisation table a species reads, by its base particle. -1: none (a neutral).
__host__ __device__ inline int hadron_ioni_row(ParticleType t) {
  switch (hadron_base_particle(t)) {
    case ParticleType::kProton: return 0;
    case ParticleType::kAntiProton: return 1;
    case ParticleType::kPionPlus: return 2;
    case ParticleType::kPionMinus: return 3;
    case ParticleType::kKaonPlus: return 4;
    case ParticleType::kKaonMinus: return 5;
    case ParticleType::kMuonPlus: return 6;
    case ParticleType::kMuonMinus: return 7;
    case ParticleType::kAlpha: return 8;
    case ParticleType::kGenericIon: return 9;
    default: return -1;
  }
}
/// The species whose model fills a row.
__host__ __device__ inline ParticleType hadron_ioni_row_species(int row) {
  constexpr ParticleType t[kNumHadIoniRows] = {
      ParticleType::kProton,   ParticleType::kAntiProton, ParticleType::kPionPlus,
      ParticleType::kPionMinus, ParticleType::kKaonPlus,  ParticleType::kKaonMinus,
      ParticleType::kMuonPlus, ParticleType::kMuonMinus,  ParticleType::kAlpha,
      ParticleType::kGenericIon};
  return t[row];
}
/// The CoulombScat table: one per charge pair but for the proton's. -1: no such process, or an e+-.
__host__ __device__ inline int hadron_coul_row(ParticleType t) {
  switch (t) {
    case ParticleType::kProton: return 0;
    case ParticleType::kAntiProton: return 1;
    case ParticleType::kPionPlus: case ParticleType::kPionMinus: return 2;
    case ParticleType::kKaonPlus: case ParticleType::kKaonMinus: return 3;
    case ParticleType::kMuonPlus: case ParticleType::kMuonMinus: return 4;
    default: return -1;
  }
}
__host__ __device__ inline ParticleType hadron_coul_row_species(int row) {
  constexpr ParticleType t[kNumHadCoulRows] = {ParticleType::kProton, ParticleType::kAntiProton,
                                               ParticleType::kPionPlus, ParticleType::kKaonPlus,
                                               ParticleType::kMuonPlus};
  return t[row];
}
/// The species whose hadronic cross sections have peaks to look up: p, pi+-, K+. -1 for the rest.
__host__ __device__ inline int hadron_peak_row(ParticleType t) {
  switch (t) {
    case ParticleType::kProton: return 0;
    case ParticleType::kPionPlus: return 1;
    case ParticleType::kPionMinus: return 2;
    case ParticleType::kKaonPlus: return 3;
    default: return -1;
  }
}

/// One hadronic process's shape and peaks for one of the four species that have them.
template <typename real_t>
struct HadXsPeaks {
  XsShape shape = XsShape::kNone;
  real_t epeak[data::kMaxMaterials];
  LepTwoPeaks<real_t> peaks[data::kMaxMaterials];
};

template <typename real_t>
struct HadronLambdaTables {
  int n_materials = 0;
  bool em_on = true;        ///< the study switch of host/hadron_lambda_upload.cuh
  bool hadronic_on = true;
  LepLamVec<real_t> ioni[kNumHadIoniRows][data::kMaxMaterials];
  XsShape ioni_shape[kNumHadIoniRows];
  real_t ioni_epeak[kNumHadIoniRows][data::kMaxMaterials];
  LepLamVec<real_t> coul[kNumHadCoulRows][data::kMaxMaterials];
  LepLamVec<real_t> rad_brem[kNumRadiativeRows][data::kMaxMaterials];  ///< `radiative_row`: muBrems, hBrems
  LepLamVec<real_t> rad_pair[kNumRadiativeRows][data::kMaxMaterials];
  /// The two radiative processes keep G4VEnergyLossProcess's default type, one peak; in every
  /// material tried neither peaks and `SetLambdaTable` makes them `fEmIncreasing`. There the cache
  /// is a true majorant and is not carried; `build` refuses a scene in which one of them peaks.
  HadXsPeaks<real_t> elastic[kNumHadPeakRows];
  HadXsPeaks<real_t> inelastic[kNumHadPeakRows];

  __host__ __device__ static real_t lam(const LepLamVec<real_t>& vec, real_t e) {
    return (e > real_t(0)) ? fmax(vec.value(e, log(e)), real_t(0)) : real_t(0);
  }

  /// `__noinline__`, these four and `hadronic_integral_energy`, for `had::inelastic_length`'s reason:
  /// step_hadron's frame is what kills ptxas (docs/RISK.md V55, V63).
  ///
  /// `mfpKinEnergy` of the ionisation, where the table was read, of the energy the track carries (`ioni_pre`): above the
  /// peak max(epeak, 0.8*e), below it e. 0 stays 0, none.
  __host__ __device__ real_t ioni_read_at(int row, int mat, real_t computed) const {
    const real_t epeak = ioni_epeak[row][mat];
    return (ioni_shape[row] == XsShape::kOnePeak && computed > epeak) ? fmax(epeak, computed * kLambdaFactor<real_t>())
                                                                      : computed;
  }
  /// `preStepLambda` of the ionisation, 1/mm. @p e is the KINETIC energy; @p cached the scaled energy the value was
  /// computed at. Not `mfpKinEnergy`, which is where the table was read then: the effective charge of an `isIon`
  /// particle is `fFactor` at the energy it was computed at, and the other way round is no function between the peak and
  /// 1.25 of it. Until V1068 the upper end was taken there, 2.9% too many proposals for C12 of 1 MeV per nucleon.
  __host__ __device__ __noinline__ real_t ioni_pre(const data::Material<real_t>& m,
                                      const SteppedHadron<real_t>& h, int row, int mat, real_t e,
                                      real_t& cached) const {
    const real_t ratio = hadron_mass_ratio(h);
    const real_t es = e * ratio;
    const real_t epeak = ioni_epeak[row][mat];
    const real_t was = ioni_read_at(row, mat, cached);
    real_t at = was;
    integral_energy(ioni_shape[row], epeak, LepTwoPeaks<real_t>{}, es, real_t(0), at);
    const bool anew = at != was;
    if (anew) { cached = es; }
    const real_t x = lam(ioni[row][mat], at);
    if (!(x > real_t(0))) { return real_t(0); }
    return x * hadron_charge_sq_ratio(m, h, anew ? e : cached / ratio);
  }
  /// `lx` of the rejection. The charge is the PRE-step one: `fFactor` is refreshed in
  /// PostStepGetPhysicalInteractionLength and nowhere else.
  __host__ __device__ __noinline__ real_t ioni_post(const data::Material<real_t>& m,
                                       const SteppedHadron<real_t>& h, int row, int mat, real_t e,
                                       real_t e_pre) const {
    const real_t x = lam(ioni[row][mat], e * hadron_mass_ratio(h));
    return (x > real_t(0)) ? x * hadron_charge_sq_ratio(m, h, e_pre) : real_t(0);
  }
  /// CoulombScat, `fEmIncreasing` (G4CoulombScattering::InitialiseProcess at MscThetaLimit = pi).
  __host__ __device__ __noinline__ real_t coul_pre(int row, int mat, real_t e, real_t& cached) const {
    return lam(coul[row][mat], integral_energy(XsShape::kIncreasing, real_t(0),
                                               LepTwoPeaks<real_t>{}, e, real_t(0), cached));
  }
  __host__ __device__ __noinline__ real_t coul_post(int row, int mat, real_t e) const {
    return lam(coul[row][mat], e);
  }
};

/// The energy a hadronic process's cross section is evaluated at this step. @p shape is
/// `hadronic_xs_type`'s answer for the species; for the four with peaks the table's own shape
/// replaces it, because Geant4 falls back when no material shows the structure.
template <typename real_t>
__host__ __device__ __noinline__ real_t hadronic_integral_energy(const HadXsPeaks<real_t>* peaks,
                                                           XsShape shape, int peak_row, int mat,
                                                           real_t e, real_t& cached) {
  if (peak_row >= 0) {
    const HadXsPeaks<real_t>& p = peaks[peak_row];
    return integral_energy(p.shape, p.epeak[mat], p.peaks[mat], e, real_t(0), cached);
  }
  return integral_energy(shape, real_t(0), LepTwoPeaks<real_t>{}, e,
                         kHadIntegralMinEnergy<real_t>(), cached);
}

// ------------------------------------------------------------------------------- host builder

/// A host vector onto the device's form.
template <typename real_t>
__host__ inline bool lambda_vec_from_host(const LogVecHost& h, LepLamVec<real_t>& out) {
  if (h.n() > kLepLamMaxNodes) {
    std::printf("FATAL: a lambda vector of %d nodes is past kLepLamMaxNodes = %d\n", h.n(),
                kLepLamMaxNodes);
    return false;
  }
  out.n = h.n();
  out.spline = h.spline;
  out.edge_min = static_cast<real_t>(h.edge_min);
  out.edge_max = static_cast<real_t>(h.edge_max);
  out.inv_dbin = static_cast<real_t>(h.inv_dbin);
  out.log_emin = static_cast<real_t>(h.log_emin);
  for (int j = 0; j < h.n(); ++j) {
    const auto k = static_cast<std::size_t>(j);
    out.e[j] = static_cast<real_t>(h.e[k]);
    out.v[j] = static_cast<real_t>(h.v[k]);
    out.d2[j] = h.spline ? static_cast<real_t>(h.d2[k]) : real_t(0);
  }
  return true;
}

/// `G4EmTableUtil::BuildLambdaTable` and `G4EmModelManager::FillLambdaVector` for one couple. Both
/// overloads of the first (G4VEnergyLossProcess, G4VEmProcess with SetStartFromNullFlag) start at
/// MinPrimaryEnergy with a zero there. @p xs_low is the model below @p e_model, joined to @p xs by
/// `(1 + del/e)`; a process with one model passes e_model = 0.
template <typename real_t, typename XsLow, typename Xs>
__host__ inline bool build_heavy_lambda_vec(double min_primary, bool spline, double e_model,
                                            XsLow xs_low, Xs xs, LepLamVec<real_t>& out) {
  double scale = kEmParamMaxKinEnergy / kEmParamMinKinEnergy;
  scale = kEmParamBinsPerDecade * g4_lrint(std::log10(scale)) / std::log(scale);
  const bool start_null = !(kEmParamMinKinEnergy > min_primary);
  const double emin = start_null ? min_primary : kEmParamMinKinEnergy;
  double emax = kEmParamMaxKinEnergy;
  if (emax <= emin) { emax = 2 * emin; }
  int bin = g4_lrint(scale * std::log(emax / emin));
  if (bin < 5) { bin = 5; }
  LogVecHost h;
  h.make(emin, emax, bin, spline);
  double del = 0.0;
  if (e_model > 0.0) {
    const double x1 = xs_low(e_model), x2 = xs(e_model);
    del = (x2 > 0.0) ? (x1 / x2 - 1.0) * e_model : 0.0;
  }
  for (int j = 0; j < h.n(); ++j) {
    const auto k = static_cast<std::size_t>(j);
    const double e = h.e[k];
    double cross = (e <= e_model) ? xs_low(e) : (1.0 + del / e) * xs(e);
    if (j == 0 && start_null) { cross = 0.0; }
    h.v[k] = (cross > 0.0) ? cross : 0.0;
  }
  h.fill_second_derivatives();
  return lambda_vec_from_host(h, out);
}

/// The ionisation model's `CrossSectionPerVolume` for the species of a table row, 1/mm: the model
/// below the hand-over energy (@p low) or above it, whichever `FillLambdaVector` asks for at the
/// boundary, where `hadron_delta_xs` can only answer for the one it would run. The arithmetic is
/// `hadron_delta_xs`'s: the floor each low-energy model puts under the cut, Kokoulin's correction
/// for a muon, and the alpha's effective charge, which both of its models apply to it alone.
/// GenericIon's row carries no charge factor: `chargeSqRatio` is applied when it is read.
template <typename real_t>
__host__ inline real_t heavy_ioni_row_xs(const data::Material<real_t>& m, ParticleType type,
                                         real_t kinetic, real_t cut, bool low) {
  const ParticleDef<real_t> pd = particle_def<real_t>(type);
  const real_t split = ioni_model_boundary<real_t>(type, pd);
  const HadronIoniModel model =
      hadron_ioni_model(type, pd, low ? real_t(0.5) * split : real_t(2) * split);
  const real_t tmax = real_t(1e30);
  if (model == HadronIoniModel::kMuBetheBloch) {
    return mu_bethe_bloch_delta_xs(m, type, kinetic, cut, tmax);
  }
  const real_t mass_rate = pd.mass / units::proton_mass_c2<real_t>();
  real_t lo = cut;
  if (is_bragg_family(model)) {
    lo = fmax(cut, bragg_lowest_energy<real_t>() * mass_rate);
  } else if (model == HadronIoniModel::kICRU73QO) {
    lo = fmax(cut, qo_lowest_energy<real_t>() * mass_rate);
  }
  real_t xs = bethe_bloch_delta_xs(m, type, kinetic, lo, tmax);
  if (type == ParticleType::kAlpha) {
    const real_t q2 = pd.charge * pd.charge;
    if (model == HadronIoniModel::kBraggIon) {
      xs *= he_eff_charge_square(m.z_eff, kinetic) / q2;
    } else {
      const real_t q = ion_effective_charge(m, pd, kinetic);
      xs *= q * q / q2;
    }
  }
  return xs;
}

/// `G4hIonisation` and `G4MuIonisation::MinPrimaryEnergy`: the energy whose tmax is the cut.
__host__ inline double heavy_ioni_min_primary(double cut, double mass, double me) {
  const double x = 0.5 * cut / me;
  const double ratio = me / mass;
  const double gam = x * ratio + std::sqrt((1. + x) * (1. + x * ratio * ratio));
  return mass * (gam - 1.0);
}
/// `G4ionIonisation::MinPrimaryEnergy`, the same without the mass-ratio terms.
__host__ inline double ion_ioni_min_primary(double cut, double mass, double me) {
  return mass * (std::sqrt(1. + 0.5 * cut / me) - 1.0);
}

/// Every EM table of the struct, for the scene's materials. The hadronic peaks are
/// `find_hadronic_peaks` below, because they need the hadronic cross-section tables.
template <typename real_t>
__host__ inline bool build_hadron_lambda_tables(const data::Material<real_t>* mats, int n,
                                                real_t range_cut, HadronLambdaTables<real_t>& out) {
  out.n_materials = n;
  const double me = units::electron_mass_c2<double>();
  auto none = [](double) { return 0.0; };
  for (int r = 0; r < kNumHadIoniRows; ++r) {
    const ParticleType t = hadron_ioni_row_species(r);
    const ParticleDef<real_t> pd = particle_def<real_t>(t);
    const bool ion = uses_ion_ionisation(t);
    const double split = static_cast<double>(ioni_model_boundary<real_t>(t, pd));
    for (int m = 0; m < n; ++m) {
      const data::Material<real_t>& mat = mats[m];
      const double cut = static_cast<double>(mat.cut_electron);
      const double mass = static_cast<double>(pd.mass);
      auto xs = [&](double e, bool low) {
        return static_cast<double>(heavy_ioni_row_xs<real_t>(mat, t, static_cast<real_t>(e),
                                                             mat.cut_electron, low));
      };
      if (!build_heavy_lambda_vec<real_t>(
              ion ? ion_ioni_min_primary(cut, mass, me) : heavy_ioni_min_primary(cut, mass, me),
              /*spline=*/true, split, [&](double e) { return xs(e, true); },
              [&](double e) { return xs(e, false); }, out.ioni[r][m])) {
        return false;
      }
    }
    out.ioni_shape[r] = find_cross_section_max<real_t>(out.ioni[r], n, out.ioni_epeak[r])
                            ? XsShape::kOnePeak
                            : XsShape::kIncreasing;
  }
  for (int r = 0; r < kNumHadCoulRows; ++r) {
    const ParticleType t = hadron_coul_row_species(r);
    const real_t mass = particle_def<real_t>(t).mass;
    for (int m = 0; m < n; ++m) {
      const data::Material<real_t>& mat = mats[m];
      auto xs = [&](double e) {
        return static_cast<double>(
            coulomb_xs_per_volume<real_t>(mat, t, static_cast<real_t>(e),
                                          coulomb_secondary_cut(range_cut), real_t(-1), real_t(-1)));
      };
      if (!build_heavy_lambda_vec<real_t>(
              static_cast<double>(coulomb_table_min_energy<real_t>(t, mass, mat.inv_a23)),
              /*spline=*/false, 0.0, none, xs, out.coul[r][m])) {
        return false;
      }
    }
  }
  // Linear in 11.1.1, the other half of problem 2531 (`LossTables`, em/hadron_range.cuh).
  const bool rad_spline = loss_tables_choice() == LossTables::kRepaired;
  for (int r = 0; r < kNumRadiativeRows; ++r) {
    for (int m = 0; m < n; ++m) {
      const data::Material<real_t>& mat = mats[m];
      // `MinPrimaryEnergy` of the PROCESS, 100 MeV and 850 MeV for a hadron too: `G4hPairProduction` hands its base class
      // a finished model, and the line that raises the process's limit to 8 m is the one that makes one. The model's own
      // limit is 8 m, so a kaon's and a proton's table begins with several zeros.
      if (!build_heavy_lambda_vec<real_t>(
              100.0, rad_spline, 0.0, none,
              [&](double e) { return static_cast<double>(radiative_brem_xs<real_t>(mat, r, static_cast<real_t>(e), mat.cut_gamma)); },
              out.rad_brem[r][m])
          || !build_heavy_lambda_vec<real_t>(
                 850.0, rad_spline, 0.0, none,
                 [&](double e) {
                   return static_cast<double>(mu_pair_xs<real_t>(mat, radiative_row_species(r), static_cast<real_t>(e), mat.cut_positron));
                 },
                 out.rad_pair[r][m])) {
        return false;
      }
    }
    real_t peak[data::kMaxMaterials];
    if (find_cross_section_max<real_t>(out.rad_brem[r], n, peak) || find_cross_section_max<real_t>(out.rad_pair[r], n, peak)) {
      std::printf("FATAL: the bremsstrahlung or pair production of species %d has a peak in one of this scene's materials; "
                  "their integral approach is transcribed for a rising cross section only (em/hadron_lambda.cuh)\n",
                  static_cast<int>(radiative_row_species(r)));
      return false;
    }
  }
  return true;
}

/// `G4HadronicProcess::BuildPhysicsTable`'s peaks for one species and process, from
/// `G4HadXSHelper`: ten bins a decade from `minKinEnergy` = 1 MeV to 100 TeV, per material.
/// @p xs(m, e) is `ComputeCrossSection` in material m; @p want the shape before the fall-backs.
template <typename real_t, typename XsFn>
__host__ inline void find_hadronic_peaks(int n, XsShape want, XsFn xs, HadXsPeaks<real_t>& out) {
  const double emin = 1.0, emax = kEmParamMaxKinEnergy;
  const double ee0 = std::log(emax / emin);
  int nbin = g4_lrint(ee0 * (10. / std::log(10.)));
  if (nbin < 4) { nbin = 4; }
  const double x = std::exp(ee0 / nbin);
  // Both helpers step the energy by the same factor from emin, so the grid is walked once into a
  // host vector and searched by the EM functions, which are the same loops.
  std::vector<LepLamVec<double>> v1(static_cast<std::size_t>(n)), v2(static_cast<std::size_t>(n));
  if (nbin + 1 > 2 * kLepLamMaxNodes) {
    std::printf("FATAL: hadronic peak grid of %d nodes\n", nbin + 1);
    std::exit(1);
  }
  for (int m = 0; m < n; ++m) {
    LepLamVec<double>& a = v1[static_cast<std::size_t>(m)];
    LepLamVec<double>& b = v2[static_cast<std::size_t>(m)];
    a.n = b.n = nbin + 1;
    double e1 = emin, e2 = emin / x;
    for (int j = 0; j <= nbin; ++j) {
      e2 = (j + 1 < nbin) ? e2 * x : emax;  // FillPeaksStructure
      a.e[j] = e1;
      a.v[j] = xs(m, e1);
      b.e[j] = e2;
      b.v[j] = xs(m, e2);
      e1 = (j + 1 < nbin) ? e1 * x : emax;  // FindCrossSectionMax
    }
  }
  out.shape = want;
  std::vector<LepTwoPeaks<double>> pk(static_cast<std::size_t>(n));
  std::vector<double> ep(static_cast<std::size_t>(n), DBL_MAX);
  if (out.shape == XsShape::kTwoPeaks && !fill_peaks_structure<double>(v2.data(), n, pk.data())) {
    out.shape = XsShape::kOnePeak;
  }
  if (out.shape == XsShape::kOnePeak && !find_cross_section_max<double>(v1.data(), n, ep.data())) {
    out.shape = XsShape::kIncreasing;
  }
  for (int m = 0; m < n; ++m) {
    const auto k = static_cast<std::size_t>(m);
    out.epeak[m] = static_cast<real_t>(ep[k]);
    out.peaks[m] = LepTwoPeaks<real_t>{
        static_cast<real_t>(pk[k].e1peak), static_cast<real_t>(pk[k].e1deep),
        static_cast<real_t>(pk[k].e2peak), static_cast<real_t>(pk[k].e2deep),
        static_cast<real_t>(pk[k].e3peak)};
  }
}

}  // namespace g4gpu::em
