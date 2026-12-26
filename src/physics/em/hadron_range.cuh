// Total stopping power and range for a heavy charged particle.
//
// Everything here is assembly rather than new physics: the stopping powers themselves are in
// bragg.cuh, hadron_ionisation.cuh, icru73qo.cuh and nuclear_stopping.cuh, each already checked
// against Geant4's own tables to 1e-6 or better. What was missing was the two things a
// *transport* needs and a table comparison does not:
//
//   * one function that picks the right model for an energy, as G4hIonisation and
//     G4ionIonisation do when they hand a step to a model, and
//   * the range integral over it, which is what limits a step and what converts a step length
//     back into an energy.
//
// Both are checked against Geant4 directly: `dedx_total` and `range_mm` in
// ref/oracle/hadron_tables.csv are G4EmCalculator::GetDEDX and ::GetRange for the same
// particle, material and energy. See tests/test_hadron_range.cu.
#pragma once
#include <algorithm>
#include <cmath>

#include "core/fatal.hh"
#include "core/particle.cuh"
#include "core/units.cuh"
#include "data/material_rows.cuh"
#include "data/materials.cuh"
#include "data/nuclei_mass_ame12.hh"
#include "data/ensdf_ground_states.hh"
#include "physics/em/bragg.cuh"
#include "physics/em/em_corrections.cuh"
#include "physics/em/hadron_ionisation.cuh"
#include "physics/em/icru73qo.cuh"
#include "physics/em/nuclear_stopping.cuh"
#include "data/g4spline.hh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace g4gpu::em {

// ------------------------------------------------------------------ transport parameters
//
// Every one of these is a G4EmParameters default that differs from the electron's, and each
// was read out of the source rather than assumed to be shared. A stepper written by copying
// step_lepton and swapping the physics would inherit four wrong numbers.

/// G4EmExtraParameters::finalRangeMuHad, and finalRangeLIons which happens to equal it.
/// The electron's is 1 mm; a hadron's is a tenth of that, which is what keeps the last
/// millimetre of a Bragg peak - the part that matters - from being one step.
template <typename real_t> __host__ __device__ constexpr real_t kHadronFinalRange() {
  return real_t(0.1);  // mm
}

/// dRoverRangeMuHad. The same 0.2 as the electron's, stated separately because it is a
/// separate parameter that merely happens to agree.
template <typename real_t> __host__ __device__ constexpr real_t kHadronDRoverRange() {
  return real_t(0.2);
}

/// G4EmParameters::LowestMuHadEnergy. Below it G4VEnergyLossProcess stops tracking and
/// deposits the remainder locally.
template <typename real_t> __host__ __device__ constexpr real_t kHadronTrackingCut() {
  return real_t(1e-3);  // 1 keV
}

/// G4EmParameters::MscMuHadRangeFactor, the `facrange` in G4WentzelVIModel's step limit.
/// **0.2, not the electron's 0.04** - a factor of five, straight into the step length.
template <typename real_t> __host__ __device__ constexpr real_t kHadronFacRange() {
  return real_t(0.2);
}

/// G4EmParameters::MuHadLateralDisplacement, which is *false* where the electron's
/// LateralDisplacement is true. No displacement from Urban, and none of WentzelVI's random part;
/// the rest of WentzelVI's stays, so a proton's MSC does shift it sideways (docs/RISK.md V1066).
template <typename real_t> __host__ __device__ constexpr bool kHadronLateralDisplacement() {
  return false;
}

/// Which of the three ionisation models Geant4 would use here.
///
/// G4hIonisation gives a proton G4BraggModel below 2 MeV and G4BetheBlochModel above.
/// Which ionisation model Geant4 uses, for any charged hadron, muon or ion at any energy.
///
/// Three processes, five models, and the choice is by *process* rather than by any property of
/// the particle - see uses_ion_ionisation and is_muon in core/particle.cuh for why that
/// distinction is not cosmetic.
///
///                       below the boundary            boundary          above
///   G4hIonisation       q>0 Bragg / q<0 ICRU73QO      2 MeV * m/m_p     BetheBloch
///   G4ionIonisation     BraggIon                      2 MeV * m/m_p     BetheBloch
///   G4MuIonisation      q>0 Bragg / q<0 ICRU73QO      200 keV, flat     MuBetheBloch
///
/// The muon's boundary is the one place a rule written on mass gets it wrong: 2 MeV scaled by
/// the muon mass is 225 keV, and G4MuIonisation uses a literal `elow = 0.2*CLHEP::MeV`. The
/// two differ by 25 keV, a band a stopping muon spends real time in.
///
/// ICRU73QO covers every *negative* hadron below the boundary - pi-, K-, anti-proton, mu- -
/// and not just antiprotons. It exists because the Barkas term in the stopping power is odd in
/// the charge, so a negative hadron does not stop like a positive one of the same mass.
enum class HadronIoniModel : int { kBragg, kBraggIon, kICRU73QO, kBetheBloch, kMuBetheBloch };

/// The energy at which the low-energy model hands over.
template <typename real_t>
__host__ __device__ inline real_t ioni_model_boundary(ParticleType type,
                                                      const ParticleDef<real_t>& pd) {
  return is_muon(type) ? kMuBetheBlochLow<real_t>() : bragg_bethe_boundary(pd);
}

template <typename real_t>
__host__ __device__ inline HadronIoniModel hadron_ioni_model(ParticleType type,
                                                             const ParticleDef<real_t>& pd,
                                                             real_t kinetic) {
  if (kinetic >= ioni_model_boundary(type, pd)) {
    return is_muon(type) ? HadronIoniModel::kMuBetheBloch : HadronIoniModel::kBetheBloch;
  }
  if (uses_ion_ionisation(type)) { return HadronIoniModel::kBraggIon; }
  return (pd.charge > real_t(0)) ? HadronIoniModel::kBragg : HadronIoniModel::kICRU73QO;
}

/// True for the two Bragg-family models, which share a 0.25 keV floor on the delta-ray window
/// that Bethe-Bloch does not have. ICRU73QO has a floor too, but a different one (5 keV), so
/// it is deliberately not lumped in here.
__host__ __device__ inline bool is_bragg_family(HadronIoniModel m) {
  return m == HadronIoniModel::kBragg || m == HadronIoniModel::kBraggIon;
}

/// Restricted ionisation dE/dx, MeV/mm, from ONE NAMED model at an energy that need not be its own:
/// the join of the two models in `build_hadron_range_table` asks both at the boundary (P52).
///
/// @param cut the electron production threshold for this material, MeV. Energy transferred
///            above it leaves as a delta ray and is not part of this number.
template <typename real_t>
__host__ __device__ inline real_t hadron_ioni_dedx_of(HadronIoniModel model,
                                                      const data::Material<real_t>& m,
                                                      ParticleType type, real_t kinetic,
                                                      real_t cut,
                                                      const ShellTables<real_t>* shell) {
  const ParticleDef<real_t> pd = particle_def<real_t>(type);
  if (pd.mass <= real_t(0) || kinetic <= real_t(0)) { return real_t(0); }
  switch (model) {
    case HadronIoniModel::kMuBetheBloch:
      // `shell`, WHICH THIS DID NOT PASS. mu_bethe_bloch_dedx defaults it to null, and a null
      // shell pointer switches off two things inside it: the shell correction, which
      // G4MuBetheBlochModel subtracts as `dedx -= 2.0*corr->ShellCorrection(...)`, and
      // G4EmCorrections::HighOrderCorrections, which the same function adds as its last line.
      // So the muon's range table, and every dE/dx the muon was transported with, was the
      // Bethe-Bloch bracket with the radiative correction and nothing else.
      //
      // The half of that which announced itself is the HIGH-ORDER term, because it is
      // CHARGE-ODD: high_order_bracket is 2*(Barkas + Bloch) + Mott, and Barkas goes as z^3.
      // Without it mu+ and mu- have identical stopping power, and the port transported them
      // to a bit-identical B1 dose - 23.8377 nGy for both - where Geant4 gives 23.11 for mu-
      // and 24.1721 for mu+, a 4.6% asymmetry at 8 sigma. A single number for two particles
      // that the reference separates is the shape of a missing odd term, and it is why this
      // was found by a like-for-like run rather than by tests/test_muon.cu: that file calls
      // mu_bethe_bloch_dedx directly and passes the tables, so it agreed to 0.0000% on 1392
      // points while the transport was reading a different function.
      //
      // A defaulted parameter is what made it possible. Every other branch here passes what
      // it was given; this one silently took a different meaning for the same call. The
      // default is left in place because tests call the model with no tables on purpose, but
      // no transport path may rely on it - see the measurement in docs/RISK.md.
      return mu_bethe_bloch_dedx(m, type, kinetic, cut, shell);
    case HadronIoniModel::kBetheBloch:
      return bethe_bloch_dedx(m, type, kinetic, cut, shell);
    case HadronIoniModel::kBraggIon:
      return bragg_ion_dedx(m, type, kinetic, cut);
    case HadronIoniModel::kICRU73QO:
      return qo_dedx(m, type, kinetic, cut);
    case HadronIoniModel::kBragg:
    default:
      return bragg_dedx(m, type, kinetic, cut);
  }
}

/// Restricted ionisation dE/dx, MeV/mm, from whichever model applies.
template <typename real_t>
__host__ __device__ inline real_t hadron_ioni_dedx(const data::Material<real_t>& m,
                                                   ParticleType type, real_t kinetic,
                                                   real_t cut,
                                                   const ShellTables<real_t>* shell) {
  return hadron_ioni_dedx_of(hadron_ioni_model(type, particle_def<real_t>(type), kinetic), m, type,
                             kinetic, cut, shell);
}

/// Total dE/dx for the *range table*: ionisation only.
///
/// Nuclear stopping is deliberately not here, and that is a fidelity point rather than an
/// omission. In Geant4 `G4NuclearStopping` is a G4VEmProcess that applies its loss along the
/// step; it does not build a DEDX table and does not contribute to the one
/// G4VEnergyLossProcess integrates into a range. So Geant4's own range for a proton is the
/// range against ionisation alone, and a table that added nuclear stopping would be a
/// different quantity from the one the stepper's limits are expressed in.
///
/// The oracle says so directly: in ref/oracle/hadron_tables.csv the `nuclear_dedx` column is
/// zero for every proton row and `dedx_total` equals `dedx_ioni`. Adding nuclear stopping here
/// put the proton range 25% short at 10 keV, which is the kind of error that moves a Bragg
/// peak rather than the kind that rounds away.
///
/// Nuclear stopping still happens - the stepper applies it to the energy after the continuous
/// loss, as G4NuclearStopping::AlongStepDoIt does. See step_hadron.
template <typename real_t>
__host__ __device__ inline real_t hadron_total_dedx(const data::Material<real_t>& m,
                                                    ParticleType type, real_t kinetic,
                                                    real_t cut,
                                                    const ShellTables<real_t>* shell) {
  return hadron_ioni_dedx(m, type, kinetic, cut, shell);
}

// ---------------------------------------------------------------- the range table

/// The species that get a table of their own.
///
/// Exactly Geant4's set. G4VEnergyLossProcess builds one dE/dx and one range table per *base
/// particle*, and G4hIonisation::InitialiseEnergyLossProcess names the base particles by hand:
///
///     proton, anti_proton, pi+, pi-, kaon+, kaon-, GenericIon, alpha   -> no base particle
///     everything else                                                 -> proton / anti_proton
///                                                                        / kaon+ / kaon-
///
/// plus mu+ and mu-, which G4MuIonisation never gives a base to. Ten in all. Everything else -
/// He3, deuteron, triton, hyperons, anti-nuclei - looks one of these up at a scaled energy.
///
/// It was two before (proton and alpha), with He3 and GenericIon mapped onto the alpha's
/// table. That is not an approximation of the scaling, it is a different particle: He3's dE/dx
/// came out wrong by a factor of twelve, which tests/test_hadron_range.cu reported at 91% and
/// nothing acted on. A separate table per base particle is what makes the scaling meaningful.
enum class HadronSpecies : int {
  kProton = 0,
  kAntiProton = 1,
  kPionPlus = 2,
  kPionMinus = 3,
  kKaonPlus = 4,
  kKaonMinus = 5,
  kMuonPlus = 6,
  kMuonMinus = 7,
  kAlpha = 8,
  kGenericIon = 9,
  kCount = 10
};

// ---------------------------------------------------------------- Geant4's grid
//
// Not a grid chosen here. G4VEnergyLossProcess never evaluates a model during transport: at
// initialisation it builds a dE/dx vector on a log grid, splines it, and from then on
// interpolates. Everything downstream - the range, its inverse, the step limit - is that
// vector. So reproducing Geant4's transport means reproducing the vector, not the model it was
// sampled from.
//
//   G4EmParameters::MinKinEnergy      100 eV
//   G4EmParameters::MaxKinEnergy      100 TeV
//   G4EmParameters::NumberOfBinsPerDecade   7
//
// -> 85 points over twelve decades, and a cubic spline between them (G4LossTableBuilder's
// splineFlag is true by default).
//
// This was a 256-point grid from 1 keV to 10 GeV, with linear interpolation, evaluating the
// models exactly. That is a *finer* description of the physics and a *worse* description of
// Geant4: at a model boundary Geant4's coarse spline rings across the discontinuity, and at
// the bottom a 1 keV floor throws away range a light particle actually has. Measured before
// the change - a mu- range 52% wrong here, 2% on Geant4's grid; the proton's long-standing
// 1.3% worst point at 2.24 MeV mostly this rather than the physics. See docs/RISK.md V7.
// One consequence worth knowing before anyone builds with G4GPU_FP32: this grid spans twelve
// decades, so the range row runs from about 1e-6 mm to 1e10 mm. In float that is seven digits
// across a range that needs more, and the spline's differences of neighbouring values are
// where it would show. The default build is double throughout and nothing measures the float
// one today.
constexpr int kHadronRangeBins = 85;
/// G4EmParameters::MinKinEnergy / MaxKinEnergy, MeV.
constexpr double kHadronRangeEMin = 1e-4;
constexpr double kHadronRangeEMax = 1e8;
constexpr int kHadronRangeBinsPerDecade = 7;
/// The same grid with 50 points per decade: `StepRange::kRepaired` below. The rows have room for it, `HadronRangeTable::n_bins` says how many are filled.
constexpr int kHadronRangeFineBinsPerDecade = 50;
constexpr int kHadronRangeMaxBins = 12 * kHadronRangeFineBinsPerDecade + 1;

/// The ParticleType each tabulated species is, in HadronSpecies order. The one place the two
/// enumerations are tied together; everything else goes through it.
__host__ __device__ inline ParticleType hadron_species_particle(HadronSpecies s) {
  switch (s) {
    case HadronSpecies::kProton: return ParticleType::kProton;
    case HadronSpecies::kAntiProton: return ParticleType::kAntiProton;
    case HadronSpecies::kPionPlus: return ParticleType::kPionPlus;
    case HadronSpecies::kPionMinus: return ParticleType::kPionMinus;
    case HadronSpecies::kKaonPlus: return ParticleType::kKaonPlus;
    case HadronSpecies::kKaonMinus: return ParticleType::kKaonMinus;
    case HadronSpecies::kMuonPlus: return ParticleType::kMuonPlus;
    case HadronSpecies::kMuonMinus: return ParticleType::kMuonMinus;
    case HadronSpecies::kAlpha: return ParticleType::kAlpha;
    default: return ParticleType::kGenericIon;
  }
}

/// Does this species' dE/dx table - and therefore its range table - carry a spline?
///
/// It is not a physics question and it is not about charge. It is which member of its charge
/// pair `G4EmBuilder` registers second, and it costs the negative hadrons 4-9% of their
/// transported dose. docs/RISK.md V44 and V46; the chain, all Geant4 11.1.1:
///
///  1. `G4EmBuilder::ConstructLightHadrons` (G4EmBuilder.cc:175-204) creates ONE
///     `G4hBremsstrahlung` and ONE `G4hPairProduction` and registers each to BOTH members of
///     the pair - constructed after part1's `G4hIonisation` and before part2's.
///     G4EmBuilder.cc:248-269 does the same for mu+- with `G4MuBremsstrahlung` /
///     `G4MuPairProduction`. So part1 is p, pi+, K+, mu+ and part2 is pbar, pi-, K-, mu-.
///  2. `G4MuBremsstrahlung.cc:82` and `G4MuPairProduction.cc:88` call `SetSpline(false)` in
///     their constructors, and rightly: a radiative restricted dE/dx is identically zero below
///     threshold, and a cubic spline through that rings. `G4hBremsstrahlung` and
///     `G4hPairProduction` derive from them (G4hBremsstrahlung.cc:51, G4hPairProduction.cc:51)
///     and inherit it.
///  3. `G4LossTableManager::BuildTables` (G4LossTableManager.cc:800-838) walks `loss_vector` in
///     CONSTRUCTION order and picks the shared radiative processes up through its "possible
///     case of process sharing between particle/anti-particle" pointer scan. part1 gets
///     `t_list = [hIoni, hBrems, hPairProd]`; part2 gets `[hBrems, hPairProd, hIoni]`.
///  4. `G4LossTableBuilder::BuildDEDXTable` (G4LossTableBuilder.cc:161-166) builds the summed
///     dE/dx vector as `new G4PhysicsLogVector(*pv0)` with `pv0 = (*(list[0]))[i]` - a COPY of
///     `t_list[0]`'s vector, carrying its `useSpline`. part2's sum inherits hBrems's false.
///  5. `BuildRangeTable` (:224-226) copies that vector again for the range table, so the range
///     loses the spline too, and its `if(splineFlag) v->FillSecondDerivatives()` is a no-op
///     because `G4PhysicsVector::FillSecondDerivatives` opens with `if(!useSpline) return;`.
///     `BuildInverseRangeTable` (:275) builds a *fresh* `G4PhysicsFreeVector(npoints,
///     splineFlag)` instead, so the INVERSE range table stays splined for both charges.
///
/// Measured off the vectors themselves in `ref/oracle/chargeodd_vectors.csv`, every material,
/// 85 nodes and a 100 eV lower edge on all of them: dedx_spline and range_spline are 1 for
/// mu+, pi+, K+, p and 0 for mu-, pi-, K-, pbar; invrange_spline is 1 for all eight.
///
/// alpha, He3, deuteron, triton and GenericIon are splined because they get no radiative
/// process at all - `G4EmBuilder::ConstructIonEmPhysics` (G4EmBuilder.cc:119-145) registers
/// only msc and an ionisation process - so `n_dedx` is 1, `BuildTables`' `if (1 < n_dedx)`
/// is false, and no summed vector is ever made.
///
/// The radiative losses are in this port's sum since P53. Before it they were left out, and the interpolation, which
/// is worth 4-9%, was already transcribed.
///
/// **Which Geant4 (V1057).** All of the above is Geant4's problem 2531, in 11.0 to 11.1.1. 11.1.2 took the two
/// `SetSpline(false)` out, and the port follows it by default: every table is splined, and range and inverse range are
/// integrated from the splined dE/dx. `G4GPU_LOSS_TABLES=11.1.1` brings the release back for a comparison with it. The
/// tables carry the difference in their second derivatives, so no kernel knows of it.
enum class LossTables : int { kRepaired, k11_1_1 };

/// What this process builds. Read once from the environment; a test sets it.
__host__ inline LossTables& loss_tables_choice() {
  static LossTables choice = [] {
    const char* v = std::getenv("G4GPU_LOSS_TABLES");
    if (v == nullptr || *v == 0 || std::strcmp(v, "repaired") == 0) { return LossTables::kRepaired; }
    if (std::strcmp(v, "11.1.1") == 0) { return LossTables::k11_1_1; }
    std::printf("FATAL: G4GPU_LOSS_TABLES=%s: it is 11.1.1 or repaired (docs/RISK.md V1057)\n", v);
    seats::leave(2);
  }();
  return choice;
}
/// **The depth and the length of the steps (docs/G4_FINDINGS.md no. 27, docs/RISK.md V1245).** With 7 points per decade E(R) is not the inverse of R(E) between them, and a step that loses less than
/// `linLossLimit` of the energy takes dE/dx where it begins: a proton goes the deeper the shorter its steps are, 1.2 mm at 230 MeV with steps of 2 mm. In all versions of Geant4 to 11.5.0.
/// `kRepaired` is Geant4 with two settings of its own, `SetDEDXBinning(600)` and `SetLinearLossLimit(5e-4)` on the ionisation of every muon, hadron and ion: 50 points per decade and the long rule for
/// all but short steps. The limit has a floor: R(E) and E(R) are two splines that miss each other by up to 2e-6 of the energy, and a loss from their difference is wrong by that much. With 1e-6, this port's
/// number for one day, protons lost up to 9% too little in half a millimetre of air and went deeper than in 11.1.1 through layers of 0.01 mm of water. 5e-4 has the smallest error of eleven limits from 1e-6 to 3e-3.
/// The cross sections and multiple scattering keep their tables. `G4GPU_STEP_RANGE` names one of the two.
enum class StepRange : int { k11_1_1, kRepaired };

/// What a run has when nothing is named. The one place that decides it.
constexpr StepRange kStepRangeDefault = StepRange::kRepaired;

/// What this process builds. Read once from the environment; a test sets it.
__host__ inline StepRange& step_range_choice() {
  static StepRange choice = [] {
    const char* v = std::getenv("G4GPU_STEP_RANGE");
    if (v == nullptr || *v == 0) { return kStepRangeDefault; }
    if (std::strcmp(v, "repaired") == 0) { return StepRange::kRepaired; }
    if (std::strcmp(v, "11.1.1") == 0) { return StepRange::k11_1_1; }
    std::printf("FATAL: G4GPU_STEP_RANGE=%s: it is 11.1.1 or repaired (docs/RISK.md V1245)\n", v);
    seats::leave(2);
  }();
  return choice;
}

__host__ inline bool hadron_table_uses_spline(HadronSpecies s, LossTables which = loss_tables_choice()) {
  if (which == LossTables::kRepaired) { return true; }
  switch (s) {
    // part2 of a G4EmBuilder charge pair, sharing a radiative process constructed before its
    // own ionisation process.
    case HadronSpecies::kAntiProton:
    case HadronSpecies::kPionMinus:
    case HadronSpecies::kKaonMinus:
    case HadronSpecies::kMuonMinus: return false;
    default: return true;
  }
}

/// The table a species reads: its own where it has one, its base particle's otherwise.
template <typename real_t>
__host__ __device__ inline HadronSpecies hadron_species_of(ParticleType t) {
  switch (hadron_base_particle(t)) {
    case ParticleType::kAntiProton: return HadronSpecies::kAntiProton;
    case ParticleType::kPionPlus: return HadronSpecies::kPionPlus;
    case ParticleType::kPionMinus: return HadronSpecies::kPionMinus;
    case ParticleType::kKaonPlus: return HadronSpecies::kKaonPlus;
    case ParticleType::kKaonMinus: return HadronSpecies::kKaonMinus;
    case ParticleType::kMuonPlus: return HadronSpecies::kMuonPlus;
    case ParticleType::kMuonMinus: return HadronSpecies::kMuonMinus;
    case ParticleType::kAlpha: return HadronSpecies::kAlpha;
    case ParticleType::kGenericIon: return HadronSpecies::kGenericIon;
    default: return HadronSpecies::kProton;
  }
}

/// G4VEnergyLossProcess::massRatio - `baseParticleMass / particleMass`, or 1 for a species
/// with its own table. A lookup is done at `E * massRatio`.
template <typename real_t>
__host__ __device__ inline real_t hadron_mass_ratio(ParticleType t) {
  const ParticleType base = hadron_base_particle(t);
  if (base == t) { return real_t(1); }
  return particle_def<real_t>(base).mass / particle_def<real_t>(t).mass;
}

/// Does G4VEnergyLossProcess replace this species' charge-square ratio with an effective
/// charge on every step?
///
/// `G4VEnergyLossProcess::AlongStepGetPhysicalInteractionLength` does it under `if(isIon)`, and
/// `isIon` comes from G4EmTableUtil::CheckIon: true for a particle whose type is "nucleus"
/// *except* deuteron, triton, alpha+ and alpha, which are excluded by name. So an alpha keeps
/// its bare charge and a He3 - same charge, one nucleon lighter - does not.
///
/// That exclusion list is why this is a predicate and not `charge > 1.5`, and why the alpha's
/// fluctuation model needs no effective charge while He3's dE/dx is wrong by a factor of three
/// at 1 keV without one.
__host__ __device__ inline bool uses_dynamic_effective_charge(ParticleType t) {
  return t == ParticleType::kHe3;
}

/// G4VEnergyLossProcess::chargeSqRatio - what the base particle's dE/dx is multiplied by, and
/// what its range is divided by (along with the mass ratio).
///
/// Two forms, and Geant4 uses both for different species:
///
///   static   `(Q_this / Q_base)^2`, from the PDG charges, set once in PreparePhysicsTable.
///   dynamic  `G4EmCorrections::EffectiveChargeSquareRatio` - which despite the name is an
///            absolute `(q_eff * chargeCorrection)^2` and not a ratio - recomputed at the
///            pre-step energy for every species uses_dynamic_effective_charge names.
///
/// The two coincide at high energy, where a light ion is fully stripped, and diverge as it
/// slows and starts picking up electrons. They also coincide *dimensionally* only because
/// every ion's base particle is GenericIon, whose charge is 1: were the base charge anything
/// else the absolute form would need dividing by it, and Geant4 does not, because it never has
/// to.
template <typename real_t>
__host__ __device__ inline real_t hadron_charge_sq_ratio(const data::Material<real_t>& m,
                                                         ParticleType t, real_t kinetic) {
  const ParticleType base = hadron_base_particle(t);
  if (base == t) { return real_t(1); }
  if (uses_dynamic_effective_charge(t)) {
    const ParticleDef<real_t> pd = particle_def<real_t>(t);
    real_t corr = real_t(1);
    const real_t qc = ion_effective_charge(m, pd, kinetic, corr) * corr;
    return qc * qc;
  }
  const real_t q = particle_def<real_t>(t).charge / particle_def<real_t>(base).charge;
  return q * q;
}

// ------------------------------------------------------------------ a nucleus as a particle
//
// `ParticleType::kGenericIon` NAMES TWO DIFFERENT PARTICLES, and everything below exists to
// keep them apart.
//
// `G4GenericIon` is a placeholder definition: mass 938.2723 MeV, charge 1, spin 1/2. Its
// `G4ionIonisation` owns the dE/dx and range TABLES, and every real nuclide reads them - which
// is why `HadronSpecies::kGenericIon`'s row is built from `particle_def(kGenericIon)` and must
// stay that way. An oxygen recoil is a different particle: `G4IonTable::CreateIon(8, 16, 0)`
// builds a `G4Ions` with `GetNucleusMass(8,16)` and charge 8, and - this is the mechanism -
// gives it G4GenericIon's own process manager by copying its `g4particleDefinitionInstanceID`
// (`G4IonTable::AddProcessManager`), so O16 and GenericIon share one process vector and one set
// of tables. `G4EmTableUtil::CheckIon` then makes `G4VEnergyLossProcess::PreparePhysicsTable`
// return early for every concrete ion, so GenericIon owns the only tables that exist.
//
// So the SPECIES decides which processes and which models run, and the DEFINITION is the
// kinematics. A transport that carries only a `ParticleType` cannot tell them apart, and
// `particle_def(kGenericIon)` is deliberately the placeholder (core/particle.cuh says so at
// length: "transporting a carbon recoil as one would step a nucleus twelve times too light").

/// `G4IonTable::CreateIon(Z, A, 0.0)`'s definition, as far as this transport reads it.
///
/// mass  `G4IonTable::GetNucleusMass(Z, A)` = `G4NucleiProperties::GetNuclearMass(A, Z)`, which
///       is `data::nuclear_mass` - the same function the elastic recoil's kinematics were
///       computed with, so a transported recoil and the recoil that was emitted are the same
///       particle. All four of GetNuclearMass's levels since P24, so a nuclide past AME2012 has
///       the theoretical table's or the formula's mass as in Geant4; zero only where Geant4's
///       own answer is zero (Z > A, A < 1). `data::nuclear_mass_known` is the test and the
///       caller must make it, because a zero mass is a particle with beta exactly 1.
/// charge  `G4double(Z)*eplus`.
/// is_ion  `charge > eplus`, which is `G4BetheBlochModel::Initialise`'s own condition. True for
///       every nuclide this can be called for: (1,1), (1,2), (1,3), (2,3), (2,4) are the five
///       `particle_type_of_nucleus` answers with a species of their own, so anything reaching
///       here has Z >= 2 or is a nuclide with no natural isotope.
///
/// spin  `G4IonTable::FindIsotope(Z, A, 0, no_Float)->GetiSpin()` / 2 (the G4Ions constructor's
///       iSpin is 2J; `GetPDGSpin()` is half of it).
/// mag_moment2  `G4BetheBlochModel::SetupParameters`' `magmom*magmom - 1.0`, with
///       `magmom = GetPDGMagneticMoment()*mass*aMag` and `aMag = 1/(0.5*eplus*hbar_Planck*c_squared)`.
///
/// P26b: both from G4ENSDFSTATE's ground-state row - columns 6 and 7 of ENSDFSTATE.dat as
/// `G4NuclideTable::GenerateNuclide` reads them, mu in J/T multiplied by `joule/tesla` as that
/// function does (`data/ensdf_ground_states.hh`, written by tools/extract_ensdf_ground.pl, whose
/// header says which rows `CreateIon` can find). N14 has 2J = 2 and a moment of 2.039e-27 J/T,
/// 0.404 nuclear magnetons; C12, O16 and Ca40 have 2J = 0. Where ENSDFSTATE has NO ground row,
/// `CreateIon` keeps its own defaults, J = 0 and mu = 0, and so does this - but
/// `ion_ground_state(...).found` is false there, and `step_hadron` refuses that ion's delta rays
/// by name (`kIonDeltaRay`) instead of sampling them on a default. docs/RISK.md V260.
///
/// Before P26b both were 0 and -1 for every nuclide - exactly right for an even-even one, wrong
/// for one with spin - and the ion's whole delta-ray channel was refused by name because of it
/// (V248). The one consumer is still the projectile form-factor rejection on
/// `em::sample_hadron_delta`'s Bethe-Bloch branch: an ion's delta-ray RATE is GenericIon's table
/// (`em::ion_delta_xs`), whose definition is G4GenericIon's and carries spin 1/2 whatever the ion.
/// Nothing else in this port reads an ion's `spin` or `mag_moment2`: its dE/dx and range are
/// GenericIon's tables scaled, and its multiple scattering is Urban's, which reads neither.
template <typename real_t>
struct IonGroundState {
  real_t spin;         ///< 2J/2, or 0 where ENSDFSTATE has no ground row (CreateIon's default)
  real_t mag_moment2;  ///< G4BetheBlochModel's magMoment2; -1 from a zero moment
  bool found;          ///< ENSDFSTATE has a ground-state row for (Z, A)
};

/// CLHEP's `(joule/tesla)*aMag`: a moment of 1 J/T, per MeV of mass, in the units
/// SetupParameters squares. Built from CLHEP 2.4.6's own definitions in its own order
/// (Units/SystemOfUnits.h, Units/PhysicalConstants.h as installed with 11.1.1), so every
/// intermediate rounds as Geant4's does. About 2.1101e23 /MeV: the proton's row,
/// 1.41060674e-26 J/T, times its 938.272 MeV gives 2.7928, its g/2 in nuclear magnetons.
__host__ __device__ inline double ion_moment_per_joule_tesla_mev() {
  constexpr double eplus = 1.;
  constexpr double e_SI = 1.602176634e-19;
  constexpr double electronvolt = 1.e-6;
  constexpr double joule = electronvolt / e_SI;
  constexpr double second = 1.e+9;
  constexpr double meter = 1000.;
  constexpr double meter2 = meter * meter;
  constexpr double megavolt = 1. / eplus;
  constexpr double volt = 1.e-6 * megavolt;
  constexpr double tesla = volt * second / meter2;
  constexpr double pi = 3.14159265358979323846;
  constexpr double twopi = 2 * pi;
  constexpr double h_Planck = 6.62607015e-34 * joule * second;
  constexpr double hbar_Planck = h_Planck / twopi;
  constexpr double c_light = 2.99792458e+8 * meter / second;
  constexpr double c_squared = c_light * c_light;
  constexpr double aMag = 1. / (0.5 * eplus * hbar_Planck * c_squared);
  return (joule / tesla) * aMag;
}

/// The ground state's spin and magMoment2 for (Z, A) of nuclear mass `mass` (MeV).
template <typename real_t>
__host__ __device__ inline IonGroundState<real_t> ion_ground_state(int z, int a, double mass) {
  const int i = data::ensdf_ground_index(z, a);
  if (i < 0) { return {real_t(0), real_t(-1), false}; }
  // Geant4: `ionMu *= (joule/tesla)` in GenerateNuclide, then `GetPDGMagneticMoment()*mass*aMag`
  // in SetupParameters. Folding joule/tesla into aMag reorders one multiplication;
  // tests/test_ion_delta.cu holds the result to Geant4's own magMoment2 at every nuclide.
  const double magmom = data::ensdf_ground_mu()[i] * mass * ion_moment_per_joule_tesla_mev();
  return {static_cast<real_t>(0.5 * data::ensdf_ground_two_j()[i]),
          static_cast<real_t>(magmom * magmom - 1.0), true};
}

template <typename real_t>
__host__ __device__ inline ParticleDef<real_t> ion_particle_def(int z, int a) {
  const double md = data::nuclear_mass<double>(a, z);
  const IonGroundState<real_t> gs = ion_ground_state<real_t>(z, a, md);
  return {static_cast<real_t>(md),
          static_cast<real_t>(z),
          gs.spin,                   // ENSDFSTATE's 2J / 2 - see above
          (z > 1),                   // is_ion, G4BetheBlochModel::Initialise's condition
          false,                     // is_alpha - (2,4) is kAlpha and never reaches here
          false,                     // is_lepton
          gs.mag_moment2};           // from ENSDFSTATE's moment - see above
}

/// The particle one step is stepping: the species AND its definition.
///
/// For every species but a real nucleus these are two views of one thing and `def` is just
/// `particle_def(type)`. For `kGenericIon` they are not - see the block above - so a stepper
/// builds this once per step and hands it to everything that needs a mass or a charge.
///
/// `z`/`a` are zero for a non-ion, and `is_real_ion()` is the one predicate the scaling and the
/// elastic channel branch on. They are NOT redundant with `def`: the delta-ray form factor
/// needs the mass NUMBER (`G4NistManager::GetA27`) and a charge does not give it.
template <typename real_t>
struct SteppedHadron {
  ParticleType type = ParticleType::kNumTypes;
  ParticleDef<real_t> def{};
  int z = 0;
  int a = 0;
  /// P26b: a real nucleus whose spin and moment G4ENSDFSTATE states (`ion_ground_state().found`).
  /// False for every species but a real nucleus, where it is never read.
  bool spin_known = false;
  __host__ __device__ bool is_real_ion() const { return z > 0 && a > 0; }
};

template <typename real_t>
__host__ __device__ inline SteppedHadron<real_t> stepped_hadron(ParticleType t) {
  return {t, particle_def<real_t>(t), 0, 0, false};
}

/// A real nuclide, stepped as `kGenericIon`. (Z, A) must be one `particle_type_of_nucleus` maps
/// to `kGenericIon`; the five it maps elsewhere have species of their own and go through
/// `stepped_hadron`. One ENSDFSTATE lookup a step: `ion_particle_def`'s body, inlined here so the
/// `found` flag comes out of the same search.
template <typename real_t>
__host__ __device__ inline SteppedHadron<real_t> stepped_ion(int z, int a) {
  const double md = data::nuclear_mass<double>(a, z);
  const IonGroundState<real_t> gs = ion_ground_state<real_t>(z, a, md);
  const ParticleDef<real_t> def{static_cast<real_t>(md), static_cast<real_t>(z), gs.spin,
                                (z > 1), false, false, gs.mag_moment2};
  return {ParticleType::kGenericIon, def, z, a, gs.found};
}

/// `G4VEnergyLossProcess::massRatio` for the particle being stepped.
///
/// For a real ion that is `proton_mass_c2/newmass`: `G4VEnergyLossProcess::StartTracking`'s `isIon` branch, where
/// GenericIon's own process has no base particle. `G4EmCalculator::UpdateParticle` has G4GenericIon's mass there, the
/// literal 0.9382723 GeV, 3e-7 more; this function did too until V1066 held it to a running track.
template <typename real_t>
__host__ __device__ inline real_t hadron_mass_ratio(const SteppedHadron<real_t>& h) {
  if (h.is_real_ion()) {
    return units::proton_mass_c2<real_t>() / h.def.mass;
  }
  const ParticleType base = hadron_base_particle(h.type);
  if (base == h.type) { return real_t(1); }
  return particle_def<real_t>(base).mass / h.def.mass;
}

/// `G4VEnergyLossProcess::chargeSqRatio` for the particle being stepped.
///
/// A real ion always takes the DYNAMIC form. `G4EmTableUtil::CheckIon` sets `isIon` for any
/// particle whose type is "nucleus" except deuteron, triton, alpha+ and alpha by name, and
/// `PostStepGetPhysicalInteractionLength`'s `if(isIon)` then refreshes `chargeSqRatio` from
/// `currentModel->ChargeSquareRatio(track)` on every step - which resolves through
/// `G4Bragg/BetheBlochModel::GetChargeSquareRatio` to `G4EmCorrections::
/// EffectiveChargeSquareRatio` to `G4ionEffectiveCharge`, i.e. to `ion_effective_charge` times
/// its `chargeCorrection`, squared. `uses_dynamic_effective_charge` names He3 for the same
/// reason; a real ion is the general case of it.
template <typename real_t>
__host__ __device__ inline real_t hadron_charge_sq_ratio(const data::Material<real_t>& m,
                                                         const SteppedHadron<real_t>& h,
                                                         real_t kinetic) {
  if (h.is_real_ion()) {
    real_t corr = real_t(1);
    const real_t qc = ion_effective_charge(m, h.def, kinetic, corr) * corr;
    return qc * qc;
  }
  return hadron_charge_sq_ratio<real_t>(m, h.type, kinetic);
}

/// P26: `G4VEmModel::CorrectionsAlongStep` as `G4VEnergyLossProcess::AlongStepDoIt` calls it
/// under `if(isIon)` - after the mean loss (short or long step), before the fluctuations - for the
/// species `G4EmTableUtil::CheckIon` makes `isIon`: He3 and every real nucleus, not the alpha or
/// the deuteron (excluded by name). Both models QBBC's `G4ionIonisation` uses have the same body
/// (G4BraggIonModel.cc and G4BetheBlochModel.cc, 11.1.1):
///
///     if(isAlpha) { return; }
///     if(eloss >= preKinEnergy || eloss < preKinEnergy*0.05) { return; }
///     const G4double e = std::max(preKinEnergy - eloss*0.5, preKinEnergy*0.5);
///     const G4double q20 = corr->EffectiveChargeSquareRatio(p, mat, preKinEnergy);
///     const G4double q2 = corr->EffectiveChargeSquareRatio(p, mat, e);
///     const G4double qfactor = q2/q20;
///     eloss *= qfactor;
///
/// and `AlongStepDoIt` then takes `eloss = std::max(eloss, 0.0)`. The effective charge squared is
/// `hadron_charge_sq_ratio`, which is `EffectiveChargeSquareRatio` (its note above), at the two
/// energies. The ion's mean loss on a step that loses 5% or more is evaluated at the step's mean
/// effective charge rather than the pre-step one, and it is the step a slowing ion takes.
///
/// `__noinline__`: two effective-charge evaluations, reached on the rare long step of one
/// species family, are not worth their registers inlined into every hadron step.
template <typename real_t>
__host__ __device__ __noinline__ real_t ion_corrections_along_step(
    const data::Material<real_t>& m, const SteppedHadron<real_t>& h, real_t pre_kin_energy,
    real_t eloss) {
  if (eloss >= pre_kin_energy || eloss < pre_kin_energy * real_t(0.05)) { return eloss; }
  const real_t e_mid = pre_kin_energy - eloss * real_t(0.5);
  const real_t e_half = pre_kin_energy * real_t(0.5);
  const real_t e = (e_mid > e_half) ? e_mid : e_half;
  const real_t q20 = hadron_charge_sq_ratio<real_t>(m, h, pre_kin_energy);
  const real_t q2 = hadron_charge_sq_ratio<real_t>(m, h, e);
  const real_t qfactor = q2 / q20;
  eloss *= qfactor;
  return (eloss > real_t(0.0)) ? eloss : real_t(0.0);
}

/// Range as a function of energy, per species and material.
///
/// The same shape as em::RangeTable for electrons, and for the same two reasons: a step is
/// limited by a fraction of the remaining range, and the energy after a step of known length
/// is the inverse lookup. Doing either from dE/dx directly would mean integrating inside the
/// stepper, per track, per step.
template <typename real_t>
struct HadronRangeRow {
  /// Restricted ionisation dE/dx, MeV/mm, and its spline second derivatives.
  real_t dedx[static_cast<int>(HadronSpecies::kCount)][kHadronRangeMaxBins];
  real_t dedx_d2[static_cast<int>(HadronSpecies::kCount)][kHadronRangeMaxBins];
  /// The same `dedx` row splined ALWAYS - the base particle's `IonisationTable()`, which is what
  /// a species with a base particle reads instead of the base's own DEDX table.
  ///
  /// P23a, measured on the running Geant4 before it was written (`ref/oracle/
  /// strange_vectors.csv`): `G4LossTableManager::CopyTables` (11.1.1, G4LossTableManager.cc:751)
  /// gives a derived particle `SetDEDXTable(base_proc->IonisationTable(), fRestricted)` - the
  /// hIoni-only vector, never summed with hBrems/hPairProd and therefore splined - while its
  /// range and inverse range ARE the base's own objects. For a base whose DEDX table is splined
  /// anyway (proton, GenericIon) the two read the same; for the antiproton, whose DEDX table is
  /// the linear part2 vector `hadron_table_uses_spline` describes, they do not, and the four
  /// strange baryons scaled from it - sigma-, xi-, omega-, anti_sigma+ - read a SPLINE through
  /// the antiproton's nodes. Read through the antiproton's linear interpolation instead, their
  /// dE/dx was 6% off Geant4's at 10 keV and 14% across the 2-100 MeV band in air, on exactly
  /// the antiproton's own nodes. Same nodes, other interpolation: `dedx` is shared, only the
  /// second derivatives differ, and for every splined base they are bit-for-bit `dedx_d2`.
  ///
  /// P53: `dedx` is the SUM with the two radiative processes where the species has them, and the `IonisationTable` is not:
  /// `ioni` holds it. A deuteron, a triton and a hyperon read the proton's or antiproton's here and never its radiation.
  real_t ioni[static_cast<int>(HadronSpecies::kCount)][kHadronRangeMaxBins];
  real_t ioni_d2[static_cast<int>(HadronSpecies::kCount)][kHadronRangeMaxBins];

  /// Range, mm, and its spline second derivatives.
  real_t range[static_cast<int>(HadronSpecies::kCount)][kHadronRangeMaxBins];
  real_t range_d2[static_cast<int>(HadronSpecies::kCount)][kHadronRangeMaxBins];

  /// Second derivatives of the *inverse* range table: G4LossTableBuilder::BuildInverseRangeTable
  /// stores the same points with range as the abscissa and energy as the ordinate, and splines
  /// that. The abscissae are the range row itself, so only the derivatives need their own array.
  real_t inv_d2[static_cast<int>(HadronSpecies::kCount)][kHadronRangeMaxBins];
};

template <typename real_t>
struct HadronRangeTable : data::MaterialRows<HadronRangeTable<real_t>, HadronRangeRow<real_t>> {
  real_t e_min, e_max;  ///< MeV, Geant4's MinKinEnergy and MaxKinEnergy
  int n_materials = 0;
  int n_bins = kHadronRangeBins;  ///< points filled of `kHadronRangeMaxBins`: `StepRange`. These three begin as Geant4 has them, for who fills the table from a running Geant4
  /// `linLossLimit`, the share of the energy above which a step's loss comes from the ranges: of G4ionIonisation, which sets its own, and of the others.
  real_t loss_limit_ion = real_t(0.02), loss_limit = real_t(0.01);

  /// The shared log grid. Held rather than recomputed because the spline needs the abscissae
  /// as an array, and because the inverse lookup uses it as the *ordinate*.
  real_t energy[kHadronRangeMaxBins];

  /// P46: `G4MuPairProductionModel`'s sampling tables, for mu+ and mu- alike - QBBC registers ONE
  /// `G4MuPairProduction` on both (G4EmBuilder::ConstructCharged), so one model and one table,
  /// which depends on the muon mass alone. Here rather than in a Scene member of its own because
  /// this struct is uploaded whole and read by the one stepper that needs it, so no engine
  /// host code changes; 841 kB in double beside the range tables' megabyte. Built by
  /// `build_hadron_range_table`, so every caller that builds the ranges has it.
  ///
  /// P53: one for each of `radiative_row`'s models, 3.4 MB together.
  MuPairSamplingTable<real_t> pair_sampling[kNumRadiativeRows];

  /// Restricted ionisation dE/dx at this energy, MeV/mm.
  ///
  /// G4VEnergyLossProcess::GetDEDXForScaledEnergy: the spline, then a sqrt taper below
  /// MinKinEnergy. The taper is Geant4's and is why nothing clamps to the first bin.
  __host__ __device__ real_t dedx_at(HadronSpecies sp, int material, real_t kinetic) const {
    const real_t* row = this->row(material).dedx[static_cast<int>(sp)];
    const real_t* d2 = this->row(material).dedx_d2[static_cast<int>(sp)];
    real_t x = data::spline_value<real_t>(energy, row, d2, n_bins, kinetic);
    if (kinetic < e_min) { x *= sqrt(kinetic / e_min); }
    return fmax(x, real_t(0));
  }

  /// `dedx_at` through the base's `IonisationTable()` - the always-splined `ioni_d2` - which is
  /// what a species with a base particle reads. See `ioni_d2`.
  __host__ __device__ real_t ioni_dedx_at(HadronSpecies sp, int material, real_t kinetic) const {
    const real_t* row = this->row(material).ioni[static_cast<int>(sp)];
    const real_t* d2 = this->row(material).ioni_d2[static_cast<int>(sp)];
    real_t x = data::spline_value<real_t>(energy, row, d2, n_bins, kinetic);
    if (kinetic < e_min) { x *= sqrt(kinetic / e_min); }
    return fmax(x, real_t(0));
  }

  /// Range, mm. G4VEnergyLossProcess::GetScaledRangeForScaledEnergy, same taper.
  __host__ __device__ real_t lookup(HadronSpecies sp, int material, real_t kinetic) const {
    const real_t* row = this->row(material).range[static_cast<int>(sp)];
    const real_t* d2 = this->row(material).range_d2[static_cast<int>(sp)];
    real_t r = data::spline_value<real_t>(energy, row, d2, n_bins, kinetic);
    if (kinetic < e_min) { r *= sqrt(kinetic / e_min); }
    return fmax(r, real_t(0));
  }

  /// The energy whose range is @p r, MeV.
  ///
  /// G4VEnergyLossProcess::ScaledKinEnergyForLoss: the inverse table's spline above its first
  /// point, and `minKinEnergy * (r/rmin)^2` below it - the exact inverse of the sqrt taper the
  /// two lookups above apply, which is why they have to be the same taper.
  __host__ __device__ real_t energy_from_range(HadronSpecies sp, int material, real_t r) const {
    const real_t* row = this->row(material).range[static_cast<int>(sp)];
    const real_t* d2 = this->row(material).inv_d2[static_cast<int>(sp)];
    const real_t rmin = row[0];
    if (r < rmin) {
      if (r <= real_t(0)) { return real_t(0); }
      const real_t x = r / rmin;
      return e_min * x * x;
    }
    return data::spline_value<real_t>(row, energy, d2, n_bins, r);
  }

  // ------------------------------------------------------------------ by particle
  //
  // The three above take a tabulated species and an energy in that species' own terms. These
  // take a *particle* and do what G4VEnergyLossProcess does for one with no table of its own:
  // look the base particle's table up at a scaled energy and rescale the answer.
  //
  //     scaledE = E * massRatio                massRatio = m_base / m_this
  //     dE/dx   = chargeSqRatio * table_dedx(scaledE)
  //     range   = table_range(scaledE) / (chargeSqRatio * massRatio)
  //
  // For the ten species that have their own table both ratios are exactly 1 and these are the
  // functions above with one extra multiply. Callers should prefer these anyway: a species
  // gaining or losing a table of its own then changes nothing at the call site.

  /// Restricted ionisation dE/dx for this particle, MeV/mm.
  __host__ __device__ real_t dedx_for(const data::Material<real_t>& m, ParticleType t,
                                      int material, real_t kinetic) const {
    return dedx_for(m, stepped_hadron<real_t>(t), material, kinetic);
  }
  __host__ __device__ real_t dedx_for(const data::Material<real_t>& m,
                                      const SteppedHadron<real_t>& h, int material,
                                      real_t kinetic) const {
    const real_t mr = hadron_mass_ratio<real_t>(h);
    // A species with its own table reads its DEDX table; one with a base particle reads the
    // base's IonisationTable - `ioni_d2`'s note has the Geant4 line.
    const HadronSpecies sp = hadron_species_of<real_t>(h.type);
    const bool scaled = (hadron_base_particle(h.type) != h.type);
    return hadron_charge_sq_ratio<real_t>(m, h, kinetic)
           * (scaled ? ioni_dedx_at(sp, material, kinetic * mr)
                     : dedx_at(sp, material, kinetic * mr));
  }

  /// Range for this particle, mm.
  __host__ __device__ real_t range_for(const data::Material<real_t>& m, ParticleType t,
                                       int material, real_t kinetic) const {
    return range_for(m, stepped_hadron<real_t>(t), material, kinetic);
  }
  __host__ __device__ real_t range_for(const data::Material<real_t>& m,
                                       const SteppedHadron<real_t>& h, int material,
                                       real_t kinetic) const {
    const real_t mr = hadron_mass_ratio<real_t>(h);
    const real_t reduce = real_t(1) / (hadron_charge_sq_ratio<real_t>(m, h, kinetic) * mr);
    return reduce * lookup(hadron_species_of<real_t>(h.type), material, kinetic * mr);
  }

  /// The kinetic energy at which this particle has range @p r, MeV.
  ///
  /// The inverse of range_for, and it has to undo both scalings in the right order: the table
  /// is inverted on the *scaled* range, and what comes back is a *scaled* energy.
  ///
  /// The charge-square ratio is a function of energy for an ion, and the energy is what is
  /// being solved for - so this needs one it does not have. Geant4 has the same problem and
  /// answers it the same way: `chargeSqRatio` is whatever
  /// AlongStepGetPhysicalInteractionLength last set from the *pre-step* energy, and stays that
  /// for the whole step. @p at_energy is that pre-step energy; pass the energy the step
  /// started at.
  __host__ __device__ real_t energy_from_range_for(const data::Material<real_t>& m,
                                                   ParticleType t, int material, real_t r,
                                                   real_t at_energy) const {
    return energy_from_range_for(m, stepped_hadron<real_t>(t), material, r, at_energy);
  }
  __host__ __device__ real_t energy_from_range_for(const data::Material<real_t>& m,
                                                   const SteppedHadron<real_t>& h, int material,
                                                   real_t r, real_t at_energy) const {
    const real_t mr = hadron_mass_ratio<real_t>(h);
    const real_t reduce = real_t(1) / (hadron_charge_sq_ratio<real_t>(m, h, at_energy) * mr);
    const real_t scaled =
        energy_from_range(hadron_species_of<real_t>(h.type), material, r / reduce);
    return scaled / mr;
  }

  /// The mean loss of a step of @p step mm from @p kinetic, whose range is @p range: G4VEnergyLossProcess::AlongStepDoIt before the ion's corrections and the straggling. A short step takes dE/dx where it
  /// begins, one that loses more than `linLossLimit` of the energy goes through the ranges (`StepRange`). What is below that share must stay with dE/dx: in vacuum R - s is R in double (V84).
  ///
  /// Not held above 0, for Geant4 does not until the energy is set: where 11.1.1's range table of a negative hadron runs backwards (problem 2531, V1057; G4GPU_LOSS_TABLES=11.1.1) the inversion gives
  /// more energy than the track has, and it leaves with that (V1077).
  __host__ __device__ real_t mean_loss(const data::Material<real_t>& m, const SteppedHadron<real_t>& h, int material, real_t kinetic, real_t step, real_t range) const {
    real_t loss = step * dedx_for(m, h, material, kinetic);
    if (loss > kinetic * (uses_ion_ionisation(h.type) ? loss_limit_ion : loss_limit)) {
      loss = kinetic - energy_from_range_for(m, h, material, fmax(range - step, real_t(0)), kinetic);
    }
    return fmin(loss, kinetic);
  }
};

/// Builds the dE/dx, range and inverse-range tables, by G4LossTableBuilder's algorithm.
///
/// Not "integrate 1/(dE/dx)". Geant4 integrates its *own interpolated table*, and the
/// difference is not academic - the table is 7 points per decade and the models it samples are
/// discontinuous at their boundaries, so the function being integrated is not the model.
///
///   G4LossTableBuilder::BuildRangeTable, verbatim:
///     range(0) = 2 * E(0) / dedx(0)
///     range(j) = range(j-1) + sum over n=100 midpoint sub-steps of de / dedx_spline(e)
///
/// The seed's factor of two is not a fudge: below its lowest tabulated energy the stopping
/// power goes as sqrt(E), and the integral of 1/sqrt from zero to E is 2E/dedx(E) rather than
/// E/dedx(E). Getting it wrong made the proton range 50.008% short at 1 keV in every material -
/// a factor of two, to four digits, constant, which is what a boundary condition looks like and
/// not what a physics error looks like.
///
/// @param cuts per-material electron production threshold, MeV. The range is *restricted*:
///             Geant4's range table integrates the restricted dE/dx, so energy that leaves as
///             a delta ray is not counted as stopping the primary.
template <typename real_t>
__host__ inline void build_hadron_range_table(const data::Material<real_t>* mats,
                                              const real_t* cuts, HadronRangeTable<real_t>& t,
                                              const ShellTables<real_t>* shell = nullptr,
                                              int n_materials = data::kNumMaterials) {
  t.e_min = real_t(kHadronRangeEMin);
  t.e_max = real_t(kHadronRangeEMax);
  t.need(n_materials, "the hadron range tables");
  t.n_materials = n_materials;
  const bool fine = step_range_choice() == StepRange::kRepaired;
  const int per_decade = fine ? kHadronRangeFineBinsPerDecade : kHadronRangeBinsPerDecade;
  const int bins = 12 * per_decade + 1;
  t.n_bins = bins;
  t.loss_limit = real_t(fine ? 5e-4 : 0.01);      // G4EmParameters::LinearLossLimit
  t.loss_limit_ion = real_t(fine ? 5e-4 : 0.02);  // G4ionIonisation.cc:85
  for (int r = 0; r < kNumRadiativeRows; ++r) {
    build_mu_pair_sampling_table<real_t>(t.pair_sampling[r],
                                         static_cast<double>(particle_def<real_t>(radiative_row_species(r)).mass));
  }

  for (int b = 0; b < bins; ++b) {
    t.energy[b] = static_cast<real_t>(
        kHadronRangeEMin * std::pow(10.0, double(b) / per_decade));
  }

  std::vector<double> x(bins);
  for (int b = 0; b < bins; ++b) { x[b] = static_cast<double>(t.energy[b]); }

  const bool ok = data::for_each_material(n_materials, [&](int m) {
    HadronRangeRow<real_t>& row = t.row(m);
    const real_t cut = (cuts != nullptr) ? cuts[m] : real_t(0.99e-3);
    std::vector<double> y(bins), d2(bins);
    for (int s = 0; s < static_cast<int>(HadronSpecies::kCount); ++s) {
      const ParticleType pt = hadron_species_particle(static_cast<HadronSpecies>(s));

      // ---- dE/dx on Geant4's grid, and its spline.
      //
      // THE TWO MODELS ARE JOINED (P52, docs/RISK.md V1043). They disagree at the energy where one
      // hands over to the other - an alpha's by 1.5% in water, GenericIon's by 2% - and
      // `G4EmModelManager::FillDEDXVector` multiplies the upper one by `1 + del/e`,
      // `del = (low/high - 1)*elow`, so that the table is continuous there and the shift dies as
      // 1/e. A node AT the boundary belongs to the lower model (`e <= LowEdgeEnergy(k)`).
      const ParticleDef<real_t> pd = particle_def<real_t>(pt);
      const real_t elow = ioni_model_boundary<real_t>(pt, pd);
      const HadronIoniModel high = hadron_ioni_model(pt, pd, elow);
      const HadronIoniModel low = hadron_ioni_model(pt, pd, elow * real_t(0.5));
      auto at_boundary = [&](HadronIoniModel k) {
        return static_cast<double>(hadron_ioni_dedx_of(k, mats[m], pt, elow, cut, shell));
      };
      const double d_low = at_boundary(low), d_high = at_boundary(high);
      const double join = (d_high > 0.0) ? (d_low / d_high - 1.0) * static_cast<double>(elow) : 0.0;
      for (int b = 0; b < bins; ++b) {
        const double e = x[b];
        const bool below = (e <= static_cast<double>(elow));
        const double model = static_cast<double>(
            hadron_ioni_dedx_of(below ? low : high, mats[m], pt, t.energy[b], cut, shell));
        y[b] = below ? model : (1.0 + join / e) * model;
      }
      // Geant4 skips leading zero bins and rebuilds the vector on a shorter grid. That would be
      // a different table from this one, so a zero is refused rather than worked around - if a
      // model ever returns zero at 100 eV this needs the shrinking grid, and silently building
      // something else would hide it.
      if (!(y[0] > 0.0)) {
        std::printf("\nFATAL: dE/dx is zero at %g MeV for species %d in material %d.\n"
                    "  G4LossTableBuilder::BuildRangeTable drops leading zero bins and builds\n"
                    "  the range on a shorter grid; this table has a fixed grid and would\n"
                    "  silently be a different table. See build_hadron_range_table.\n",
                    kHadronRangeEMin, s, m);
        return false;
      }
      // `G4LossTableBuilder::BuildDEDXTable` (P53): the sum, at each node, of the ionisation's, the bremsstrahlung's and the
      // pair production's restricted losses, the last two below the photon and the POSITRON cut. A pair has at least
      // 4 electron masses: with a positron cut below 2.04 MeV, 7 mm in water, all pairs are secondaries, and the photons
      // below a keV are 1e-9 of the loss. With cuts of 50 mm the pairs are 0.2% of it at 100 TeV.
      const std::vector<double> yi = y;
      if (const int rad = radiative_row(pt); rad >= 0) {
        for (int b = 0; b < bins; ++b) {
          y[b] += static_cast<double>(radiative_brem_dedx<real_t>(mats[m], rad, t.energy[b], mats[m].cut_gamma))
                  + static_cast<double>(mu_pair_dedx<real_t>(mats[m], pt, t.energy[b], mats[m].cut_positron));
        }
      }
      // Splined for part1 of each charge pair and NOT for part2, which is Geant4's behaviour
      // and not a choice - see hadron_table_uses_spline above. Zeroing the second derivatives
      // is exact rather than approximate: spline_value's correction term is
      // `b*(b-1)*((2-b)*d2[i] + (1+b)*d2[i+1])*dl*dl/6`, so all-zero d2 leaves `y1 + b*dy`,
      // which is character for character what G4PhysicsVector::LinearInterpolation returns
      // when useSpline is false.
      const bool use_spline = hadron_table_uses_spline(static_cast<HadronSpecies>(s));
      if (use_spline) {
        data::fill_second_derivatives(x.data(), y.data(), bins, d2.data());
      } else {
        std::fill(d2.begin(), d2.end(), 0.0);
      }
      for (int b = 0; b < bins; ++b) {
        row.dedx[s][b] = static_cast<real_t>(y[b]);
        row.dedx_d2[s][b] = static_cast<real_t>(d2[b]);
      }
      // The IonisationTable and its spline, which a derived species reads (`ioni_d2`).
      {
        std::vector<double> id2(bins);
        data::fill_second_derivatives(x.data(), yi.data(), bins, id2.data());
        for (int b = 0; b < bins; ++b) {
          row.ioni[s][b] = static_cast<real_t>(yi[b]);
          row.ioni_d2[s][b] = static_cast<real_t>(id2[b]);
        }
      }

      // ---- range, by integrating that table as it will be read.
      //
      // `d2` is zero for an unsplined species, so this one call is Geant4's integral of the
      // spline for part1 and of the chord for part2. G4LossTableBuilder::BuildRangeTable
      // integrates `pv->Value(energy, idx)`, which is whichever interpolation the vector
      // carries, so the values differ between the two charges as well as the interpolation.
      constexpr int kSub = 100;  // G4LossTableBuilder's n
      const double del = 1.0 / kSub;
      std::vector<double> r(bins);
      double e1 = x[0];
      double range = 2.0 * e1 / y[0];
      r[0] = range;
      for (int j = 1; j < bins; ++j) {
        const double e2 = x[j];
        const double de = (e2 - e1) * del;
        double e = e2 + de * 0.5;
        double sum = 0.0;
        for (int k = 0; k < kSub; ++k) {
          e -= de;
          const double d =
              data::spline_value<double>(x.data(), y.data(), d2.data(), bins, e);
          if (d > 0.0) { sum += de / d; }
        }
        range += sum;
        r[j] = range;
        e1 = e2;
      }

      std::vector<double> rd2(bins, 0.0);
      if (use_spline) {
        data::fill_second_derivatives(x.data(), r.data(), bins, rd2.data());
      }
      // The inverse table: the same points, range as abscissa, energy as ordinate, and ALWAYS
      // splined. G4LossTableBuilder::BuildInverseRangeTable makes a fresh
      // G4PhysicsFreeVector(npoints, splineFlag) rather than copying the range vector, so the
      // one asymmetry the negatives have is a linearly interpolated R against a splined R^-1.
      // That is the pair AlongStepDoIt's long branch composes, and it is why the two are built
      // with different rules here.
      std::vector<double> id2(bins);
      data::fill_second_derivatives(r.data(), x.data(), bins, id2.data());

      for (int b = 0; b < bins; ++b) {
        row.range[s][b] = static_cast<real_t>(r[b]);
        row.range_d2[s][b] = static_cast<real_t>(rd2[b]);
        row.inv_d2[s][b] = static_cast<real_t>(id2[b]);
      }
    }
    return true;
  });
  if (!ok) { g4gpu::seats::leave(2); }
}

}  // namespace g4gpu::em
