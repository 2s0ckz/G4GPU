// Everything a stepping kernel needs to look up, gathered into one struct.
//
// Split out of the old physics/transport.cuh when the thread-per-event path was retired.
// The scheduler is the only transport loop now, so this header holds the shared description
// of the world and nothing else.
#pragma once
#include "core/rng.cuh"  // RunKey
#include "data/brems_data.cuh"
#include "data/materials.cuh"
#include "data/photoelectric_data.cuh"
#include "data/rayleigh_data.cuh"
#include "geometry/navigator.cuh"
#include "physics/em/electron_processes.cuh"
#include "physics/em/element_selectors.cuh"  // P52
#include "physics/em/hadron_lambda.cuh"  // P52
#include "physics/em/hadron_range.cuh"
#include "physics/em/lepton_lambda.cuh"  // P44
#include "physics/em/urban_msc.cuh"
#include "physics/em/wentzel_msc.cuh"

namespace g4gpu {

/// Pointers into device memory for the geometry and every physics table.
/// Which processes are active.
///
/// All on is the validated configuration and the default; turning one off is a *study* tool -
/// "how much of this dose is Compton?" - not a physics choice, and the answer is only
/// meaningful because the all-on case is the one checked against Geant4.
///
/// Ionisation is deliberately absent. It is the continuous energy loss along a step, and
/// without it a lepton has infinite range and never stops; there is no configuration in which
/// switching it off yields a number worth having, so the toggle is not offered.
struct ProcessFlags {
  bool photoelectric = true;
  bool compton = true;
  bool rayleigh = true;
  bool pair_production = true;
  bool bremsstrahlung = true;
  bool annihilation = true;
  bool multiple_scattering = true;
  /// `CoulombScat` - G4CoulombScattering, the single-scattering half of the pair whose
  /// continuous half is WentzelVI multiple scattering. On e+- above
  /// G4EmParameters::MscEnergyLimit() (100 MeV) and on every singly-charged hadron from 100 eV;
  /// the ions do not have it at all in option0. See physics/em/coulomb_scattering.cuh for which
  /// species and why, and physics/stepper.cuh for the two call sites.
  ///
  /// It is a study switch like the others, and it is also the flag `ref/b1hadron/stage1_*.mac`
  /// no longer has to inactivate on the Geant4 side.
  bool coulomb_scattering = true;
};

/// A null table means the corresponding process is switched off.
template <typename real_t>
struct Scene {
  geom::Geometry<real_t> geometry;
  const data::Material<real_t>* materials;
  const em::RangeTable<real_t>* range_table;
  const data::PhotoElectricTable<real_t>* photoelectric;
  const data::BremsTable<real_t>* brems;
  const data::SBTableSet<real_t>* sb;   ///< differential tables, for sampling the photon
  const data::RayleighTable<real_t>* rayleigh;
  const em::UrbanTable<real_t>* msc;    ///< transport mfp and Urban coefficients
  /// `G4VMscModel::xSectionTable` for the e+- WentzelVI model - the transport mean free path
  /// from 100 MeV to 100 TeV, which is the half of the lepton msc range Urban does not cover.
  /// NOT nullable in a run that can produce an electron above `em::kMscEnergyLimit()`:
  /// `step_lepton` refuses such a track by name rather than scattering it with Urban's table
  /// read past its ceiling, which is how docs/RISK.md V64 happened.
  const em::WentzelLeptonTable<real_t>* wv_lepton;
  /// Range table for protons and alphas. Null when no hadron can appear in the run, which is
  /// every gamma- or electron-driven run; step_hadron is then never reached.
  const em::HadronRangeTable<real_t>* hadron_range;
  /// The electron production cut expressed as a *range* in mm, not an energy.
  /// G4WentzelVIModel::ComputeTruePathLengthLimit reads it straight off the couple and uses it
  /// to soften its step limit; it is the one place in the transport that wants the cut in the
  /// units it was set in rather than the energy it converts to.
  real_t range_cut;
  /// Retained so existing drivers still construct a Scene the same way; scoring itself is a
  /// per-volume flag now, so that any number of volumes can be scored.
  int scoring_volume;
  ProcessFlags processes{};
  /// P44 (docs/RISK.md V351): the e+- lambda tables of eIoni and eBrem and their peaks, from which
  /// `step_lepton` draws its delta-ray, brems and annihilation rates with Geant4's integral
  /// approach. LAST, and defaulted, so every aggregate initialiser of a Scene written before P44
  /// still compiles - and leaves it null, which is the pre-P44 arithmetic (the models at the
  /// pre-step energy, no rejection). `G4GPU_EM_INTEGRAL=0` is the engine's way to ask for that.
  const em::LeptonLambdaTables<real_t>* lepton_lambda = nullptr;
  /// P52 (docs/RISK.md V1041): the same for the muons, the charged hadrons and the ions, with the
  /// hadronic processes' cross-section peaks (`em/hadron_lambda.cuh`). Null is every rate at the
  /// step's own energy; `G4GPU_HADRON_INTEGRAL=0` asks for it. Last and defaulted, as above.
  const em::HadronLambdaTables<real_t>* hadron_lambda = nullptr;
  /// P64 (docs/RISK.md V1122): the run's seed, as the key words of every generator made from a
  /// track. Here because the Scene is the one argument every stepping and interaction kernel
  /// takes; `BeamOn` sets it. Defaulted for the same reason as the pointer above.
  RunKey run_key{};
  /// P64 (V1123): the position in the run's stream of the window's event 0, which with a track's own
  /// `event` is the event word of its random streams (`track_rng`). Set with `run_key`.
  uint32_t event_base = 0u;
  /// The number of the event in each place, for the seats that serve another program (`Table::name_event`). Null: by the base.
  const uint32_t* event_number = nullptr;
  /// P52 (docs/RISK.md V1053): which element of a compound an electromagnetic interaction happens on. Unlike
  /// the two above it has no "off": the integral-approach switches leave it, and an interaction that finds
  /// it null stops the run. Apart from the lambda tables because the hybrid overwrites those with Geant4's.
  const em::EmElementSelectors<real_t>* elements = nullptr;
};

/// The selectors of a scene that has them, which is every scene in which something interacts.
template <typename real_t>
__host__ __device__ inline const em::EmElementSelectors<real_t>& element_selectors(const Scene<real_t>& s) {
  if (s.elements == nullptr) { em::element_selector_missing(); }
  return *s.elements;
}

/// Fraction of the residual range a lepton may travel in one step. This is Geant4's
/// dRoverRange; the full step function with its finalRange term lives in the stepper.
template <typename real_t> __host__ __device__ constexpr real_t kMaxStepFraction() {
  return real_t(0.2);
}

/// Guards against a pathological track looping forever on a boundary.
constexpr int kMaxStepsPerTrack = 10000;

}  // namespace g4gpu
