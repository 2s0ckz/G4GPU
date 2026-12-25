// P8's wiring layer: the decisions a stepper has to make that are not any one model's.
//
// Everything here is about the boundary between a Geant4 process and this transport, and every
// item is a decision that would otherwise be spread over four kernels:
//
//   * WHICH STAGE the run is comparing itself against (`HadronicStage`), and the one thing it
//     changes: whether a stopped negative hadron decays.
//   * WHAT A DISCRETE INTERACTION LENGTH IS in a transport that re-draws it every step rather
//     than carrying `theNumberOfInteractionLengthLeft` on the track (`decay_in_flight_length`,
//     and the note below about why that is the same distribution and not an approximation) -
//     and the ONE process for which it is not, `G4NeutronGeneralProcess`, whose count the
//     neutron carries since P22 (`NeutronGeneralOrder`, `neutron_general_length`).
//   * WHAT IS ABSENT, by name and counted (`HadronicRefusal`). Inelastic final states, the
//     stopping processes, anti-nucleus elastic. A refusal here is a hole in the answer with a
//     number attached, not a silent zero.
//
// It owns no physics. The models are P4's (`decay/`), P5's (`process.cuh`, `elastic/`), P7's
// (`capture/`) and P2's cross sections; this file is where a stepper asks them the right
// question in the right order.
//
// WHAT IS ACTUALLY ASKED TODAY IS ALL THREE OF THEM. That paragraph used to read "P4's decay,
// and nothing else", with the elastic and capture flags wired through to the kernels and neither
// reached - `step_neutral` handed a null cross-section table and `step_hadron` computing no
// hadronic interaction length - because in each case a piece of DATA was not on the device.
// P8b closed the first (the isotope abundances) and P8d the second (P2's five combined tables
// and the two per-process ones, `host/neutron_upload.cuh`), so every flag in `HadronicWiring`
// now changes an answer and the notes below say for which species.
#pragma once

#include <cmath>

#include "core/particle.cuh"
#include "core/units.cuh"
#include "data/level_data.cuh"
#include "physics/decay/decay.cuh"
#include "physics/hadronic/elastic_wiring.cuh"
#include "physics/hadronic/emextra_wiring.cuh"
#include "physics/hadronic/interaction_queue.cuh"
#include "physics/hadronic/neutron_wiring.cuh"

namespace g4gpu::had {

// =============================================================================================
// The stage
// =============================================================================================

/// Which Geant4 configuration this run is the like-for-like partner of.
///
/// A RUN-TIME SWITCH AND NOT A COMPILE-TIME ONE, deliberately: the same binary has to produce
/// both columns of the comparison table, so that a difference between them is a difference of
/// configuration and not of build. docs/RISK.md V45 is what a second binary costs.
///
/// The plan's staged method (docs/HADRONIC_PLAN.md section 4) is that Geant4 runs with exactly
/// the processes the port has, inactivated one at a time as the port gains them. Stage 1 is the
/// first such configuration and it is NOT the final physics: it inactivates the three at-rest
/// captures as well as the inelastic processes, because P12 is not written. In THAT
/// configuration Geant4's stopped pi-, K- and mu- decay - `G4Decay` is the only at-rest process
/// they have left - so the port's stage-1 mode decays them too.
///
/// In the final configuration they do not. `G4HadronStoppingProcess::AtRestGetPhysicalInteraction
/// Length` returns 0.0 (G4HadronStoppingProcess.cc:115), which is a pre-emption and not a
/// competitor: no sample of `-log(rand)*tau` can beat zero. So a stopped negative hadron is
/// captured, always, and the port refuses it by name - see `HadronicRefusal::kStoppedPiMinus`
/// and its neighbours. docs/RISK.md V38 is the entry about getting that wrong in the other
/// direction, and P4's `decay_at_rest_competitor` is the hook that made it impossible to forget
/// here.
/// AND FOR THE NEUTRON THE STAGE IS NOT A SUBSET, IT IS A DIFFERENT PROCESS LIST. P8d found
/// this where P8b and P8c had left it as "the inelastic partial is left out of the sum".
/// `EnableNeutronGeneralProcess` is set in `G4HadronInelasticQBBC`'s CONSTRUCTOR (not, as V53
/// and docs/PORTED.md 2.1.2 both say, in its `ConstructProcess`), and there is no UI command for
/// it anywhere in 11.1.1 - `G4HadronicParametersMessenger` builds exactly three commands, and
/// `enableNeutronGeneralProcess` is not one of them. So the only stage-1 reference that exists
/// is a Geant4 whose flag is turned off in C++ before `G4State_PreInit` ends, after which
/// `neutronInelastic` IS a process on the neutron's manager and `/process/inactivate` reaches
/// it. In that configuration the neutron has separate `hadElastic` and `nCapture` processes,
/// each with its own cross-section data store and its own interaction length, and a real
/// `G4NeutronKiller` carrying the 10 us cut - not one table with a term removed.
enum class HadronicStage : int {
  /// Geant4 with `*Inelastic`, `hBertiniCaptureAtRest`, `hFritiofCaptureAtRest` and
  /// `muMinusCaptureAtRest` inactivated. A stopped negative hadron decays on both sides. The
  /// NEUTRON's half of it is `EnableNeutronGeneralProcess(false)` plus
  /// `/process/inactivate neutronInelastic`, so its elastic and capture run as two competing
  /// processes on their own tables - which is what `step_neutral` does in this stage.
  kStage1 = 0,
  /// QBBC as it ships. A stopped negative hadron is captured, which this port does not have, so
  /// it is refused by name and its rest mass is lost from the answer; and the neutron's one
  /// interaction length comes from `G4NeutronGeneralProcess`'s combined table, whose inelastic
  /// sub-process is refused by name (`HadronicRefusal::kNeutronInelastic`) until P9-P11.
  kFinal = 1,
};

__host__ __device__ inline const char* hadronic_stage_name(HadronicStage s) {
  return (s == HadronicStage::kStage1)
             ? "stage1 (QBBC with *Inelastic and the three at-rest captures inactivated; the "
               "neutron with EnableNeutronGeneralProcess false and neutronInelastic off, i.e. "
               "hadElastic and nCapture as separate processes)"
             : "final (QBBC as it ships: G4NeutronGeneralProcess with its inelastic sub-process, "
               "and the at-rest captures - both wired since P15; what each still refuses is in "
               "the ledger below)";
}

/// The order in which `G4NeutronGeneralProcess` charges a step - P22, docs/RISK.md V230.
///
/// A RUN-TIME SWITCH BESIDE THE STAGE, for the stage's reason (docs/RISK.md V45): the column
/// against QBBC as it ships and the column against a Geant4 whose neutron has no general process
/// have to come out of one binary. It acts only where the general process does - the final
/// stage, on a neutron with the combined table uploaded; `kStage1`'s neutron has two
/// `G4HadronicProcess`es instead and neither setting reaches it.
///
/// THE LINE IT IS ABOUT, `G4NeutronGeneralProcess::PostStepGetPhysicalInteractionLength`
/// (11.1.1, G4NeutronGeneralProcess.cc:350; 11.5.0's is the same), after its time cut:
///
///     CurrentCrossSection(track);          // currentInteractionLength = 1/fLambda for the
///                                          // material the track is in NOW
///     if (theNumberOfInteractionLengthLeft < 0.0) {
///       theNumberOfInteractionLengthLeft = -G4Log( G4UniformRand() );
///     } else {
///       theNumberOfInteractionLengthLeft -= previousStepSize/currentInteractionLength;
///       theNumberOfInteractionLengthLeft = std::max(theNumberOfInteractionLengthLeft, 0.0);
///     }
///     return theNumberOfInteractionLengthLeft * currentInteractionLength;
///
/// The step being charged was taken in the PREVIOUS material, so a step that ended on a boundary
/// is charged at the NEXT material's mean free path. `G4HadronicProcess::PostStepGetPhysical
/// InteractionLength` (G4HadronicProcess.cc:268) charges it at the previous call's
/// `currentInteractionLength` - the length it was taken with - and only then sets
/// `currentInteractionLength = theMFP`. A neutron has no continuous process and nothing but the
/// geometry and its own interaction limits its step, so every step it survives ends on a
/// boundary, and in B1 every boundary changes material: V219 measured what that is worth, 41% of
/// a 100 MeV neutron's dose in the bone trapezoid.
enum class NeutronGeneralOrder : int {
  /// 11.1.1's, transcribed (`neutron_general_length`): the count is carried on the track
  /// (`TrackState::ngp_left`, with `ngp_prev_step` as `previousStepSize`), refreshed-then-
  /// charged as above, and cleared where Geant4 clears it. THE DEFAULT, because it is what the
  /// oracle is - ref/b1ngp with `B1NGP_PATCH=0` reads ref/B1build's exampleB1 to every digit.
  kGeant4_11_1_1 = 0,
  /// Each step charged at the mean free path it was TAKEN with, which is `G4HadronicProcess`'s
  /// order and ref/b1ngp's `B1NGP_PATCH=1`. The port gets it by drawing every length afresh:
  /// given that the count exceeded the step's share, what is left of an exponential is again
  /// an exponential at the same rate, so the redraw IS that order and not an approximation of
  /// it. It is `step_neutral` before P22 to the bit - the same expression, the same stream -
  /// and it is what to run against a Geant4 with the general process OFF (ref/b1neutron, whose
  /// three `G4HadronicProcess`es each charge at the taken length) or for an unbiased answer.
  kReordered = 1,
};

__host__ __device__ inline const char* neutron_general_order_name(NeutronGeneralOrder o) {
  return (o == NeutronGeneralOrder::kReordered)
             ? "reordered (each step charged at the mean free path it was taken with, as "
               "G4HadronicProcess charges it: every length drawn afresh, which is this port "
               "before P22; ref/b1ngp B1NGP_PATCH=1)"
             : "11.1.1 (G4NeutronGeneralProcess as it ships: the count carried on the track "
               "and a step that ended on a boundary charged at the NEXT material's mean free "
               "path; ref/b1ngp B1NGP_PATCH=0)";
}

/// The short form `G4GPU_NEUTRON_GP_ORDER` takes and the run report prints beside the name.
__host__ __device__ inline const char* neutron_general_order_key(NeutronGeneralOrder o) {
  return (o == NeutronGeneralOrder::kReordered) ? "reordered" : "11.1.1";
}

// =============================================================================================
// What is absent
// =============================================================================================

/// A hadronic process this transport reaches and cannot apply. One counter each, per run.
///
/// The list is the plan's Phase-3 packages seen from the wiring side, so every entry names the
/// package that closes it. A refusal is hit at the point the final state would have been
/// applied, which is after the cross section has already decided an interaction happens - so
/// the count is a number of interactions the answer is missing, not a number of chances.
enum class HadronicRefusal : int {
  /// A neutron's inelastic interaction that produced no final state. P15 wired the process;
  /// this counts what is still missing from it, whatever the cause.
  ///
  /// **THE TWO GROUPS IN THIS ENUM MUST NOT BE ADDED TOGETHER.** Since P15 the ledger answers
  /// two different questions and answers both about the same event:
  ///
  ///   * `kNeutronInelastic` and `kChargedHadronInelastic` say **how much is missing**, one
  ///     booking per lost interaction with the projectile's kinetic energy on it. Summing these
  ///     two gives the size of the inelastic hole in the answer.
  ///   * `kLightIonCascade`, `kFtfpRefused`, `kBertiniRefused`,
  ///     `kBinaryRefused`, `kNoInelasticModel`, `kInelasticSecondaryOverflow`,
  ///     `kInelasticQueueFull`, `kInteractionNoSlot` and `kInelasticReentryExhausted` say
  ///     **why**, and every one of them is booked on an event that is ALSO in the first group.
  ///
  /// Two groups rather than one deep enum because the questions have different consumers: a
  /// dose comparison wants the first and a package triage wants the second, and a single
  /// counter that tried to be both would have to be read with a key. The run's report prints
  /// them under separate headings for exactly that reason.
  ///
  /// P19 adds `kPhotoNuclear` and `kLeptoNuclear` to the first group and `kPhotoNuclearQgs`,
  /// `kLeptoNuclearFtf` and `kEmExtraRefused` to the second, at the END of the enum; the rule
  /// is the same, and so is the report.
  ///
  /// REACHED IN BOTH STAGES SINCE P15, and it used to be reached only in `kFinal`.
  /// `G4NeutronGeneralProcess::BuildPhysicsTable` sums elastic + inelastic + capture
  /// unconditionally, so in the final configuration the interaction length includes the
  /// inelastic term, `select()` can name it, and this counter says how often with what energy
  /// on it. The neutron is then killed with its kinetic energy deposited locally, which is the
  /// conservative disposal and is NOT what Geant4 does with it.
  ///
  /// In `kStage1` it stays at zero, and not by omitting a term from a sum: the stage-1
  /// reference is a Geant4 whose `EnableNeutronGeneralProcess` is false and whose
  /// `neutronInelastic` is then inactivated by name, so the neutron carries separate
  /// `hadElastic` and `nCapture` processes on their OWN data stores and there is no inelastic
  /// process to select. docs/RISK.md V53's addendum is why "left out of the total" was the
  /// wrong description of it.
  kNeutronInelastic = 0,
  /// A charged hadron's inelastic interaction that produced no final state - the "how much"
  /// counter of the other species, and the other half of the note above.
  ///
  /// REACHED SINCE P15. This used to read "absent from the cross section rather than present
  /// and refused - a charged hadron in this transport has NO hadronic process at all, so this
  /// counter is at zero". It has one now: `had::inelastic_xs_per_volume` is a fourth discrete
  /// competitor in `step_hadron` for p, pi+-, K+-, d, t, He3, alpha and GenericIon, and what is
  /// left is the interactions the models refuse. The antiproton is still structurally zero and
  /// is `kAntiNucleusInelastic` below, which says why.
  kChargedHadronInelastic,
  /// A stopped pi- or K-: `G4HadronicAbsorptionBertini`, P12. Reached only in the final stage.
  /// The particle's REST MASS is lost from the answer, which for a pi- is 139.6 MeV.
  kStoppedNegativeHadron,
  /// A stopped mu-: `G4MuonMinusCapture` and the bound-decay sampler inside it
  /// (`G4MuonMinusBoundDecay`), P12. Reached only in the final stage.
  kStoppedMuonMinus,
  /// A stopped antiproton: `G4HadronicAbsorptionFritiof`, P12. Reached only in the final stage,
  /// and worth 2 x 938 MeV of annihilation.
  kStoppedAntiProton,
  /// An antinucleus's elastic scattering: `G4ComponentAntiNuclNuclearXS` (refused by name in
  /// P2's `xs/refusal.cuh`) and `G4AntiNuclElastic` (not started in P5). The antiproton
  /// therefore had NO hadronic process at all in this transport until P23c.
  ///
  /// RETIRED BY P23c (docs/RISK.md V251-V252): both halves are ported and
  /// `elastic_channel(kAntiProton)` is `kAntiNucleus`. Nothing books it; the row stays because
  /// the enumeration is a storage format (append-only). The history below is what it was for.
  ///
  /// STRUCTURALLY ZERO, and it stays that way now that every other charged hadron has an
  /// elastic process. `had::elastic_channel(kAntiProton)` is `kAntiNucleusRefused` and
  /// `elastic_xs_per_volume` returns zero for it, so an antiproton draws no hadronic
  /// interaction length at all - the gap is in the CROSS SECTION and not in a final state that
  /// could not be applied, and this ledger counts interactions the answer is missing rather
  /// than steps that had no chance of one. Booking it per step would count chances. The size of
  /// the gap is not measurable from this port; it is the difference between Geant4's own two
  /// pbar columns, which `ref/b1hadron/` does not run because P1 transports no pbar primary in
  /// the stage-1 set.
  kAntiNucleusElastic,
  /// A decay whose channel P4 refused - `DecayStatus` other than kOK or kStable. The parent is
  /// killed with its energy deposited, which is what Geant4's DECAY101 path does, and the
  /// products are missing.
  kDecayChannel,
  /// A capture cascade that produced more secondaries than the final state can hold.
  ///
  /// A TRIPWIRE ON A MEASURED NUMBER, since P8d reached it. The capacity is 32
  /// (`had::kNeutronCaptureSecondaryCap`), which is what `tests/test_capture_device.cu` ran 448
  /// captures at and what P7's statistical oracle ran 20,000 per (target, energy) at. If this
  /// moves, a cascade got longer than anything either of those saw and the gammas past the
  /// thirty-second are missing from the answer.
  kCaptureOverflow,
  /// A capture secondary whose PDG code `core/particle.cuh` has no row for.
  ///
  /// Unreachable from a radiative capture, whose every secondary is a gamma, an
  /// internal-conversion electron or a nucleus - and counted rather than dropped so that a
  /// cascade which starts emitting something else is loud. The same shape as
  /// `kDecayChannel`'s unmapped-daughter arm and for the same reason.
  kCaptureSecondarySpecies,
  /// A capture the model could not complete: `CaptureRefusal::kUnphysicalTarget` (a target with
  /// Z > A, A < 1 or Z < 1, for which `G4NucleiProperties::GetNuclearMass` is zero) or
  /// `CheckResult` rejecting a hundred attempts in a row, where Geant4 raises its `had006`
  /// FatalException. Both are tripwires: `SampleZandA` draws from `data/isotope_abundance.hh`,
  /// whose isotopes are all physical, and the check's levels are (2%, 1 GeV) with BOTH required,
  /// so a capture releasing 2 to 9 MeV cannot fail it.
  ///
  /// `CaptureRefusal::kIsomerIonMass` is deliberately NOT booked here. It fires on 101 of the
  /// 600 points of P7's deterministic oracle and it is not a missing interaction: it says the
  /// residual's excitation went through `G4IonTable::GetIon`'s snapping, whose MASS this port
  /// reproduces to the last bit for all 568 residuals and whose run-dependent isomer DIGIT it
  /// does not carry. Booking it would fill this ledger with a fact about a PDG code.
  kCaptureRefused,
  /// An elastic final state with a secondary beyond the first.
  ///
  /// A TRIPWIRE, NOT AN EXPECTED COUNT. `G4HadronElasticProcess::PostStepDoIt` looks at
  /// `GetSecondary(0)` and drops the rest with `result->Clear()` (note 4 of
  /// `elastic/elastic_process.cuh`), and no elastic model in QBBC emits more than one - which
  /// is why `step_hadron` gives the final state a capacity of ONE, 56 bytes of kernel stack
  /// against the package default's 450. If this counter ever moves, a model started emitting
  /// something this transport is throwing away, and it says so instead of the stack quietly
  /// being too small.
  kElasticDropped,
  /// A `kGenericIon` track with no nuclide, or with one whose mass Geant4 gives as zero.
  ///
  /// Until P24 `data::nuclear_mass` carried two of `G4NucleiProperties::GetNuclearMass`'s four
  /// levels and returned zero past AME2012, and this counter booked 1 to 9 GenericIons per ion
  /// beam - projectile and target fragments off the AME edge (docs/RISK.md V217, V232). It
  /// carries all four now - the particle table, AME2012, the Moller-Nix theoretical table and
  /// `Z == A` / `Z == 0` / Weizsaecker's formula, exact against Geant4 over every
  /// 1 <= A <= 400 (docs/RISK.md V238) - so a real fragment always has its Geant4 mass, and what
  /// is left here is a track with no (Z, A) at all, or Z > A: a bug in whatever emitted it, or a
  /// primary ion past `G4RunManager::CheckSpecies`. Killed with its energy deposited locally, the
  /// conservative disposal for a particle whose mass is not known.
  kIonWithoutNuclide,
  /// A real nucleus whose delta-ray transfer window is open.
  ///
  /// ONE PER STEP, NOT ONE PER INTERACTION, which is the opposite of every other entry here and
  /// is why it says so. What is missing is the whole delta-ray channel of an ion, on every step
  /// of it, rather than one final state that could not be applied: `em::hadron_delta_xs` and
  /// `em::sample_hadron_delta` take a SPECIES and would compute G4GenericIon's placeholder
  /// (938.2723 MeV, charge 1) for an oxygen recoil, and the projectile form factor needs the
  /// mass NUMBER as well (`G4NistManager::GetA27`), so the channel is refused rather than
  /// sampled with the wrong particle.
  ///
  /// THE THRESHOLD IS ARITHMETIC, AND IT WAS WRONG BY A FACTOR OF A THOUSAND UNTIL V200. An ion's
  /// window is `tmax > cut` with `tmax = 2 m_e b2g2/(1 + 2 gamma m_e/M + (m_e/M)^2)`, so water's
  /// 350 keV electron cut needs `beta^2 gamma^2 > 0.342` - an ion above about **147 MeV per
  /// nucleon**. This said `> 342` and 17 GeV per nucleon, and on that reading claimed the counter
  /// sat at zero for everything this port could produce. It does not: since P9e's `Interact`, a
  /// 1 GeV/u alpha beam's projectile fragments are GenericIons well above the window, so this is a
  /// reachable, named hole - their delta rays are counted, per step, not sampled. `step_hadron`
  /// tests it with the ion's OWN definition, which is exact.
  kIonDeltaRay,

  // -------------------------------------------------------------------------------------------
  // P15's second group: WHY an inelastic interaction produced no final state. Every booking
  // here is on an event that is ALSO booked under `kNeutronInelastic` or
  // `kChargedHadronInelastic`, so the two groups are not summed - see the note on
  // `kNeutronInelastic`.
  // -------------------------------------------------------------------------------------------

  /// `G4BinaryLightIonReaction`'s CASCADE arm refused - `G4BinaryCascade::Propagate`, inside
  /// `Interact`, could not finish; `bic::BlirRefusal::cascade_ref` says which of its refusals.
  ///
  /// **UNTIL P9e THIS WAS THE WHOLE CASCADE ARM, AND THE LARGEST NAMED HOLE P15 HAD.** Every ion
  /// at or above 50 MeV per nucleon - the `(mom.t()-mom.mag())/pA < 50*MeV` test at
  /// G4BinaryLightIonReaction.cc:119 - was booked here, because `Interact` did not exist: 10,266
  /// of 11,223 queued interactions of an 840 MeV alpha beam (91.5%), and 914 of the 1,021
  /// refusals over `tests/test_inelastic_transport.cu`'s grid. It is kept as the NAME of what is
  /// left rather than retired, so that a ledger read across the two builds shows the rate
  /// falling instead of a line disappearing: the same grid books 49 here with `Interact` wired.
  /// The five ion processes came off the inactivation list of every like-for-like column with it
  /// (docs/RISK.md V192, V198).
  ///
  /// **AND UNTIL P20 IT WAS ONE BRANCH OF `Propagate`.** Every one of the 344 interactions of the
  /// 4 GeV alpha beam P18 left here, and of the 309 of the 840 MeV beam, was
  /// `FillVoidNucleusProducts` - the nucleus destroyed, which at a GeV per nucleon is percents of
  /// the reactions on carbon and, on hydrogen, where the ion is the nucleus, 11% of an alpha's and
  /// 66% of a deuteron's (docs/RISK.md V212, V215) - and P20 transcribed it (V213). What can still be booked here is `Propagate`'s own refusals, which the BY-NAME rows
  /// below say: a scheduled decay whose `Decay()` returns the null that branch dereferences, a
  /// caller-owned list at capacity, a species or an (A, Z) the cascade cannot carry.
  kLightIonCascade,
  // `kBinaryHydrogenTarget` - `G4BinaryCascade::Propagate1H1`, a nucleon or charged pion on a
  // HYDROGEN target - stood here from P15 to P18 and is RETIRED, not left as a dead name: P18
  // ported the arm (`bic/propagate_1h1.cuh`), and what it can still refuse - a resonance whose
  // `Decay()` returns the null `Propagate1H1` dereferences, a capacity - is `kBinaryRefused`.
  // It was 8.5% of a 1 GeV proton beam's interactions in water (docs/RISK.md V201).
  /// `ftf::entry::apply` came back `kRefused`, with a reason of its own that `entry::Report`
  /// carries. The FTFP-side refusals are P11's and are listed in docs/PORTED.md 2.1.11b.
  kFtfpRefused,
  /// `bert::apply_yourself` came back with an `InterfaceRefusal`, or with `no_interaction`.
  /// P10's, and listed in docs/PORTED.md 2.1.12 - `kFate`, K0S/K0L, hyper-nuclei.
  kBertiniRefused,
  /// `bic::apply_yourself` or `bic::blir_apply_yourself` refused for a reason that is not the
  /// cascade arm: an inapplicable species, a PreCompound projectile refusal, one of the capacity
  /// guards, or - since P18 - `Propagate1H1`'s own (`bic::H1Refusal`: a null `Decay()` Geant4
  /// dereferences, the scatterer's charge-balance FatalException). A TRIPWIRE - this wiring
  /// sends the Binary cascade only nucleons and charged pions and the light-ion reaction only
  /// ions, so a species refusal here means the model table and `inelastic_models` have drifted.
  ///
  /// The light-ion reaction's final-state capacity books here too, and between P20 and P24 it
  /// did: the destroyed-nucleus branch gives every nucleon of a destroyed target its own product,
  /// and 39 of 20,000 Fe56 on Fe56 at 1 GeV per nucleon (0.195%) overflowed
  /// `kBlirMaxSecondaries` = 128 (docs/RISK.md V213). It is 168 since P24, read off Geant4's own
  /// run of that campaign (at most 134), and none of the 980,000 ion events overflows
  /// (docs/RISK.md V235) - so this is a tripwire again, on every one of its causes.
  kBinaryRefused,
  /// `G4EnergyRangeManager::GetHadronicInteraction` found no model covering the energy, or more
  /// than two competing, or two fully nested. Geant4 prints its model table and returns
  /// nullptr, and `G4HadronicProcess::PostStepDoIt` then raises the `had005` FatalException; a
  /// kernel cannot throw, so it is carried out by name.
  ///
  /// A TRIPWIRE AT ZERO for every species this port transports, and the arithmetic is in
  /// `inelastic_models`: the three-model lists have no gap (BIC to 1.5 GeV, Bertini from 1) and
  /// no triple overlap (BIC ends at 1.5 and FTFP starts at 3), and the two-model lists cover
  /// [0, 100 TeV] between them. If it ever moves, a window was transcribed wrong.
  kNoInelasticModel,
  /// A final state with more secondaries than `kInteractionSecondaryCap` (256). A TRIPWIRE on a
  /// measured number: P10's campaign of 190,000 Bertini events and P11d's 36,000 ion events at
  /// a 512-track list both fit inside it, and P12b's 1,000,000 at-rest captures ran at exactly
  /// this capacity. If it moves, a model started emitting more than anything either campaign
  /// saw and the secondaries past the 256th are missing from the answer.
  kInelasticSecondaryOverflow,
  /// An inelastic secondary whose PDG code `core/particle.cuh` has no row for.
  ///
  /// NOT A TRIPWIRE and not expected to be zero: an inelastic model at a few GeV emits
  /// anti-nuclei, and until P23a hyperons and K0S/K0L, which have tracks now - so what is left
  /// here is the light anti-nuclei and anything else with no row (the anti-neutron and the b/c
  /// hadrons have rows of their own since P23a). This counter separates "the model produced
  /// something this transport cannot step" from
  /// "the model produced nothing", which the two `*Inelastic`
  /// counters above cannot distinguish.
  kInelasticSecondarySpecies,
  /// The `do { ApplyYourself } while(!CheckResult)` loop ran its 100 attempts out. Geant4
  /// raises the `had006` FatalException there; a kernel cannot throw.
  ///
  /// Note what is NOT in this port's `check_result`: the short-lived escape clause, which lets
  /// a resonance's dynamic mass sit within three PDG widths of its definition mass
  /// (G4HadronicProcess.cc:657). P5 refused it by name for want of a width table. All three
  /// models decay their strong resonances before returning, so no short-lived secondary should
  /// reach the test - and this counter is what says whether that is true.
  kInelasticReentryExhausted,
  /// The interaction queue was full when a stepper tried to enqueue. A TRIPWIRE, and the file
  /// header of `interaction_queue.cuh` has the proof that it cannot fire at the default
  /// capacity: one track queues at most one interaction per launch and a launch steps at most
  /// `pool` tracks. The track is killed with its kinetic energy deposited locally.
  kInelasticQueueFull,
  /// A thread of the interaction kernel found no workspace slot. A TRIPWIRE for the same
  /// reason: the engine launches `min(n_queued, n_slots)` threads per chunk and drains the
  /// queue in chunks, so a thread index past the last slot cannot occur. It is kept because the
  /// alternative to refusing is two threads sharing one 1.48 MB workspace, which is a data race
  /// whose symptom is a wrong shower (docs/RISK.md V145).
  kInteractionNoSlot,
  /// An antiproton's inelastic process. STRUCTURALLY ZERO, and for the same reason as
  /// `kAntiNucleusElastic`: `G4HadronicBuilder::BuildAntiLightIonsFTFP` gives it
  /// `G4CrossSectionInelastic(G4ComponentAntiNuclNuclearXS)`, the component P2 refuses by name,
  /// so an antiproton draws no inelastic interaction length at all. The gap is in the CROSS
  /// SECTION and not in a final state that could not be applied - the MODEL runs, as P12b's
  /// at-rest campaign shows - and booking it per step would count chances.
  /// RETIRED BY P23c: the component is ported and the six anti species interact in flight
  /// through FTFP (`inelastic_channel` answers `kAntiNucleus`). Nothing books it.
  kAntiNucleusInelastic,
  /// A stopped negative hadron's at-rest capture that produced no final state:
  /// `stopping::at_rest` came back with a `StoppingRefusal`. The chain's own reasons are
  /// P12's and are listed in docs/PORTED.md 2.1.13 - the anti-nucleus hand-over, the P6
  /// interface refusals and the handful of Bertini ones.
  ///
  /// It REPLACES `kStoppedNegativeHadron`, `kStoppedMuonMinus` and `kStoppedAntiProton` as the
  /// thing that is booked when the capture runs and fails; those three stay for the case P15
  /// did not change, which is a stage whose at-rest processes are inactivated on both sides.
  kAtRestRefused,

  /// WHERE, not why and not how much: the kinetic energy a refused in-flight interaction
  /// deposited INSIDE a scoring volume, which the conservative disposal puts there - the track is
  /// killed and its energy deposited on the spot. A SUBSET of the SIZE group's energy, booked a
  /// second time so the report can say how much of a scored dose the refusals' disposal put in
  /// the scorer; not to be added to anything.
  ///
  /// It exists because a dose cannot say it on its own. The B1 sweep's proton_1000 read about
  /// +14% against Geant4 while `Propagate1H1` - a nucleon on hydrogen, which is two atoms in
  /// three in water and still present in bone - was refused for one interaction in twelve, each
  /// carrying ~950 MeV, and Geant4 would have sent most of that energy onward with the leading
  /// nucleon and its pions. Whether the refusals' disposal was the whole of that excess is a
  /// question of how much of their energy landed in the trapezoid, and this is that number.
  /// docs/RISK.md V201; P18 ported the arm.
  kRefusedEnergyScored,

  // -------------------------------------------------------------------------------------------
  // P19: the photon's, electron's, positron's and muon's nuclear interactions. Two more SIZE
  // entries and three more WHY entries, in the same two groups and under the same rule: a WHY
  // booking is a second booking on an event that is also in a SIZE row, and the two are not
  // added. They are appended rather than slotted beside their P15 siblings so that no existing
  // entry changes its index - `tests/test_inelastic_transport.cu` and the sweep's saved ledgers
  // read these by position.
  // -------------------------------------------------------------------------------------------

  /// [SIZE] A photon's `photonNuclear` interaction that produced no final state. P19 wired the
  /// process; this counts what is still missing from it, with the photon's energy on it.
  kPhotoNuclear,
  /// [SIZE] An `electronNuclear`, `positronNuclear` or `muonNuclear` interaction that produced no
  /// final state, with the lepton's kinetic energy on it.
  kLeptoNuclear,
  /// WHY: `photonNuclear`'s range manager chose `G4TheoFSGenerator` with
  /// `G4QGSModel<G4GammaParticipants>` - the photon's high-energy generator, 3 GeV to 100 TeV,
  /// which is QGS and not FTF and is not ported (docs/RISK.md V169).
  ///
  /// STRUCTURALLY ZERO IN QBBC AS IT SHIPS, and that is P19's finding rather than a rate:
  /// inside `G4GammaGeneralProcess` photonNuclear is never selected above 100 MeV (table 14 is
  /// table 13 when QBBC builds no gamma-to-muon conversion - `emextra_wiring.cuh`'s header), so
  /// no photon reaches the 3 GeV arm. It fires only with the general process off, which is a
  /// study configuration (`GammaGeneralProcess::kOff`).
  kPhotoNuclearQgs,
  /// WHY: an equivalent photon of 10 GeV or more, which `G4ElectroVDNuclearModel` and
  /// `G4MuonVDNuclearModel` convert to a pi0 and hand to their OWN `G4FTFModel` - refused by name
  /// in P13's `lepton_hadronic_vertex` (`used_ftf`), unreachable below a 10 GeV lepton.
  kLeptoNuclearFtf,
  /// WHY: a photo- or lepto-nuclear model refused for any other reason P13 names - Bertini's own
  /// refusal inside the photon arm or a lepton model's gamma chain, PreCompound's inside
  /// `G4LowEGammaNuclearModel`, the equivalent-photon sampler, a capacity, a hyper-nuclear
  /// target or no model in range. `emextra::EmExtraRefusal` says which; the report counts the
  /// class, and `tests/test_emextra_wiring.cu` section 6 prints the breakdown per case.
  kEmExtraRefused,

  // -------------------------------------------------------------------------------------------
  // P20: WHICH of the Binary cascade's own refusals it was, by the name `bic::CascadeRefusal`
  // gives it. `kLightIonCascade` says that `G4BinaryCascade::Propagate` refused inside
  // `G4BinaryLightIonReaction::Interact`, and `kBinaryRefused` that the nucleon arm refused; what
  // neither says is WHICH of the cascade's refusals it was, and that is the number a package
  // closing one of them has to start from. These rows are what P20's measurement of the B1
  // sweep's alpha beams reads (docs/RISK.md V212).
  //
  // A THIRD booking, and the rule is the one above one level down: every entry here is on an
  // event that is already in a SIZE row and in `kLightIonCascade` or `kBinaryRefused`, so they
  // are read and never added. A refusal that carries two names books both, so these can sum to
  // more than the WHY row they break down.
  // -------------------------------------------------------------------------------------------

  /// BY NAME: inside `G4BinaryCascade::FillVoidNucleusProducts`, a scheduled decay whose
  /// `G4KineticTrack::Decay()` returns 0 - Geant4 dereferences it, so there is no answer to port
  /// (`CascadeRefusal::void_decay_null`).
  ///
  /// This row was `kCascadeVoidNucleus` - the whole branch, refused - in the commit that measured
  /// the B1 sweep's alpha beams with it (docs/RISK.md V212). P20 transcribed the branch after
  /// that, so what can still be booked at this position is the one thing the branch itself
  /// cannot answer.
  kCascadeVoidDecayNull,
  /// BY NAME: one of the cascade's caller-owned lists was full (`CascadeRefusal::capacity`).
  kCascadeCapacity,
  /// BY NAME: a species the decay engine or a channel's final state does not carry
  /// (`CascadeRefusal::unknown_species`).
  kCascadeUnknownSpecies,
  /// BY NAME: an (A, Z) Geant4 throws on, a hyper-nucleus, or `DeExcite`'s A <= 1 exception
  /// (`CascadeRefusal::invalid_nucleus`).
  kCascadeInvalidNucleus,
  /// BY NAME: a secondary in the `undefined` state - the late-particle arm only a high-energy
  /// generator reaches (`CascadeRefusal::high_energy_primary`). A tripwire: QBBC's cascade is
  /// standalone.
  kCascadeHighEnergyPrimary,
  /// P23a, BY NAME: a charm or bottom hadron made by a model or a decay - QBBC's FTFP makes them
  /// under `EnableBCParticles` (`G4LundStringFragmentation.cc:69-71`; 30 in 640,000 events of
  /// P23b's campaign, docs/RISK.md V226) and their decay tables are written (V229), but they
  /// have no `ParticleType` and therefore no track. Counted here INSTEAD of
  /// `kInelasticSecondarySpecies` / `kDecayChannel`, so the one hole P23a leaves open among the
  /// species QBBC transports is booked under its own name (`is_bc_hadron_pdg`), with the
  /// secondary's kinetic energy.
  kBcHadronSecondary,
  /// P23a: a stopped anti-hyperon (anti_lambda, anti_sigma+, anti_sigma0, anti_xi0 - the four
  /// `G4StoppingPhysics` gives `G4HadronicAbsorptionFritiof`) whose capture was not run: the
  /// at-rest processes switched off, or the queue full. Its rest mass plus a nucleon's is lost.
  kStoppedAntiHyperon,
  /// P23a, BY NAME: an anti-neutron made by a decay or a model. Three anti-hyperons decay to one
  /// (anti_lambda -> anti_n pi0, and through it anti_sigma0 and anti_xi0) and FTFP makes them
  /// directly; it has no `ParticleType` because its transport - and its own decay table,
  /// G4NeutronBetaDecayChannel - is the anti-light-ion package's (P23c, docs/RISK.md V229).
  /// Booked with its KINETIC energy; its rest mass is the 939.565 MeV `kDecayChannel` used to
  /// lose silently inside a "channel P4 refused".
  kAntiNeutronSecondary,
  /// P52, BY NAME: a tau. In a run only a charm or bottom hadron decays to one, and those are refused before.
  kTauSecondary,
  /// P52, BY NAME: a hypernucleus or an anti-hypernucleus, one that carries a lambda (docs/RISK.md V1058).
  kHypernucleusSecondary,

  kNumHadronicRefusals,
};

__host__ __device__ inline const char* hadronic_refusal_name(HadronicRefusal r) {
  switch (r) {
    case HadronicRefusal::kNeutronInelastic:
      return "a neutron's inelastic interaction with no final state [SIZE - do not add to the "
             "WHY group]";
    case HadronicRefusal::kChargedHadronInelastic:
      return "a charged hadron's inelastic interaction with no final state [SIZE - do not add "
             "to the WHY group]";
    case HadronicRefusal::kStoppedNegativeHadron:
      return "stopped pi-/K-/sigma-/xi-/omega- capture (G4HadronicAbsorptionBertini; P12) - its "
             "rest mass is lost from the answer";
    case HadronicRefusal::kStoppedMuonMinus:
      return "stopped mu- capture and bound decay (G4MuonMinusCapture / "
             "G4MuonMinusBoundDecay; P12)";
    case HadronicRefusal::kStoppedAntiProton:
      return "stopped antiproton/anti-neutron/anti-nucleus annihilation "
             "(G4HadronicAbsorptionFritiof) not run";
    case HadronicRefusal::kAntiNucleusElastic:
      return "antinucleus elastic (retired by P23c: the component and G4AntiNuclElastic are "
             "ported; structurally zero)";
    case HadronicRefusal::kDecayChannel:
      return "a decay channel P4 refused (see DecayStatus)";
    case HadronicRefusal::kCaptureOverflow:
      return "a capture cascade longer than the final state can hold (capacity 32)";
    case HadronicRefusal::kCaptureSecondarySpecies:
      return "a capture secondary whose PDG code core/particle.cuh has no row for";
    case HadronicRefusal::kCaptureRefused:
      return "a capture G4NeutronRadCapture could not complete - an unphysical target, or "
             "CheckResult rejecting 100 attempts (G4Exception had006)";
    case HadronicRefusal::kElasticDropped:
      return "an elastic final state with more than one secondary - G4HadronElasticProcess "
             "keeps only GetSecondary(0)";
    case HadronicRefusal::kIonWithoutNuclide:
      return "a GenericIon track with no (Z, A), or one Geant4 gives no mass (Z > A) - killed "
             "with its energy deposited";
    case HadronicRefusal::kIonDeltaRay:
      return "an ion's delta ray without a known ground state (retired by V985: Geant4's default, "
             "spin 0; structurally zero)";
    case HadronicRefusal::kLightIonCascade:
      return "WHY: G4BinaryLightIonReaction's cascade arm - G4BinaryCascade::Propagate "
             "refused inside Interact (since P20: a null Decay(), a capacity, a species or an "
             "(A,Z) it cannot carry - the BY NAME rows say which)";
    case HadronicRefusal::kFtfpRefused:
      return "WHY: ftf::entry::apply refused by name (P11; see its Report)";
    case HadronicRefusal::kBertiniRefused:
      return "WHY: bert::apply_yourself refused by name (P10)";
    case HadronicRefusal::kBinaryRefused:
      return "WHY: the Binary cascade or the light-ion reaction refused for a reason that is "
             "not the cascade arm - a tripwire on the model table, a final state past its "
             "capacity (since P20, 0.2% of Fe56 on Fe56 at 1 GeV/n), or Propagate1H1's null "
             "Decay()";
    case HadronicRefusal::kNoInelasticModel:
      return "WHY: G4EnergyRangeManager found no model in range (G4Exception had005) - a "
             "tripwire on the transcribed windows";
    case HadronicRefusal::kInelasticSecondaryOverflow:
      return "WHY: an inelastic final state with more than 256 secondaries";
    case HadronicRefusal::kInelasticSecondarySpecies:
      return "an inelastic secondary whose PDG code core/particle.cuh has no row for - "
             "light anti-nuclei and the like; NOT expected to be zero";
    case HadronicRefusal::kInelasticReentryExhausted:
      return "WHY: ApplyYourself/CheckResult ran 100 attempts out (G4Exception had006)";
    case HadronicRefusal::kInelasticQueueFull:
      return "WHY: the interaction queue was full - a tripwire; the track is killed with its "
             "energy deposited locally";
    case HadronicRefusal::kInteractionNoSlot:
      return "WHY: no workspace slot for this interaction thread - a tripwire under the "
             "chunked drain";
    case HadronicRefusal::kAntiNucleusInelastic:
      return "antiproton inelastic (G4ComponentAntiNuclNuclearXS refused by P2) - "
             "structurally zero";
    case HadronicRefusal::kAtRestRefused:
      return "a stopped negative hadron's at-rest capture with no final state "
             "(stopping::at_rest; P12's own refusals)";
    case HadronicRefusal::kRefusedEnergyScored:
      return "WHERE: of the refused in-flight interactions above, the kinetic energy deposited "
             "INSIDE a scoring volume by the disposal - part of the scored dose; do not add";
    case HadronicRefusal::kPhotoNuclear:
      return "a photon's photonNuclear interaction with no final state [SIZE - do not add to "
             "the WHY group]";
    case HadronicRefusal::kLeptoNuclear:
      return "an e-/e+/mu electronNuclear, positronNuclear or muonNuclear interaction with no "
             "final state [SIZE - do not add to the WHY group]";
    case HadronicRefusal::kPhotoNuclearQgs:
      return "WHY: photonNuclear chose G4QGSModel<G4GammaParticipants> above 3 GeV (P13) - "
             "zero with the gamma general process on (QBBC), see RISK V207";
    case HadronicRefusal::kLeptoNuclearFtf:
      return "WHY: a lepto-nuclear equivalent photon of 10 GeV or more went to the VD model's "
             "FTF arm as a pi0 - refused by name (P13)";
    case HadronicRefusal::kEmExtraRefused:
      return "WHY: a photo- or lepto-nuclear model refused by name for another reason (P13's "
             "EmExtraRefusal: a Bertini/PreCompound/sampler refusal, a capacity, a hypernucleus)";
    case HadronicRefusal::kCascadeVoidDecayNull:
      return "BY NAME, of the two cascade WHY rows: inside FillVoidNucleusProducts, a scheduled "
             "decay whose Decay() returns null, which Geant4 dereferences";
    case HadronicRefusal::kCascadeCapacity:
      return "BY NAME, of the two cascade WHY rows: a Binary-cascade list at capacity";
    case HadronicRefusal::kCascadeUnknownSpecies:
      return "BY NAME, of the two cascade WHY rows: a species the cascade's decay engine or a "
             "channel does not carry";
    case HadronicRefusal::kCascadeInvalidNucleus:
      return "BY NAME, of the two cascade WHY rows: an (A, Z) Geant4 throws on, or a "
             "hyper-nucleus";
    case HadronicRefusal::kCascadeHighEnergyPrimary:
      return "BY NAME, of the two cascade WHY rows: the late-particle arm of a high-energy "
             "generator - a tripwire";
    case HadronicRefusal::kBcHadronSecondary:
      return "BY NAME: a charm or bottom hadron made by FTFP or a decay - no ParticleType, so no "
             "track (P23a leaves them refused; their decay tables are P23b's)";
    case HadronicRefusal::kStoppedAntiHyperon:
      return "stopped anti_lambda/anti_sigma+/anti_sigma0/anti_xi0 annihilation "
             "(G4HadronicAbsorptionFritiof) not run - rest mass plus a nucleon's";
    case HadronicRefusal::kAntiNeutronSecondary:
      return "BY NAME: an anti-neutron from a decay or a model - no ParticleType (P23c's), "
             "booked with its kinetic energy";
    case HadronicRefusal::kTauSecondary:
      return "BY NAME: a tau from a decay or a model - no ParticleType, booked with its kinetic energy";
    case HadronicRefusal::kHypernucleusSecondary:
      return "BY NAME: a hypernucleus or an anti-hypernucleus from a decay or a model - no ParticleType, "
             "booked with its kinetic energy";
    case HadronicRefusal::kNumHadronicRefusals: break;
  }
  return "unknown";
}

/// Where a kernel books a refusal, and the energy it cost.
///
/// TWO NUMBERS PER REFUSAL, and the second is the point. P1's `refused_by_type` counts
/// PARTICLES this port cannot transport, which answers "how many" and not "how much" - and for
/// a hadronic hole the second question is the one a dose comparison needs. A stopped pi- refused
/// here is 139.6 MeV of rest mass that Geant4 puts into a nucleus and this transport puts
/// nowhere; an elastic recoil refused for being a carbon ion is a few hundred keV. Counting
/// only the events would leave the size of the gap to be inferred from a dose that disagrees,
/// which is the failure mode this project keeps writing up.
///
/// Null pointers disable the books; the run then still reports what it does keep.
struct HadronicRefusalBooks {
  int* count = nullptr;      ///< kNumHadronicRefusals ints
  double* energy = nullptr;  ///< kNumHadronicRefusals doubles, MeV
};

/// Books one refusal. `energy` is what the answer is missing because of it: for a stopping
/// process the total energy the particle would have released, for an absent final state the
/// projectile's kinetic energy.
/// `__host__ __device__` since P8b, so that `step_hadron` can be run on the host and compared
/// against the device bit for bit (`tests/test_step_hadron.cu`). A host caller is
/// single-threaded, so the host arm is a plain increment and not a serialised atomic.
template <typename real_t>
__host__ __device__ inline void book_refusal(const HadronicRefusalBooks& books,
                                             HadronicRefusal r, real_t energy) {
  const int i = static_cast<int>(r);
#ifdef __CUDA_ARCH__
  if (books.count != nullptr) { atomicAdd(&books.count[i], 1); }
  if (books.energy != nullptr) { atomicAdd(&books.energy[i], static_cast<double>(energy)); }
#else
  if (books.count != nullptr) { books.count[i] += 1; }
  if (books.energy != nullptr) { books.energy[i] += static_cast<double>(energy); }
#endif
}

// =============================================================================================
// What a stepping kernel is handed
// =============================================================================================

/// ROOM IS ASKED FOR WHEN IT IS KNOWN HOW MUCH (docs/RISK.md V1191, V1015). The products of a reaction are counted only once it is made, and
/// no limit below `kInteractionSecondaryCap` is proven; with that many places held for each, a round had 251 reactions at the most. So a reaction
/// that is made, and has written nothing yet, adds its products and one more, for a projectile that goes on, to `*claimed`. Past `capacity`
/// it takes them back, writes back[(*n_back)++] = its index among the items the round was given, and leaves NO trace: no product, no deposit, no book,
/// no hook. It will be the same reaction again, from its own key. One that has its places adds one to `*made`.
/// The first to ask always gets them while `kInteractionSecondaryCap` and one are free, so every round makes one at least.
struct RoomClaim {
  int* claimed = nullptr;  ///< null: nobody asks, as in the two-copy loop and for the captain
  int capacity = 0;
  int* made = nullptr;
  int* n_back = nullptr;
  int* back = nullptr;     ///< as long as the round
};
/// `products` may be more than become tracks: the count of what the model made is known, the rest is not yet. One place more for a projectile that goes on.
/// A claim that is taken back can make a neighbour's fail that would have fitted. It costs a repetition and no digit.
__host__ __device__ inline bool claim_room(const RoomClaim& r, int products, int item) {
  if (r.claimed == nullptr) { return true; }
  const int need = products + 1;
#ifdef __CUDA_ARCH__
  if (atomicAdd(r.claimed, need) + need <= r.capacity) {
    atomicAdd(r.made, 1);
    return true;
  }
  atomicAdd(r.claimed, -need);
  r.back[atomicAdd(r.n_back, 1)] = item;
#else
  if (*r.claimed + need <= r.capacity) {
    *r.claimed += need;
    ++*r.made;
    return true;
  }
  r.back[(*r.n_back)++] = item;
#endif
  return false;
}

/// Everything the hadronic half of a step needs that is not in the Scene.
///
/// A KERNEL ARGUMENT AND NOT A FIELD ON `Scene`, for the reason P1 gave when it passed the
/// neutron's cross-section table the same way: it keeps the one call site that can turn hadronic
/// physics on visible in `transport_run_impl.cuh` rather than buried in a struct every stepper
/// already has. `physics/scene.cuh` also belongs to no Phase-2 package.
///
/// The three flags are the `/process/inactivate` equivalents for what P8 adds, and they exist
/// for the same reason `ProcessFlags` does: a study switch, not a physics choice. All on is the
/// configuration the like-for-like table is measured in.
template <typename real_t>
struct HadronicWiring {
  RoomClaim room{};
  HadronicStage stage = HadronicStage::kStage1;
  /// P22: how `G4NeutronGeneralProcess` charges a step. Read by `step_neutral` in the final
  /// stage only; see `NeutronGeneralOrder`.
  NeutronGeneralOrder neutron_order = NeutronGeneralOrder::kGeant4_11_1_1;
  /// `G4DecayPhysics`. Off means every unstable species is transported to a stop and stays
  /// stopped, which is what this port did before P8. THE ONLY ONE OF THE THREE THAT CHANGES AN
  /// ANSWER TODAY.
  bool decay = true;
  /// `hadElastic`: the elastic sub-process of the neutron general process, and - when a charged
  /// hadron gets one - `hadElastic` on its own process manager.
  ///
  /// READ IN TWO PLACES NOW: `step_neutral`'s cross-section gate, and `step_hadron`'s elastic
  /// interaction length. P8b closed the gap P8 named here - the isotope abundances
  /// `SampleZandA` draws a target from are in `data/isotope_abundance.hh` - so a charged hadron
  /// in this transport has a real hadronic process. Which (cross section, model) pair per
  /// species is `had::elastic_channel`, transcribed from
  /// `G4HadronElasticPhysics::ConstructProcess` in `elastic_wiring.cuh`.
  bool hadron_elastic = true;
  /// The device tables `hadElastic` reads: the two BGG per-Z tables and
  /// G4ElasticHadrNucleusHE's per-(pion, Z) G4ElasticData. Null in a run with no charged
  /// hadron, which costs nothing and behaves exactly as a species with no elastic process
  /// does. `host/hadronic_upload.cuh` fills them.
  ElasticTables<real_t> elastic{};
  /// `nCapture` - the capture sub-process of the neutron general process, or in `kStage1` a
  /// process of its own on the neutron's manager.
  ///
  /// REACHED SINCE P8d. P7's model is written and tested (`tests/test_capture.cu`), P8b put the
  /// level scheme it walks on the device (`tests/test_capture_device.cu`, `level_data` below),
  /// and P8d supplies the cross section (`neutron.capture`) and the branch in `step_neutral`.
  /// Off means a neutron draws no capture interaction length at all, which is
  /// `/process/inactivate nCapture` in the stage-1 configuration and has no Geant4 equivalent
  /// in the final one (V53: the sub-processes cannot be inactivated one at a time).
  bool neutron_capture = true;
  /// The neutron's two per-process cross sections, `G4NeutronElasticXS` and
  /// `G4NeutronCaptureXS`, on the device. Null in a run whose `G4PARTICLEXSDATA` could not be
  /// resolved, which is the same "no process" state a species with no elastic channel is in.
  /// `host/neutron_upload.cuh` fills them; `physics/hadronic/neutron_wiring.cuh` says which
  /// stage reads them for what.
  NeutronSubTables<real_t> neutron{};
  /// P3's PhotonEvaporation5.7 level scheme, or a null view.
  ///
  /// The second of the two tables P8 named as blocking the neutron: 174,411 levels and 268,190
  /// transitions, 9.52 MB on the device, which `G4PhotonEvaporation::BreakUpChain` walks inside
  /// a capture. `host/level_upload.cuh` fills it. It was off by default while nothing read it;
  /// `TransportEngine::SetNuclearLevelData` defaults to ON since P8d, because the consumer
  /// exists now and Geant4's own answer is unconditional
  /// (`G4ExcitationHandler::SetParameters` calls `UploadNuclearLevelData(Zmax+1)` at
  /// initialisation whether a neutron arrives or not). A null view is what a capture cascade
  /// with no levels to walk sees, and `neutron_capture_apply` then reports the model's own
  /// refusal rather than inventing a gamma.
  data::LevelTable level_data{};
  /// `*Inelastic` for every species QBBC gives one: `protonInelastic`, `pi+-Inelastic`,
  /// `kaon+-Inelastic`, `dInelastic`, `tInelastic`, `He3Inelastic`, `alphaInelastic`,
  /// `ionInelastic`, and the inelastic sub-process of `G4NeutronGeneralProcess`.
  ///
  /// Off means those species draw no inelastic interaction length at all, which is the state
  /// every one of them was in before P15 and is what the `/process/inactivate <x>Inelastic`
  /// column of `tools/b1_sweep.ps1` compares against. It does NOT switch off the at-rest
  /// captures - `hadron_at_rest` is that - because Geant4 has separate UI names for them and
  /// the like-for-like columns need the same separation.
  bool hadron_inelastic = true;
  /// The five ion UI names alone - `dInelastic`, `tInelastic`, `He3Inelastic`, `alphaInelastic`
  /// and `ionInelastic`, which `had::is_ion_inelastic_species` selects. AND-ed with
  /// `hadron_inelastic`, so off here leaves p, n, pi and K untouched.
  ///
  /// IT EXISTS BECAUSE THE LIKE-FOR-LIKE COLUMN CANNOT BE BUILT WITHOUT IT. P9e's
  /// `G4BinaryLightIonReaction::Interact` is not wired, so 91.5% of an 840 MeV alpha's
  /// interactions are refused - measured, 10,266 of 11,223 queued in 20,000 events - and the
  /// refusal disposes of the ion by killing it with its kinetic energy deposited AT THE POINT
  /// OF THE REFUSAL: 6.03e6 MeV, 36% of that beam's energy, dumped in the water upstream of
  /// B1's scoring trapezoid. A Geant4 run with `alphaInelastic` inactivated carries every alpha
  /// to full range instead, and the two columns then differ by -39.27% (-201.8 sigma) for a
  /// reason that is the refusal's disposal and not the physics. Off on both sides WAS the only
  /// honest comparison until P9e landed. docs/RISK.md V192.
  ///
  /// SINCE P9e IT IS A STUDY KNOB AND NOTHING SETS IT. `Interact` is wired, the five come off
  /// the Geant4 side's inactivation list, and the default - on - is the like-for-like
  /// configuration. What it is still good for is the question it was built to answer: what the
  /// ion inelastic process is worth to a beam, on the port side, one binary run both ways.
  bool ion_inelastic = true;
  /// `G4HadronStoppingProcess` for a stopped mu-, pi-, K-, Sigma-, Xi-, Omega-, pbar or nbar:
  /// `hBertiniCaptureAtRest`, `hFritiofCaptureAtRest` and `muMinusCaptureAtRest`, which are
  /// three UI names on the Geant4 side and one switch here because they are one process class.
  ///
  /// Off is `HadronicStage::kStage1`'s configuration, where all three are inactivated and a
  /// stopped negative hadron decays on both sides instead.
  bool hadron_at_rest = true;
  /// The five `G4ParticleInelasticXS` data sets and `G4BGGPionInelasticXS`, on the device.
  /// Null in a run whose `G4PARTICLEXSDATA` could not be resolved, which behaves exactly as a
  /// species with no inelastic process does. `host/hadronic_upload.cuh` fills them; the
  /// neutron's own `G4NeutronInelasticXS` travels in `neutron.inelastic` instead, because all
  /// three of its data sets have to come from the one load that built the combined table.
  InelasticTables<real_t> inelastic{};
  /// Where a stepper records an interaction it is not going to run itself. See
  /// `interaction_queue.cuh`: the models are too large for a stepping kernel (docs/RISK.md
  /// V188), so the stepper does the whole step except the model call and the interaction
  /// kernel does the rest.
  InteractionQueue<real_t> queue{};
  HadronicRefusalBooks books{};

  // ---- P19: `G4EmExtraPhysics`' four processes. See `emextra_wiring.cuh`.
  //
  // Three switches because Geant4 has three sets of UI names - `photonNuclear`,
  // `electronNuclear`/`positronNuclear` and `muonNuclear` - and a like-for-like column has to be
  // able to hold each off on this side exactly as it holds it off on that one. All on is QBBC.
  /// `photonNuclear`. It CANNOT be inactivated on the Geant4 side with the gamma general
  /// process on (a sub-process has no process-manager entry for `/process/inactivate` to find),
  /// which is why the sweep's photon column switched the general process off until P19.
  bool photon_nuclear = true;
  /// `electronNuclear` and `positronNuclear`: one data set, one model object, two process names.
  bool electro_nuclear = true;
  /// `muonNuclear`, one process object registered on both muons.
  bool muon_nuclear = true;
  /// `/process/em/UseGeneralProcess`. ON is QBBC as it ships - `photonNuclear` a sub-process of
  /// `G4GammaGeneralProcess`, reachable only between 2 m_e and 100 MeV (docs/RISK.md V207);
  /// OFF makes it an ordinary competitor at every energy, which is the study configuration in
  /// which Bertini's photon arm and the QGS refusal are reachable at all.
  GammaGeneralProcess gamma_general = GammaGeneralProcess::kOn;
  /// P13's cross-section tables and the muon model's sampling table, on the device.
  /// `host/hadronic_upload.cuh`'s `upload_emextra_tables` fills them.
  EmExtraTables<real_t> emextra{};
  /// The queue the four processes' interactions go through - SEPARATE from `queue`, and the
  /// reason is the gamma gate's clock rather than tidiness. P15's queue is drained by a host
  /// loop that reads its cursor back, a full device synchronisation, gated on a hadron being
  /// alive; B1's photon gate paid 66% of its event loop when that drain ran unconditionally
  /// (`BeamOn`'s own comment). A photon run can queue a photo-nuclear interaction on any
  /// iteration, so this queue is drained by kernels that read their own cursor on the device
  /// and exit at once when it is zero - `run_emextra_drain` in `host/transport_run_impl.cuh` -
  /// and its bound is the EM rows' throttle (four slots a stepped track), not the hadron rows'.
  InteractionQueue<real_t> emx_queue{};
  /// `kNumEmxStats` counters (`emextra_wiring.cuh`'s `EmxStat`), or null. Read back once, at the
  /// end of the run, for the report - never per iteration.
  unsigned long long* emx_stats = nullptr;
};

// =============================================================================================
// The at-rest question
// =============================================================================================

/// Does a stopped particle of this species decay, in this stage?
///
/// pi+, K+, mu+ and pi0 always: they are Coulomb-repelled from every nucleus, have no at-rest
/// process but `G4Decay`, and QBBC gives them none either (`ref/oracle/decay_atrest.csv`).
///
/// pi-, K-, mu- only in stage 1, where Geant4's own at-rest capture is inactivated. In the final
/// stage the answer is no and the caller must book
/// `kStoppedNegativeHadron`/`kStoppedMuonMinus` instead - which is what
/// `stopped_negative_refusal` is for, so that "does it decay" and "what do I do when it does
/// not" cannot drift apart.
///
/// The antiproton decays in NEITHER stage: it is stable, so `G4Decay::IsApplicable` is false for
/// it, and its at-rest process is `G4HadronicAbsorptionFritiof`. A stopped antiproton is always
/// a refusal.
/// The TRITON is why this asks about `stable` as well as about `IsApplicable`. Geant4 gives it
/// `G4Decay` - `IsApplicable` reads the lifetime and 17.774 years is non-negative - and
/// `ref/oracle/decay_atrest.csv` shows the process on its at-rest vector offering
/// 6.4e32 ns. `DecayIt` then returns an untouched particle change, because `GetPDGStable()` is
/// true. So the at-rest branch would be entered and would do nothing; entering it here would
/// draw a uniform for a decay that cannot happen, which moves the triton's random stream for
/// no physics. Asked in the order P4's file asks it: applicable first, stable second.
__host__ __device__ inline bool decay_at_rest_allowed(ParticleType t, HadronicStage stage) {
  const int pdg = pdg_code(t);
  if (!decay::decay_is_applicable(pdg) || decay::particle_is_stable(pdg)) { return false; }
  const decay::AtRestCompetitor c = decay::decay_at_rest_competitor(pdg);
  if (c == decay::AtRestCompetitor::kNone) { return true; }
  return stage == HadronicStage::kStage1;
}

/// The refusal a stopped particle earns when `decay_at_rest_allowed` says no because a stopping
/// process would have run. `kNumHadronicRefusals` when there is nothing to refuse - a stable
/// species with no at-rest process at all, which is every species but the four below.
__host__ __device__ inline HadronicRefusal stopped_refusal(ParticleType t) {
  switch (t) {
    case ParticleType::kPionMinus:
    case ParticleType::kKaonMinus:
    // P23a: the three hyperons `G4StoppingPhysics` gives `G4HadronicAbsorptionBertini`.
    case ParticleType::kSigmaMinus:
    case ParticleType::kXiMinus:
    case ParticleType::kOmegaMinus:
      return HadronicRefusal::kStoppedNegativeHadron;
    case ParticleType::kMuonMinus:
      return HadronicRefusal::kStoppedMuonMinus;
    case ParticleType::kAntiProton:
    // P23c: the anti-neutron and the four anti-nuclei, which `G4StoppingPhysics` gives the same
    // `G4HadronicAbsorptionFritiof` (the anti-nuclei through its `GetBaryonNumber() < -1` arm).
    case ParticleType::kAntiNeutron:
    case ParticleType::kAntiDeuteron:
    case ParticleType::kAntiTriton:
    case ParticleType::kAntiHe3:
    case ParticleType::kAntiAlpha:
      return HadronicRefusal::kStoppedAntiProton;
    // P23a: the four anti-hyperons it gives `G4HadronicAbsorptionFritiof`.
    case ParticleType::kAntiLambda:
    case ParticleType::kAntiSigmaPlus:
    case ParticleType::kAntiSigmaZero:
    case ParticleType::kAntiXiZero:
      return HadronicRefusal::kStoppedAntiHyperon;
    default:
      return HadronicRefusal::kNumHadronicRefusals;
  }
}

/// Whether a species that has stopped takes a step at rest: G4VEnergyLossProcess asks its process manager for at-rest processes and
/// proposes fStopButAlive if there are any, fStopAndKill if not (docs/RISK.md V1075). The triton has one, G4Decay, for its lifetime
/// of 17.8 years, that then does nothing for its being stable; the decay tables here have no row for it, so it is named. A real ion has none in QBBC; the caller asks that.
template <typename real_t>
__host__ __device__ inline bool has_at_rest_process(ParticleType t, const HadronicWiring<real_t>& had) {
  return (had.decay && (t == ParticleType::kTriton || decay::decay_is_applicable(pdg_code(t))))
         || (had.stage == HadronicStage::kFinal && stopped_refusal(t) != HadronicRefusal::kNumHadronicRefusals);
}

/// P23c: |B| for the anti-neutron and the four anti-nuclei, 0 for anything else.
__host__ __device__ inline int baryon_count_of_anti(ParticleType t) {
  switch (t) {
    case ParticleType::kAntiNeutron: return 1;
    case ParticleType::kAntiDeuteron: return 2;
    case ParticleType::kAntiTriton:
    case ParticleType::kAntiHe3: return 3;
    case ParticleType::kAntiAlpha: return 4;
    default: return 0;
  }
}

/// The energy a refused stopping process would have released: the particle's rest mass plus
/// whatever kinetic energy the transport had not yet spent.
///
/// For a pi- that is 139.6 MeV, most of which Geant4's Bertini absorption gives to the nucleus
/// as nucleons and pions; for an antiproton, 1876 MeV of annihilation. It is the whole of what
/// the answer is missing, and it is a large number - which is why the final stage is not a
/// configuration anyone should quote a dose from until P12 lands, and why the counter says so.
template <typename real_t>
__host__ __device__ inline real_t stopped_refusal_energy(ParticleType t, real_t residual_ekin) {
  const ParticleDef<real_t> pd = particle_def<real_t>(t);
  const real_t m = (pd.mass > real_t(0)) ? pd.mass : real_t(0);
  // The antiproton annihilates against a nucleon, so the released energy is two rest masses.
  // So does an anti-hyperon (P23a), whose refusal row is `kStoppedAntiHyperon`.
  // P23c: an anti-nucleus annihilates |B| nucleons, so the released energy is its rest mass and
  // |B| proton masses - the same bookkeeping, per anti-baryon.
  const int b = baryon_count_of_anti(t);
  const real_t rest = (t == ParticleType::kAntiProton
                       || stopped_refusal(t) == HadronicRefusal::kStoppedAntiHyperon)
                          ? m + units::proton_mass_c2<real_t>()
                          : (b > 0) ? m + static_cast<real_t>(b) * units::proton_mass_c2<real_t>()
                                    : m;
  return rest + residual_ekin;
}

// =============================================================================================
// The in-flight decay length
// =============================================================================================

/// The distance to a decay in flight, mm, or +inf for a species that does not decay.
///
/// WHY THIS RE-DRAWS EVERY STEP AND GEANT4 DOES NOT, AND WHY THAT IS THE SAME DISTRIBUTION
///
/// `G4Decay::PostStepGetPhysicalInteractionLength` keeps `theNumberOfInteractionLengthLeft` on
/// the process: drawn once per track by `StartTracking`, decremented by
/// `previousStepSize/currentInteractionLength` on every subsequent step, and offered as
/// `n * lambda`. P4 ports both halves (`reset_number_of_interaction_lengths`,
/// `subtract_interaction_lengths`) precisely so a wiring package can carry it.
///
/// This transport does not carry it, for either of the two discrete processes P8 adds, and the
/// reason is that it does not need to (with the one exception the paragraph before the
/// sentinels names). Over one step lambda is a constant - Geant4 evaluates it
/// at the PRE-step energy too, and `currentInteractionLength` is that value - so the probability
/// of firing within a step of length L is `1 - exp(-L/lambda)` whether the remaining count is
/// carried or re-drawn, because the exponential is memoryless. The two are the same
/// distribution, not an approximation of one another, and the position within the step has the
/// same conditional distribution as well. What differs is the random STREAM, which already
/// differs from Geant4's by construction.
///
/// It is also what this port already does for every EM discrete process - `d_delta`, `d_brem`
/// and `d_annih` in `stepper.cuh` are all `-log(rand)/sigma`, re-drawn each step - and B1's
/// 0.09 sigma agreement with Geant4 is measured against that. Carrying a counter would need a
/// field on `TrackState`, which docs/RISK.md V22 names as the one thing the register budget
/// cannot afford ("a fourth kernel instantiation per species is fine, a wider TrackState is
/// not"). Two counters would be 16 bytes on a 236-byte slot.
///
/// The one thing that WOULD break the equivalence is a lambda that varies inside a step, and
/// none does here: every interaction length in this stepper is computed once, from the pre-step
/// energy, before the step is taken.
///
/// AND THE OTHER THING THAT BREAKS IT IS A PROCESS THAT DOES NOT CHARGE THE STEP AT THE LAMBDA IT
/// WAS TAKEN WITH. The argument above is about `G4Decay` and `G4HadronicProcess`, which both
/// subtract `previousStepSize/currentInteractionLength` with the PREVIOUS call's length and
/// refresh it after. `G4NeutronGeneralProcess` refreshes FIRST (P20, docs/RISK.md V219), so its
/// charge on a step that crossed into another material is not the step's own, no redraw can
/// reproduce it, and P22 carries that one count on the neutron's track - the 16 bytes the
/// paragraph above priced, paid for the one process whose answer depends on them, and loaded
/// and stored for a neutron only. `neutron_general_length` below is the transcription.
///
/// THE TWO SENTINELS ARE NOT LENGTHS. `in_flight_mean_free_path` returns DBL_MAX for a stable
/// particle and DBL_MIN for one whose `c*tau` underflows or whose `Ekin/m` does - the second
/// meaning "it decays here, now". Both are mapped to something a smallest-wins competition can
/// use: infinity for the first and zero for the second.
template <typename real_t, typename Rng>
__host__ __device__ inline real_t decay_in_flight_length(ParticleType t, real_t mass,
                                                          real_t kinetic_energy, Rng& rng) {
  const int pdg = pdg_code(t);
  if (!decay::decay_is_applicable(pdg) || decay::particle_is_stable(pdg)) {
    return decay::decay_infinite<real_t>();
  }
  const real_t mfp = decay::in_flight_mean_free_path<real_t>(pdg, mass, kinetic_energy);
  if (!(mfp < decay::decay_infinite<real_t>())) { return decay::decay_infinite<real_t>(); }
  if (mfp <= decay::decay_zero<real_t>()) { return real_t(0); }
  return -log(rng.uniform()) * mfp;
}

/// True when this species draws a decay length at all - and therefore when
/// `decay_in_flight_length` consumes a uniform.
///
/// A PREDICATE AND NOT A COMMENT, because the random stream of every species that does NOT
/// decay has to be unchanged by P8. A proton's B1 dose is this project's headline number and it
/// is checked to a fraction of a sigma; adding one unconditional draw to `step_hadron` would
/// move it, and the move would look like physics.
__host__ __device__ inline bool decays_in_flight(ParticleType t) {
  const int pdg = pdg_code(t);
  return decay::decay_is_applicable(pdg) && !decay::particle_is_stable(pdg);
}

// =============================================================================================
// The neutron general process's interaction length (P22)
// =============================================================================================

/// `G4NeutronGeneralProcess::PostStepGetPhysicalInteractionLength` (11.1.1,
/// G4NeutronGeneralProcess.cc:350-387) from `CurrentCrossSection` on - the order
/// `NeutronGeneralOrder::kGeant4_11_1_1` names, and the one 11.1.1 ships.
///
/// @param n_left         `theNumberOfInteractionLengthLeft`, carried on the track
///                       (`TrackState::ngp_left`) and updated in place. Negative means there is
///                       none - a track's first step (`StartTracking` sets -1.0) or the first
///                       after this process's own `PostStepDoIt` (which sets -1.0 "in all
///                       cases") - and one is drawn.
/// @param previous_step  `previousStepSize`: `G4SteppingManager::fPreviousStepSize`, the length
///                       of this track's previous step (`TrackState::ngp_prev_step`). Zero on a
///                       track's first step (`SetInitialStep`), where the count is negative
///                       and nothing is charged anyway.
/// @param lambda         `fLambda` - the combined table's macroscopic cross section, 1/mm, for
///                       the material the track is in NOW at its energy now. The caller computes
///                       it BEFORE calling this, which is `CurrentCrossSection(track)` coming
///                       first and is the whole of 11.1.1's order: on a step that ended on a
///                       boundary, "now" is the next material.
/// @return Geant4's step limit `theNumberOfInteractionLengthLeft * currentInteractionLength`, mm.
///
/// THREE THINGS ARE TRANSCRIBED RATHER THAN TIDIED, and each changes a number:
///
///  * `currentInteractionLength = 1.0/fLambda` and the limit is `n * currentInteractionLength`,
///    not `n/fLambda`; the charge divides by the same double Geant4 divides by.
///  * The clamp is `std::max(n, 0.0)`, this process's own - NOT `G4VProcess::
///    SubtractNumberOfInteractionLengthLeft`, whose floor is `CLHEP::perMillion` and which this
///    process does not call. A count the next material's charge used up is zero, the limit it
///    gives is zero, and the neutron interacts where it entered the next volume: V219's
///    mechanism, in one line. `std::max(a, b)` is `(a < b) ? b : a`, which is written out.
///  * The draw happens whenever the count is negative, a zero cross section included - Geant4
///    calls `G4UniformRand()` there too and carries the count into the next material. The
///    port's stream is not Geant4's, but which steps consume a uniform is the process's
///    structure, and every other draw in this transport keeps it.
///
/// A ZERO CROSS SECTION makes `currentInteractionLength` infinite, the charge
/// `previousStepSize/inf` zero - as in Geant4 - and the limit infinite, or NaN for a count of
/// exactly zero. `G4SteppingManager::DefinePhysicalStepLength` keeps a length only
/// `if (physIntLength < PhysicalStep)`, which neither satisfies, so the process never limits
/// that step; the CALLER maps both to the transport's infinity, because this transport's
/// smallest-wins tests would read a NaN as an interaction.
template <typename real_t, typename Rng>
__host__ __device__ inline real_t neutron_general_length(real_t& n_left, real_t previous_step,
                                                          real_t lambda, Rng& rng) {
  const real_t current_interaction_length = real_t(1) / lambda;
  if (n_left < real_t(0)) {
    // "beggining of tracking (or just after DoIt of this process)"
    n_left = -log(rng.uniform());
  } else {
    n_left -= previous_step / current_interaction_length;
    n_left = (n_left < real_t(0)) ? real_t(0) : n_left;
  }
  return n_left * current_interaction_length;
}

// =============================================================================================
// Emitting what a decay made
// =============================================================================================

/// P23a: the refusal a secondary with NO `ParticleType` row is booked under. Named are
/// the charm and bottom hadrons (`is_bc_hadron_pdg`), the anti-neutron, and since P52 the tau and
/// the hypernuclei, which is every particle of QBBC's without a species; anything else keeps the
/// caller's generic row (`kDecayChannel` for a decay, `kInelasticSecondarySpecies` for a model).
__host__ __device__ inline HadronicRefusal unrowed_secondary_refusal(int pdg,
                                                                    HadronicRefusal fallback) {
  if (is_bc_hadron_pdg(pdg)) { return HadronicRefusal::kBcHadronSecondary; }
  if (pdg == -2112) { return HadronicRefusal::kAntiNeutronSecondary; }
  if (pdg == 15 || pdg == -15) { return HadronicRefusal::kTauSecondary; }
  if (is_hypernucleus_pdg(pdg)) { return HadronicRefusal::kHypernucleusSecondary; }
  return fallback;
}

/// Pushes a decay's products into the track pool, and reports what could not be pushed.
///
/// `emitter` is `BufferEmitter`, whose `push` already answers the three dispositions - a
/// species with a kernel becomes a track, a neutrino is booked as carrying its energy out, and
/// anything else is counted by name. So this function does the mapping and nothing else: PDG
/// code to `ParticleType`, and a code with no row at all to a refusal rather than to a species
/// that happens to be nearby.
///
/// @return the number of products that became tracks or bookings; the rest are refused.
template <typename real_t, typename Emitter>
__host__ __device__ inline int emit_decay_products(const decay::DecayProducts<real_t>& products,
                                          Emitter& emitter,
                                          const HadronicRefusalBooks& books) {
  int emitted = 0;
  for (int i = 0; i < products.n; ++i) {
    const decay::DecayProduct<real_t>& q = products.p[i];
    const ParticleType t = particle_type_of_pdg(q.pdg);
    if (t == ParticleType::kNumTypes) {
      // A PDG code core/particle.cuh has no row for. Not reachable from any table P4
      // transcribed - every daughter of pi+-, pi0, mu+-, K+- and the neutron is in the enum -
      // and counted rather than dropped so that adding a channel without adding a species is
      // loud.
      //
      // P23a: a charm or bottom daughter - a sigma_c's lambda_c+ - or an anti-neutron is
      // named instead; see `unrowed_secondary_refusal`.
      book_refusal<real_t>(books,
                           unrowed_secondary_refusal(q.pdg, HadronicRefusal::kDecayChannel),
                           q.ekin);
      continue;
    }
    emitter.push(t, Vec3<real_t>{q.dir[0], q.dir[1], q.dir[2]}, q.ekin, 0);
    ++emitted;
  }
  return emitted;
}

}  // namespace g4gpu::had
