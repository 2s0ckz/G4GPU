// Structure-of-arrays track buffer for the track-parallel scheduler.
//
// Tracks from many events are in flight at once; the event id is a *tag* on each track,
// never a scheduling unit. Buffers ping-pong: a kernel reads `in` and appends surviving
// tracks plus new secondaries to `out`, which compacts implicitly - dead tracks are simply
// never written, so no prefix scan is needed.
//
// RNG streams need no storage. A track's stream is keyed on
// (event id, slot in the current buffer, iteration), which is unique because slots are
// unique within a buffer and the iteration disambiguates reuse across ping-pongs. That
// gives every track a fresh independent stream each step for the cost of one int.
#pragma once
#include <cstddef>
#include <cuda_runtime.h>

#include "core/particle.cuh"
#include "core/step_report.cuh"
#include "core/units.cuh"
#include "core/vec3.cuh"

namespace g4gpu {

/// Whether the G4Track block is carried on every track.
///
/// ON by default. It is not free and the number is known: the block - parent, three clocks,
/// track length, vertex, creator process, weight, polarization, user data - is 136 of the 236
/// bytes a slot costs, and a track is loaded and stored on every step of every iteration.
/// Measured interleaved against a build without it, five runs each way with no overlap
/// between the two sets, it costs 7.6% of throughput on B1 - about 2.30 to 2.13 million
/// events a second - and is paid by every run whether a hook reads any of it or not.
///
/// It is on anyway, because the point of this port is to answer what Geant4 answers. A
/// GetParentID() that does not work is a bigger defect than an 8% slower run.
///
/// A project that wants the speed back and does not need the accessors builds with
/// -DG4GPU_FULL_TRACK_STATE=0; every accessor behind it then becomes a compile error naming
/// this flag, rather than silently returning a stale value. TrackState::status and ::flags
/// are outside the switch and always present - killing a track from a stepping action and
/// knowing whether a step is the first in its volume are read by the kernel itself.
///
/// What the block is, and what it weighs: parent, three clocks, track length, vertex, creator
/// process, weight, polarization, user data - 136 bytes, taking a slot from 100 to 236. It was
/// 96 to 232 on the day the throughput was measured; the four bytes since are the species
/// field the pooled scheduler added. A track is loaded and stored on every step of every
/// iteration: 8.0% of throughput on B1, interleaved against a build without it, with no
/// overlap between the two sets of runs.
///
/// The part of that number worth keeping in view is who pays it: every run, including every
/// run whose stepping action never looks at any of it. That was the argument for defaulting it
/// off, and it lost to the one above - a port exists to give Geant4's answers - but it is the
/// argument to weigh again for anything added to TrackState later. Per-step state that only
/// some hooks read does not have to be carried on the track: see the note further down about
/// keying it by track id instead.
///
/// What is NOT behind this switch, and stays on always: TrackState::status and ::flags, 8
/// bytes between them. Killing a track from a stepping action and knowing whether a step is
/// the first in its volume are worth having in every build, and neither is an accessor onto
/// stored history - they are read by the kernel itself.
#ifndef G4GPU_FULL_TRACK_STATE
#define G4GPU_FULL_TRACK_STATE 1
#endif
constexpr bool kFullTrackState = (G4GPU_FULL_TRACK_STATE != 0);

/// The species that have a stepping kernel, as a dense index for the dispatch lists.
///
/// This is the ONE place a species list still exists, and it is now about dispatch rather
/// than storage: a track can only be stepped by a kernel that was compiled for it, so the
/// set of kernels is the set of species, and no arrangement of buffers changes that. What
/// used to be here as well - five buffers, five capacities to guess, five branches in every
/// router, a silent drop for anything not on the list - has gone. Tracks live in one pool
/// and carry what they are.
///
/// Adding a species is now: an entry here, and a kernel instantiated for it. Nothing else.
///
/// The first five are the order they were added in and are left alone deliberately - the
/// per-species fan-out reservation in BeamOn is keyed on this index, and holding the five
/// existing entries fixed is what keeps B1's scheduling, and therefore its dose to the last
/// printed digit, unchanged by this file growing.
enum TrackSpeciesIndex : int {
  kSpeciesGamma = 0,
  kSpeciesElectron = 1,
  kSpeciesPositron = 2,
  kSpeciesProton = 3,
  kSpeciesAlpha = 4,
  // Charged hadrons whose dE/dx, delta rays, radiative losses and range tables were already
  // transcribed and checked, and which had no kernel to be stepped by.
  kSpeciesMuonMinus = 5,
  kSpeciesMuonPlus = 6,
  kSpeciesPionPlus = 7,
  kSpeciesPionMinus = 8,
  kSpeciesKaonPlus = 9,
  kSpeciesKaonMinus = 10,
  kSpeciesAntiProton = 11,
  kSpeciesDeuteron = 12,
  kSpeciesTriton = 13,
  // Neutral hadrons: step_neutral, not step_hadron.
  kSpeciesNeutron = 14,
  kSpeciesPiZero = 15,
  // The two ions `G4EmBuilder` gives `G4ionIonisation`, added by P8c so that the recoil
  // nucleus an elastic scatter emits is transported rather than refused. He3 is pure plumbing -
  // its dE/dx, effective charge, fluctuation model and elastic channel were all in place and it
  // had no index here. `kSpeciesGenericIon` is every OTHER nuclide, and a track in it carries
  // its own (Z, A) in `TrackState::ion_za`; see `em::SteppedHadron`.
  kSpeciesHe3 = 16,
  kSpeciesGenericIon = 17,
  // P23a: the strange species, and the first two indices that are NOT one species each. The
  // kernel behind each steps a GROUP and reads the species off the track (`TrackState::
  // species`), because nothing about the eight in either group differs at compile time - and
  // sixteen more single-species units would add hours to every engine rebuild. docs/RISK.md
  // V240 is the measurement that chose two units over sixteen.
  kSpeciesStrangeCharged = 18,  ///< sigma+-, xi-, omega- and their antiparticles: step_hadron
  kSpeciesStrangeNeutral = 19,  ///< K0S, K0L, lambda, sigma0, xi0, anti-lambda/-sigma0/-xi0
  kNumTrackSpecies = 20,
};

/// Is this dispatch index a GROUP - one kernel, several species, the species read off the
/// track? The two strange indices are; every other index is exactly one species, and
/// `species_of_index` names it.
__host__ __device__ inline bool species_index_is_group(int sp) {
  return sp == kSpeciesStrangeCharged || sp == kSpeciesStrangeNeutral;
}

/// -1 for a particle no kernel steps. The caller decides what that means; nothing here
/// quietly routes it somewhere plausible.
__host__ __device__ inline int species_index(ParticleType t) {
  switch (t) {
    case ParticleType::kGamma:      return kSpeciesGamma;
    case ParticleType::kElectron:   return kSpeciesElectron;
    case ParticleType::kPositron:   return kSpeciesPositron;
    case ParticleType::kProton:     return kSpeciesProton;
    case ParticleType::kAlpha:      return kSpeciesAlpha;
    case ParticleType::kMuonMinus:  return kSpeciesMuonMinus;
    case ParticleType::kMuonPlus:   return kSpeciesMuonPlus;
    case ParticleType::kPionPlus:   return kSpeciesPionPlus;
    case ParticleType::kPionMinus:  return kSpeciesPionMinus;
    case ParticleType::kKaonPlus:   return kSpeciesKaonPlus;
    case ParticleType::kKaonMinus:  return kSpeciesKaonMinus;
    case ParticleType::kAntiProton: return kSpeciesAntiProton;
    case ParticleType::kDeuteron:   return kSpeciesDeuteron;
    case ParticleType::kTriton:     return kSpeciesTriton;
    case ParticleType::kNeutron:    return kSpeciesNeutron;
    case ParticleType::kPiZero:     return kSpeciesPiZero;
    case ParticleType::kHe3:        return kSpeciesHe3;
    case ParticleType::kGenericIon: return kSpeciesGenericIon;
    default:                        break;
  }
  if (is_strange_charged_track(t)) { return kSpeciesStrangeCharged; }
  if (is_strange_neutral_track(t)) { return kSpeciesStrangeNeutral; }
  return -1;
}

/// The ParticleType a dispatch index steps. The inverse of species_index, and the one place
/// the two enumerations are tied together - a kernel launch reads it to know which
/// specialisation to call, and the engine reads it to name a species in a report.
__host__ __device__ inline ParticleType species_of_index(int sp) {
  switch (sp) {
    case kSpeciesGamma:      return ParticleType::kGamma;
    case kSpeciesElectron:   return ParticleType::kElectron;
    case kSpeciesPositron:   return ParticleType::kPositron;
    case kSpeciesProton:     return ParticleType::kProton;
    case kSpeciesAlpha:      return ParticleType::kAlpha;
    case kSpeciesMuonMinus:  return ParticleType::kMuonMinus;
    case kSpeciesMuonPlus:   return ParticleType::kMuonPlus;
    case kSpeciesPionPlus:   return ParticleType::kPionPlus;
    case kSpeciesPionMinus:  return ParticleType::kPionMinus;
    case kSpeciesKaonPlus:   return ParticleType::kKaonPlus;
    case kSpeciesKaonMinus:  return ParticleType::kKaonMinus;
    case kSpeciesAntiProton: return ParticleType::kAntiProton;
    case kSpeciesDeuteron:   return ParticleType::kDeuteron;
    case kSpeciesTriton:     return ParticleType::kTriton;
    case kSpeciesNeutron:    return ParticleType::kNeutron;
    case kSpeciesPiZero:     return ParticleType::kPiZero;
    case kSpeciesHe3:        return ParticleType::kHe3;
    case kSpeciesGenericIon: return ParticleType::kGenericIon;
    // A GROUP has no single species, and what this returns for one is its FIRST member, which
    // is a name for reports and never a dispatch: the group kernels read each track's own
    // species. `species_index_is_group` says which indices these are, and a caller that needs
    // every member walks the enum through `species_index` instead.
    case kSpeciesStrangeCharged: return ParticleType::kSigmaPlus;
    case kSpeciesStrangeNeutral: return ParticleType::kKaonZeroShort;
    default:                 return ParticleType::kNumTypes;
  }
}

/// What this transport does with a species when a process creates one.
///
/// Three answers, and the point of naming them is that the third is not the second. Before
/// this, everything without a kernel was one case - `species_index` returned -1 and the engine
/// counted it - so a neutrino, which QBBC deliberately does not transport, was indistinguishable
/// from a hyperon, which this port cannot yet transport. One is the correct answer and the
/// other is a hole, and a single counter reporting both says neither.
enum class SpeciesDisposition : int {
  /// A kernel exists. The track goes in the pool and is dispatched.
  kStepped = 0,
  /// Created, its energy booked as leaving the event, no track made. The six neutrinos, and
  /// only because QBBC gives them no process either - see is_neutrino in core/particle.cuh
  /// for the two conditions that make this equal to Geant4's answer rather than cheaper than
  /// it.
  kCounted = 1,
  /// This port cannot transport it. Counted BY SPECIES at the point of emission and reported
  /// at the end of the run; fatal if it arrives as a primary. Since P23a every species with a
  /// `ParticleType` row is stepped or counted, so nothing reaches this but the study knob
  /// `EmitterBooks::refuse_strange`; the species QBBC makes that still have no row (anti-nuclei,
  /// the b/c hadrons) are refused by NAME in `had::HadronicRefusal`, never by a default.
  kRefused = 2,
};

__host__ __device__ inline SpeciesDisposition species_disposition(ParticleType t) {
  if (species_index(t) >= 0) { return SpeciesDisposition::kStepped; }
  if (is_neutrino(t)) { return SpeciesDisposition::kCounted; }
  return SpeciesDisposition::kRefused;
}

/// Output slots one step of this species may need for its secondaries.
///
/// This bounds the OUTPUT buffer, not the physics: the engine works out before a launch how
/// many tracks it can afford to step, given that each stepped track needs a slot for itself
/// plus this many for what it creates. A track it cannot afford is not dropped, it is written
/// through unchanged and stepped next iteration.
///
/// It used to be one constant, four, for every species - justified because "the largest number
/// of tracks any single step in stepper.cuh produces is three: a delta ray, then the two
/// annihilation photons of a positron that stops". That is still true of every species that
/// has a kernel today, so every value below is four and B1's scheduling is byte for byte what
/// it was.
///
/// It is a FUNCTION OF SPECIES because of what comes next. A hadronic inelastic reaction at a
/// few GeV emits tens of secondaries, so the neutron's and the charged hadrons' reservation
/// has to rise when P8 wires the processes in - and raising one shared constant to 64 would
/// divide every species' budget by sixteen. Measured on B1's own numbers, which is why this is
/// arithmetic and not a worry: the pool holds 4 slots an event, about 2 are live, so ~2 slots
/// an event are spare; at a reservation of 4 the budget is 0.5 tracks an event and at 64 it is
/// 0.03, so a gamma run would step 1.6% as many tracks per iteration and need sixty times the
/// iterations to drain. Per species, the same change costs a gamma nothing.
///
/// So: P8 raises the hadronic rows here and leaves the EM rows alone. The neutral row is four
/// today because step_neutral emits nothing at all - its cross section is zero until P8 - and
/// four rather than one only so that the row that has to change is obvious rather than special.
///
/// **P15 RAISED THEM, AND THE NUMBER IS MEASURED.** `tests/test_inelastic_transport.cu` prints
/// the most secondaries any ONE interaction emitted into the pool, over 24 cells of
/// (beam, material) and 3,200 tracks:
///
///     proton 210 MeV    8 in water, 12 in compact bone
///     proton 1 GeV     14 in water, 18 in bone
///     proton 4 GeV     18 in water, **29** in bone        <- the worst over the whole grid
///     neutron 100 MeV   8 in water, 10 in bone
///     pi+/pi- 300 MeV  11-12
///     alpha, deuteron   6-8      (most of their interactions are refused - the cascade arm)
///
/// **48**, then: above the measured 29 with room for the 6 GeV Bertini and the FTFP events this
/// grid does not reach, and below the 64 this header's own arithmetic uses as its cautionary
/// example. The test FAILS if a cell ever beats the reservation, so the number is a measured
/// bound with a tripwire on it rather than a guess with a comment.
///
/// BEING UNDER IT IS NOT SILENT AND NOT WRONG, which is what makes 48 safe rather than merely
/// generous: a launch that overruns the output pool is caught by `TrackBuffer::append`'s
/// overflow counter and `BeamOn` halves the batch and retries the same events. The cost of
/// being under is time; the cost of being over is also time, on every hadron run, which is why
/// it is not simply set to `kInteractionSecondaryCap`.
///
/// AND IT IS PER SPECIES, which is what this function was made a function for: the gamma,
/// electron and positron rows are untouched at four, so B1's 6 MeV gamma gate schedules byte
/// for byte as it did and its throughput does not move.
__host__ __device__ inline int max_secondaries_per_step(int sp) {
  switch (sp) {
    case kSpeciesGamma:      return 4;  // e- + e+ from a conversion, or a photoelectron
    case kSpeciesElectron:   return 4;  // a delta ray or a brems photon
    case kSpeciesPositron:   return 4;  // two annihilation photons plus a delta ray
    // Every species with an inelastic process, and the neutron's general process with it.
    // Measured worst over the grid above: 29.
    default:                 return 48;
  }
}

/// `TrackState::ion_za`'s encoding, in one place so the two halves cannot drift.
///
/// `kIonZaBase` is 512 and not 1000 because it has to be a power of two for the decode to be a
/// shift and a mask, and because Z <= 104 and A <= 295 leave it room - see the field's comment.
/// `ion_za_of(0, 0)` is zero, which is what every non-ion track carries, so "no nuclide" and
/// "nuclide (0, 0)" are the same value and both mean the same thing: this is not a real ion.
constexpr unsigned int kIonZaBase = 512u;
__host__ __device__ inline unsigned short ion_za_of(int z, int a) {
  if (z <= 0 || a <= 0 || z >= 128 || a >= static_cast<int>(kIonZaBase)) { return 0; }
  return static_cast<unsigned short>(static_cast<unsigned int>(z) * kIonZaBase
                                     + static_cast<unsigned int>(a));
}
__host__ __device__ inline int ion_z_of(unsigned short za) {
  return static_cast<int>(za / kIonZaBase);
}
__host__ __device__ inline int ion_a_of(unsigned short za) {
  return static_cast<int>(za % kIonZaBase);
}

/// Bits in TrackState::flags.
enum TrackFlag : unsigned int {
  /// This step is the track's first, or the one before it ended on a boundary: G4Transportation's `fNewTrack || fLastStepInVolume`.
  /// G4Step::IsFirstStepInVolume reads it.
  kFirstStepInVolume = 1u << 0,
  /// G4Track::IsBelowThreshold. Set by nothing in this transport yet; a stepping action may
  /// set it, and it is then carried across steps like any other track state.
  kBelowThreshold = 1u << 1,
  /// G4Track::IsGoodForTracking. Same.
  kGoodForTracking = 1u << 2,
  /// `user_data` is the mark of the program that handed this track to the engine (seats::Track::user):
  /// everything made of the track, in any generation, is born with the same mark. Off in a standalone
  /// run, where `user_data` is the stepping action's and a secondary starts with zero.
  kHostMark = 1u << 3,
  /// This engine made the track; it was not handed in. Set at birth and kept.
  kBornInEngine = 1u << 4,
  /// Geant4 has to take this track over: set by a navigator that cannot carry it further. The seat scan reads it
  /// (host/seat_kernels.cuh, belongs_to_host); nothing sets it in a standalone run.
  kToGeant4 = 1u << 5,
};

/// The species that carry a number in `TrackState::ngp_left` or `ngp_prev_step` from step to step: the
/// neutron its general process's count (P22), a muon, a charged hadron and an ion the energies of
/// `mfp_elastic` and `mfp_inelastic` (P52), an electron and a positron those of `mfp_lepton_ioni` and
/// `mfp_annihil` (V1065). Written as "not a photon" because a species missing from a list here
/// would lose its state without a word.
__host__ __device__ inline bool carries_step_state(ParticleType t) {
  return t != ParticleType::kGamma;
}

/// The species with hBrems and hPairProd BESIDE two hadronic processes, whose energies fill the two fields above: pions,
/// kaons, protons and antiprotons carry `mfp_brem` and `mfp_pair` (P53). The muons do too, so that the pair has one home, and
/// electrons and positrons carry `mfp_brem` and `mfp_lepton_coulomb` there (V1065).
__host__ __device__ inline bool carries_radiative_state(ParticleType t) {
  return t == ParticleType::kMuonPlus || t == ParticleType::kMuonMinus || t == ParticleType::kPionPlus
         || t == ParticleType::kPionMinus || t == ParticleType::kKaonPlus || t == ParticleType::kKaonMinus
         || t == ParticleType::kProton || t == ParticleType::kAntiProton || t == ParticleType::kElectron
         || t == ParticleType::kPositron;
}

/// One track in flight.
///
/// The first block is what transport needs. The second is G4Track state - provenance, timing,
/// and the vertex the track was created at - which no physics here reads, but which
/// G4VUserDeviceSteppingAction exposes through DeviceStep::GetTrack(). It is carried because
/// the alternative is accessors that return zero, and a zero meaning "not implemented" is
/// indistinguishable from a zero meaning zero.
///
/// It is not free: this struct is loaded and stored for every track on every step, so the
/// second block costs bandwidth in every run whether or not a hook reads it. What that costs
/// is measured rather than asserted - see docs/RESULT.md.
template <typename real_t>
struct TrackState {
  /// What this track is.
  ///
  /// The pool holds every species together, so a track has to say which it is. It used to be
  /// inferable from WHICH buffer a track sat in - five buffers, one per species - and that is
  /// what tied the storage layout to the physics list: adding a neutron meant a sixth buffer,
  /// a sixth capacity to guess, and a sixth branch in every router. Four bytes here buys all
  /// of that back.
  ///
  /// Dispatch still runs one specialised kernel per species, because a warp whose threads take
  /// different physics paths serialises through all of them. That needs each species to be
  /// CONTIGUOUS when a kernel launches, which is what the index lists provide - not separate
  /// storage, which is what it used to be conflated with.
  ParticleType species;
  /// The nuclide a `kGenericIon` track is, as `z * 512 + a`. Zero for everything else.
  ///
  /// THE NARROWEST ENCODING, AND IT COSTS THE STRUCT NOTHING. docs/RISK.md V22 names a wider
  /// `TrackState` as the one thing the register budget cannot afford ("a fourth kernel
  /// instantiation per species is fine, a wider TrackState is not"), so this was measured
  /// before it was written. `species` is an int at offset 0 and `pos` is a `Vec3<double>` that
  /// needs 8-byte alignment, so in the double build there were already four bytes of padding at
  /// offset 4 - and a `short` lands in them. `sizeof(TrackState<double>)` is unchanged, which
  /// `tests/test_ion_transport.cu` asserts as arithmetic rather than trusting this comment. In
  /// a float build `Vec3<float>` aligns to 4, there is no padding, and the struct grows by four
  /// bytes; that build is not the default and nothing measures it (docs/RISK.md N2).
  ///
  /// 512 rather than 1000 because Z <= 104 (docs/RISK.md V54 - that is the highest Z at which a
  /// G4Element can exist in 11.1.1) and A <= 295 (AME2012's MaxA), so 104*512 + 295 = 53,543
  /// fits an unsigned short with room to spare. The BUFFER pays two bytes a slot for it, out of
  /// 236.
  ///
  /// Not `user_data`, which is the same width and already there: that field is this port's
  /// answer to `G4VUserTrackInformation` and its contract is that nothing in the engine reads
  /// or writes it. Not aliased onto `msc_tlimit` either, which is dead for a hadron today and
  /// would stop being dead the day `urban_msc.cuh` gains its ion branch.
  unsigned short ion_za;
  Vec3<real_t> pos;
  Vec3<real_t> dir;
  real_t ekin;
  int volume;
  int event;
  /// Deterministic per-track RNG key. A primary uses its global event id; a secondary gets
  /// child_rng_key(parent). Never derived from a buffer slot, so the random stream does not
  /// depend on atomic ordering.
  unsigned int rng_key;
  /// Steps taken so far. Combined with rng_key it gives a fresh stream every step.
  unsigned int step;
  /// Frozen Urban MSC step base, fr * rangeinit. Geant4 recomputes this only on the first
  /// step of a track and after a boundary crossing, then holds it; refreshing it every step
  /// shortens the steps and, through the ln(y) term in theta0, under-scatters the track.
  /// Zero means stale - recompute it this step.
  real_t msc_tlimit;
  /// Frozen alongside it: Geant4 recomputes tlimitmin at the same points.
  real_t msc_tlimitmin;
  /// P22: `G4NeutronGeneralProcess`'s `theNumberOfInteractionLengthLeft`, which a NEUTRON
  /// carries from step to step. Negative is "none" - drawn afresh at the next step - and -1.0
  /// is what `G4VProcess` initialises it to, what `StartTracking` sets and what the process's own
  /// `PostStepDoIt` sets "in all cases"; `begin()` and `seed_track_slot` are this transport's
  /// StartTracking. `had::neutron_general_length` charges it and `step_neutral` clears it.
  ///
  /// THE ONE COUNT THIS TRANSPORT CARRIES, AND WHY IT HAS TO. Every other discrete length here is
  /// re-drawn each step, which is exact for a process that charges a step at the mean free path
  /// it was taken with (the memorylessness argument in `had::decay_in_flight_length`). This
  /// process refreshes its mean free path for the NEXT material before charging (docs/RISK.md
  /// V219), so its answer depends on what it carries - 41% of a 100 MeV neutron's B1 dose.
  ///
  /// NOT ALIASED onto `msc_tlimit`/`msc_tlimitmin`, which a neutron never uses: `ion_za`'s note
  /// gives the rule, and the rule is that a field another species uses is not reused. Sixteen
  /// bytes on the struct (248 -> 264 for `TrackState<double>`) and on a buffer slot, which
  /// `TrackBuffer::load` and `append` move for a NEUTRON only - see there.
  real_t ngp_left = real_t(-1);
  /// P22: `G4SteppingManager::fPreviousStepSize` for that count - this track's previous step
  /// length, which `PostStepGetPhysicalInteractionLength` receives as `previousStepSize` and
  /// charges at the CURRENT material's mean free path. Zero for a track that has not stepped
  /// (`SetInitialStep`). Written by `step_neutral` on every step the neutron survives.
  real_t ngp_prev_step = real_t(0);

  /// `mfpKinEnergy` of G4(Mu,h)Bremsstrahlung and of G4(Mu,h)PairProduction, <= 0 for none (`carries_radiative_state`).
  /// Read and written through `mfp_brem()` and `mfp_pair()` only, so that the place can move.
  real_t rad_word0 = real_t(0);
  real_t rad_word1 = real_t(0);

  // ---- P52 (docs/RISK.md V1041): `mfpKinEnergy`, THE ENERGY EACH INTEGRAL-APPROACH PROCESS LAST
  // COMPUTED ITS CROSS SECTION AT. A muon, a hadron and an ion carry one per process from step to
  // step (`em::integral_energy` says what for); it is all of G4VEnergyLossProcess's,
  // G4VEmProcess's and G4HadronicProcess's cache that has to travel, and <= 0 is Geant4's DBL_MAX.
  //
  // FOUR NAMES OVER FOUR FIELDS THESE SPECIES DO NOT OTHERWISE USE, so the struct and the buffer
  // are what they were. Which field is safe for whom:
  //
  //   mfp_ioni       msc_tlimitmin   Urban's, and only `urban_step_limit`'s fUseSafety branch - the
  //                                  LEPTON's - writes or reads the carried value. Every Urban ion
  //                                  and hyperon runs `urban_step_limit_heavy`, fMinimal
  //                                  (`G4EmParameters::mscStepLimitMuHad`), where 11.1.1 never
  //                                  recomputes tlimitmin and the port's is a constant
  //                                  (`kTlimitMinMinimal`); WentzelVI has no such member.
  //                                  tests/test_step_hadron.cu steps every species with this field
  //                                  poisoned and requires the same step to the bit.
  //   mfp_coulomb    msc_tlimit      Urban's frozen limit. Only WentzelVI species have CoulombScat.
  //   mfp_elastic    ngp_prev_step   the neutron general process's, and
  //   mfp_inelastic  ngp_left        no other species reads either.
  __host__ __device__ real_t& mfp_ioni() { return msc_tlimitmin; }
  __host__ __device__ real_t& mfp_coulomb() { return msc_tlimit; }
  __host__ __device__ real_t& mfp_elastic() { return ngp_prev_step; }
  __host__ __device__ real_t& mfp_inelastic() { return ngp_left; }
  __host__ __device__ real_t& mfp_brem() { return rad_word0; }
  __host__ __device__ real_t& mfp_pair() { return rad_word1; }
  /// The same energies of an electron and a positron (V1065), whose Urban model needs its two fields itself. mfp_brem() is
  /// theirs too, and none of the four fields has another use for them.
  __host__ __device__ real_t& mfp_lepton_ioni() { return ngp_prev_step; }
  __host__ __device__ real_t& mfp_annihil() { return ngp_left; }
  __host__ __device__ real_t& mfp_lepton_coulomb() { return rad_word1; }
  __host__ __device__ void forget_lepton_energies() {
    mfp_lepton_ioni() = real_t(0);
    mfp_brem() = real_t(0);
    mfp_annihil() = real_t(-1);
    mfp_lepton_coulomb() = real_t(0);
  }
  /// A step into another MATERIAL: `DefineMaterial` and `mat != currentMat` forget all of them.
  /// @p has_coulomb is false for an Urban species, whose `msc_tlimit` is not this file's to clear.
  __host__ __device__ void forget_mfp_energies(bool has_coulomb) {
    mfp_ioni() = real_t(0);
    if (has_coulomb) { mfp_coulomb() = real_t(0); }
    mfp_elastic() = real_t(0);
    mfp_inelastic() = real_t(-1);
    mfp_brem() = real_t(0);
    mfp_pair() = real_t(0);
  }

  // ---------------------------------------------------------------- G4Track state

  /// G4Track::GetParentID. The parent's rng_key, or 0 for a primary - a key rather than
  /// Geant4's small dense integer, for the same reason GetTrackID() is.
  unsigned int parent_key;
  /// G4Track::GetGlobalTime, ns. Time since the event began. A secondary inherits its
  /// parent's value at the moment it was created.
  real_t global_time;
  /// G4Track::GetLocalTime, ns. Time since THIS track began, so a secondary starts at zero.
  real_t local_time;
  /// G4Track::GetProperTime, ns. Time in the particle's own rest frame: dt/gamma.
  real_t proper_time;
  /// G4Track::GetTrackLength, mm. The true path summed over every step so far.
  real_t track_length;
  /// G4Track::GetVertexPosition - where this track was created.
  Vec3<real_t> vertex_pos;
  /// G4Track::GetVertexMomentumDirection.
  Vec3<real_t> vertex_dir;
  /// G4Track::GetVertexKineticEnergy.
  real_t vertex_ekin;
  /// G4Track::GetLogicalVolumeAtVertex, as a volume index.
  int vertex_volume;
  /// G4Track::GetCreatorProcess - which process made this track. fNotDefined for a primary,
  /// which is what Geant4 reports too, as a null pointer.
  ProcessId creator_process;
  /// G4Track::GetWeight: the primary's, inherited by every secondary and changed by nothing. The run manager weights the sums of the
  /// volumes by primary (docs/RISK.md V1202) and the kernels the cells of a voxel grid by track, so both rest on that.
  real_t weight;
  /// G4Track::GetPolarization. No process in this transport produces or consumes it - there
  /// is no polarised Compton and there are no optical photons - so it is user-owned state: a
  /// stepping action can set it and read it back on later steps.
  Vec3<real_t> polarization;
  /// G4Track::GetTrackStatus. A stepping action sets it; the kernel reads it back after the
  /// hook returns, to decide whether to requeue the track.
  TrackStatus status;
  /// TrackFlag bits.
  unsigned int flags;
  /// The device answer to G4VUserTrackInformation. That is a pointer to a host object and
  /// cannot exist here, but the capability - attach your own data to a track and get it back
  /// on the next step - is meaningful, so what is offered is a POD slot. Nothing in the
  /// engine reads or writes it.
  unsigned int user_data;

  /// Fills the G4Track block for a track that starts now.
  ///
  /// Used for primaries (parent 0, fNotDefined creator, whatever the gun's t0 is) and for
  /// secondaries (the parent's key, clock and creating process). One function for both is the
  /// point: a secondary that forgot to inherit its parent's clock is a bug no test of the
  /// energy would ever see.
  __host__ __device__ void begin(const Vec3<real_t>& where, const Vec3<real_t>& direction,
                                 real_t kinetic, int vol, unsigned int parent,
                                 ProcessId creator, real_t t_global, real_t w) {
    status = TrackStatus::fAlive;
    flags = kFirstStepInVolume;  // until V1075 only a primary had it on its first step
    // G4NeutronGeneralProcess::StartTracking and G4SteppingManager::SetInitialStep: a new track
    // carries no interaction length and has no previous step. Outside the switch below, because
    // it is physics and not an accessor.
    ngp_left = real_t(-1);
    ngp_prev_step = real_t(0);
    rad_word0 = real_t(0);
    rad_word1 = real_t(0);
    if (!kFullTrackState) { return; }
    parent_key = parent;
    global_time = t_global;
    local_time = real_t(0);
    proper_time = real_t(0);
    track_length = real_t(0);
    vertex_pos = where;
    vertex_dir = direction;
    vertex_ekin = kinetic;
    vertex_volume = vol;
    creator_process = creator;
    weight = w;
    polarization = Vec3<real_t>{0, 0, 0};
    user_data = 0u;
  }

  /// Advances the three clocks and the path length over one step.
  ///
  /// Transcribed from G4Transportation::AlongStepDoIt, which is where Geant4 advances a
  /// track's clocks, rather than derived from what looks reasonable:
  ///
  ///     initialVelocity = stepData.GetPreStepPoint()->GetVelocity();
  ///     if (initialVelocity > 0.0) deltaTime = stepLength / initialVelocity;
  ///     fCandidateEndGlobalTime = startTime + deltaTime;
  ///     ProposeLocalTime(track.GetLocalTime() + deltaTime);
  ///     deltaProperTime = deltaTime * (restMass / track.GetTotalEnergy());
  ///
  /// Three things in that would be easy to get wrong by guessing, and all three matter: the
  /// velocity is the PRE-step one and not a mean over the step; `stepLength` is the true path
  /// length, so multiple scattering is already accounted for; and the proper time is dt*m/E
  /// against the pre-step energy, which for a massless particle is exactly zero rather than a
  /// division by zero.
  ///
  /// The velocity itself is G4Track::GetVelocity - `c_light * fpDynamicParticle->GetBeta()`.
  ///
  /// @param length    mm, the true path length of the step
  /// @param ekin_pre  MeV, the kinetic energy the track had ENTERING the step
  /// @param mass      MeV, the particle's rest mass
  __host__ __device__ void advance(real_t length, real_t ekin_pre, real_t mass) {
    if (!kFullTrackState) { return; }
    track_length += length;
    const real_t velocity = pre_step_velocity(ekin_pre, mass);
    if (velocity <= real_t(0)) { return; }
    const real_t dt = length / velocity;
    global_time += dt;
    local_time += dt;
    const real_t e_total = ekin_pre + mass;
    if (e_total > real_t(0)) { proper_time += dt * (mass / e_total); }
  }

  /// The clocks of a track that waits `dt` ns at rest: G4ParticleChangeForDecay::UpdateStepForAtRest (docs/RISK.md V1075).
  __host__ __device__ void wait_at_rest(real_t dt) {
    if (!kFullTrackState) { return; }
    global_time += dt;
    local_time += dt;
    proper_time += dt;
  }

  /// Whether the next step is the first in its volume. A track that has stopped keeps the answer of the step that stopped it: no
  /// transportation acts at rest, and G4Step holds the flag until one does.
  __host__ __device__ void end_step(bool on_boundary, bool alive) {
    if (alive && !(ekin > real_t(0))) { return; }
    flags = on_boundary ? (flags | kFirstStepInVolume) : (flags & ~kFirstStepInVolume);
  }

  /// `stepData.GetPreStepPoint()->GetVelocity()` - the one velocity a whole step is timed with.
  ///
  /// Factored out of advance() because the EMITTER needs the same number: a secondary is given
  /// the POST-step global time, which is `global_time + length/velocity`, and it is created
  /// while the step is still in progress. See BufferEmitter::parent_velocity. One function, so
  /// the clock a secondary starts on and the clock its parent ends on cannot drift apart.
  __host__ __device__ static real_t pre_step_velocity(real_t ekin_pre, real_t mass) {
    return units::c_light<real_t>() * dynamic_particle_beta(ekin_pre, mass);
  }

  /// The time a step of `length` takes at that velocity - advance()'s `dt`, and zero for a
  /// track that is not moving, which is the same guard advance() applies.
  __host__ __device__ static real_t step_delta_time(real_t length, real_t velocity) {
    return (velocity > real_t(0)) ? length / velocity : real_t(0);
  }
};

// ---------------------------------------------------------------- seats (P49, docs/RISK.md V1000)
//
// With the seat scheduler there is ONE buffer and a track keeps its place in it from birth to end: the
// kernels' `in` and `out` are the same storage, a survivor is written back where it was read, and a
// child goes into a seat this launch was granted before it started. A seat's `species` word says what is
// in it:
//
//   -1                       nothing
//   bits 0-7                 the ParticleType
//   bits 8-23  `need`        its last attempt at a step wanted this many children, more than it was
//                            granted; it has not moved, and is launched again with exactly that many
//   bit 24     captain       it belongs to the captain's line (host/seat_loop.hh); no launch lists it
inline constexpr int kFreeSeat = -1;
inline constexpr int kSeatSpeciesMask = 0xff;
inline constexpr int kSeatNeedShift = 8;
inline constexpr int kSeatNeedMask = 0xffff;
inline constexpr int kSeatCaptain = 1 << 24;
/// A track made by a step since the last scan of the table, which counts it for the ledger and takes the bit off.
inline constexpr int kSeatNew = 1 << 25;

/// Children of one flowing step whose places its emitter remembers, to empty them if the step is given back.
inline constexpr int kFlowChildren = 4;

/// WHAT BECAME OF THE TRACKS A LAUNCH READ, counted by the step kernels where it happens and held by the table against
/// what its scan finds (host/seat_table.cuh, `tally`). Never cleared: the host takes differences, and those of a
/// word with two counts in it are the two differences. A test build writes in `lose` what is to go wrong once.
struct StepBooks {
  int fault = 0;  ///< cannot happen: a step that filed a reaction and was short of seats
  int lose = 0;
  unsigned long long lost = 0;  ///< tracks or counts that did go wrong for `lose`: a loss that nobody finds must have been planted
  unsigned long long read_ended = 0, alive_filed = 0, back_born = 0;  ///< the first count in the low half
};
enum class Fate : int { kNone = 0, kEnded, kAlive, kFiled, kGivenBack };
struct StepEnd {
  Fate fate = Fate::kNone;
  int born = 0;  ///< children that stand
};
#ifdef G4GPU_SEATS_SABOTAGE
/// True once, for the first step that comes by after the table has asked for this loss (tests/test_seat_ledger.cu).
__device__ inline bool lose_now(StepBooks* b, int what) {
  if (b == nullptr || b->lose != what || atomicCAS(&b->lose, what, 0) != what) { return false; }
  atomicAdd(&b->lost, 1ull);
  return true;
}
/// A track booked as ended with its energy left: the counts agree, so only an energy balance can tell.
__device__ inline bool ends_wrongly(StepBooks* b, bool goes_on) { return goes_on && lose_now(b, 6); }
#else
__host__ __device__ constexpr bool ends_wrongly(const StepBooks*, bool) { return false; }
#endif
/// One sum a warp. EVERY lane must come here, those without a track too.
__device__ inline void book_steps(StepBooks* b, bool read, const StepEnd& e) {
  if (b == nullptr) { return; }
  const unsigned int all = 0xffffffffu;
  unsigned long long n_read = __popc(__ballot_sync(all, read));
  unsigned long long ended = __popc(__ballot_sync(all, e.fate == Fate::kEnded));
  unsigned long long alive = __popc(__ballot_sync(all, e.fate == Fate::kAlive));
  unsigned long long filed = __popc(__ballot_sync(all, e.fate == Fate::kFiled));
  unsigned long long back = __popc(__ballot_sync(all, e.fate == Fate::kGivenBack));
  unsigned long long born = 0;
  for (int bit = 0; __any_sync(all, (e.born >> bit) != 0); ++bit) {
    born += static_cast<unsigned long long>(__popc(__ballot_sync(all, ((e.born >> bit) & 1) != 0))) << bit;
  }
  if ((threadIdx.x & 31) != 0) { return; }
#ifdef G4GPU_SEATS_SABOTAGE
  unsigned long long* const term[] = {&n_read, &ended, &alive, &filed, &back, &born};
  if (b->lose >= 10 && b->lose <= 15 && *term[b->lose - 10] != 0) {
    atomicAdd(&b->lost, *term[b->lose - 10]);
    *term[b->lose - 10] = 0;
  }
#endif
  if (n_read != 0) { atomicAdd(&b->read_ended, n_read | (ended << 32)); }
  if ((alive | filed) != 0) { atomicAdd(&b->alive_filed, alive | (filed << 32)); }
  if ((back | born) != 0) { atomicAdd(&b->back_born, back | (born << 32)); }
}

/// The seats one launch may fill: item i of it owns the granted places [first + i per, first + (i + 1) per),
/// or [offset[i], offset[i + 1]) where the items' numbers differ. Place k is `free[k]`, and past the end
/// of that list the seats above every seat ever used, which need no list. Off (`free` null) for the
/// two-copy engine, whose emitters append.
struct SeatGrants {
  const int* free = nullptr;
  int n_free = 0;
  int top = 0;
  int first = 0;
  int per = 0;
  const int* offset = nullptr;
  /// Live tracks of each open event, moved by the net change of a step before any child of it can run.
  int* live = nullptr;
  StepBooks* books = nullptr;
  /// Not 0: live[made_at + event] counts every child an event ever had. Looked at only where `live` is, which is null in a
  /// run of windows, so that no timed run pays for it.
  int made_at = 0;
  __host__ __device__ bool on() const { return free != nullptr; }
  /// THE OTHER WAY TO WRITE, while the table has room at its head (`top` < 0): every child and every survivor takes
  /// the next place there, up to `capacity`, and the step's own seat is freed. No holes, so the tracks lie as
  /// closely as in the two-copy engine. A child that finds no place, or one more than `kFlowChildren`, makes its
  /// step one to be taken again, as in seats; a survivor that finds none stays in its own seat. So the room
  /// need not be there for the worst case.
  __host__ __device__ bool flowing() const { return free == nullptr && top < 0; }
  __host__ __device__ bool counted() const { return on() || flowing(); }
  __host__ __device__ int seat(int k) const { return (k < n_free) ? free[k] : top + (k - n_free); }
  __host__ __device__ int first_of(int i) const {
    return (offset != nullptr) ? offset[i] : first + i * per;
  }
  __host__ __device__ int granted_to(int i) const {
    return (offset != nullptr) ? offset[i + 1] - offset[i] : per;
  }
};

/// P64 (docs/RISK.md V1121): the first track that was written with a number that is not finite, and
/// how many there were. One a run, shared by both buffers; the engine reads it when a window closes and
/// ends the run if `count` is not zero.
struct NonFiniteTrack {
  int count = 0;
  int event = 0;  ///< batch-local, as everywhere on the device
  int species = 0;
  int creator_process = 0;
  unsigned int step = 0;
  unsigned int rng_key = 0;
  double ekin = 0;
};

/// Is every number the transport of this track starts from finite? A NaN or an infinity in any
/// term makes the sum one, and energies, millimetres and nanoseconds cannot overflow it.
template <typename real_t>
__host__ __device__ inline bool finite_track(const Vec3<real_t>& pos, const Vec3<real_t>& dir,
                                             real_t ekin, real_t time) {
  const real_t s = pos.x + pos.y + pos.z + dir.x + dir.y + dir.z + ekin + time;
  return s - s == real_t(0);
}

__device__ inline void note_nonfinite(NonFiniteTrack* r, int event, int species, int creator,
                                      unsigned int step, unsigned int rng_key, double ekin) {
  if (atomicAdd(&r->count, 1) != 0) { return; }
  r->event = event;
  r->species = species;
  r->creator_process = creator;
  r->step = step;
  r->rng_key = rng_key;
  r->ekin = ekin;
}

/// Structure-of-arrays storage for one species' tracks.
template <typename real_t>
struct TrackBuffer {
  int* species;
  /// `TrackState::ion_za`. Two bytes a slot, and the one array in this struct that is not an
  /// int, a real_t or an unsigned int - see the field's comment for why it is that narrow.
  unsigned short* ion_za;
  real_t* x;
  real_t* y;
  real_t* z;
  real_t* dx;
  real_t* dy;
  real_t* dz;
  real_t* ekin;
  int* volume;
  int* event;
  unsigned int* rng_key;
  unsigned int* step;
  real_t* msc_tlimit;
  real_t* msc_tlimitmin;
  /// P22: `TrackState::ngp_left` and `ngp_prev_step`. Not moved for a photon
  /// - see `load` - whose slot holds whatever the last other species left.
  real_t* ngp_left;
  real_t* ngp_prev_step;
  real_t* rad_word0;
  real_t* rad_word1;
  // G4Track state; see TrackState.
  unsigned int* parent_key;
  real_t* global_time;
  real_t* local_time;
  real_t* proper_time;
  real_t* track_length;
  real_t* vx;
  real_t* vy;
  real_t* vz;
  real_t* vdx;
  real_t* vdy;
  real_t* vdz;
  real_t* vertex_ekin;
  int* vertex_volume;
  int* creator_process;
  real_t* weight;
  real_t* polx;
  real_t* poly;
  real_t* polz;
  int* status;
  unsigned int* flags;
  unsigned int* user_data;

  int capacity;
  int* count;      ///< device-resident append cursor
  int* overflow;   ///< tracks dropped because the buffer filled; never silent

  /// Which EVENTS lost a track, so that only those need transporting again.
  ///
  /// A dropped track carries the id of the event it belongs to, and that is the whole
  /// difference between redoing a million events and redoing three. Without it the only honest
  /// response to an overflow is to discard the batch, because there is no way to tell which
  /// events were short-changed - and discarding a batch to repair one shower is a poor trade.
  ///
  /// Shared by every buffer and owned by the engine, not carved from the slab: a re-carve would
  /// walk over it, which is a mistake this file has already made once with the counters.
  /// Null disables recording. If more events are lost than the list can hold, the count runs
  /// past its capacity and the engine falls back to redoing the batch - the list being
  /// incomplete is itself the signal.
  int* dropped_event = nullptr;
  int* dropped_count = nullptr;
  int dropped_capacity = 0;

  /// Set on a launch's `out` by the seat scheduler, off everywhere else.
  SeatGrants grants{};
  /// Where `append` and the seeding kernel report a track whose numbers are not finite. Null
  /// switches the check off, which is what a driver that allocates its own buffers has.
  NonFiniteTrack* nonfinite = nullptr;

  __host__ __device__ void load(int i, TrackState<real_t>& t) const {
    t.species = static_cast<ParticleType>(species[i] & kSeatSpeciesMask);
    t.ion_za = ion_za[i];
    t.pos = Vec3<real_t>{x[i], y[i], z[i]};
    t.dir = Vec3<real_t>{dx[i], dy[i], dz[i]};
    t.ekin = ekin[i];
    t.volume = volume[i];
    t.event = event[i];
    t.rng_key = rng_key[i];
    t.step = step[i];
    t.msc_tlimit = msc_tlimit[i];
    t.msc_tlimitmin = msc_tlimitmin[i];
    // P22: THE NEUTRON'S COUNT, and since P52 a muon's, hadron's or ion's `mfp_elastic` and
    // `mfp_inelastic`, an electron and a positron theirs (V1065). A photon gets the values a new track starts with,
    // which no code path of its reads (`carries_step_state`). The test is what keeps the sixteen
    // bytes of GLOBAL MEMORY TRAFFIC off its steps: a stepping kernel is
    // compiled for one species and sets `p.species` to that constant before its append, so in
    // its main path the store below is folded away and these two loads are dead in the photon's kernel.
    // What it cannot keep off is the struct's own width: a kernel hands `&p` to the step hook,
    // so `p` lives in local memory and every stepping kernel's frame grew by 32 to 48 bytes
    // with it. docs/RISK.md V231 has the numbers, kernel by kernel.
    if (carries_step_state(t.species)) {
      t.ngp_left = ngp_left[i];
      t.ngp_prev_step = ngp_prev_step[i];
    } else {
      t.ngp_left = real_t(-1);
      t.ngp_prev_step = real_t(0);
    }
    const bool radiates = carries_radiative_state(t.species);
    t.rad_word0 = radiates ? rad_word0[i] : real_t(0);
    t.rad_word1 = radiates ? rad_word1[i] : real_t(0);
    t.status = static_cast<TrackStatus>(status[i]);
    t.flags = flags[i];
    if (!kFullTrackState) {
      t.weight = real_t(1);  // the cells of a voxel grid multiply by it
      return;
    }
    t.parent_key = parent_key[i];
    t.global_time = global_time[i];
    t.local_time = local_time[i];
    t.proper_time = proper_time[i];
    t.track_length = track_length[i];
    t.vertex_pos = Vec3<real_t>{vx[i], vy[i], vz[i]};
    t.vertex_dir = Vec3<real_t>{vdx[i], vdy[i], vdz[i]};
    t.vertex_ekin = vertex_ekin[i];
    t.vertex_volume = vertex_volume[i];
    t.creator_process = static_cast<ProcessId>(creator_process[i]);
    t.weight = weight[i];
    t.polarization = Vec3<real_t>{polx[i], poly[i], polz[i]};
    t.user_data = user_data[i];
  }

  /// P64 (docs/RISK.md V1121): every track passes here - a secondary at birth, a survivor after each step
  /// (both through `append`), and one that ends or is queued (`end`) - so a NaN is caught where it is made
  /// and not only where it deposits. One born outside the scoring volumes never reaches a score.
  __device__ void check(const TrackState<real_t>& t, real_t time) const {
    if (nonfinite != nullptr && !finite_track(t.pos, t.dir, t.ekin, time)) {
      note_nonfinite(nonfinite, t.event, static_cast<int>(t.species),
                     kFullTrackState ? static_cast<int>(t.creator_process) : 0, t.step, t.rng_key,
                     static_cast<double>(t.ekin));
    }
  }

  /// The step was this track's last here. A NaN energy fails every `ekin >= cut`, so it ENDS the track, and
  /// where there is no scorer its energy was gone without a word. Not the clock: it moves no dose, and a
  /// track born at rest divides 0 by 0 for it.
  __device__ void end(const TrackState<real_t>& t) const { check(t, real_t(0)); }
  /// A track that goes on, or is born.
  __device__ void check_alive(const TrackState<real_t>& t) const { check(t, kFullTrackState ? t.global_time : real_t(0)); }

  __device__ int append(const TrackState<real_t>& t) {
    check_alive(t);
    const int slot = next_place(t.event);
    if (slot >= 0) { put(slot, t); }
    return slot;
  }

  /// The two-copy engine's next place, or -1 with the loss recorded against the event.
  __device__ int next_place(int event_id) {
    const int slot = atomicAdd(count, 1);
    if (slot >= capacity) {
      atomicAdd(overflow, 1);
      if (dropped_event != nullptr) {
        const int at = atomicAdd(dropped_count, 1);
        // Past the end is not written, but the count still advances - the engine compares it
        // against the capacity to know the list is a partial record rather than a complete one.
        if (at < dropped_capacity) { dropped_event[at] = event_id; }
      }
      return -1;
    }
    return slot;
  }

  /// Writes a whole track into a place that is the caller's.
  __host__ __device__ void put(int slot, const TrackState<real_t>& t) {
    put_birth(slot, t);
    put_moved(slot, t);
  }

  /// What is fixed when a track is made.
  __host__ __device__ void put_birth(int slot, const TrackState<real_t>& t) {
    ion_za[slot] = t.ion_za;
    event[slot] = t.event;
    rng_key[slot] = t.rng_key;
    if (kFullTrackState) {
      parent_key[slot] = t.parent_key;
      vx[slot] = t.vertex_pos.x;   vy[slot] = t.vertex_pos.y;   vz[slot] = t.vertex_pos.z;
      vdx[slot] = t.vertex_dir.x;  vdy[slot] = t.vertex_dir.y;  vdz[slot] = t.vertex_dir.z;
      vertex_ekin[slot] = t.vertex_ekin;
      vertex_volume[slot] = t.vertex_volume;
      creator_process[slot] = static_cast<int>(t.creator_process);
    }
  }

  /// What a step can change. A track written back where it was read has the rest there already. A NEW FIELD THAT A STEP CHANGES
  /// GOES HERE: tests/test_track_put.cu names one that is not. On the host for that test.
  __host__ __device__ void put_moved(int slot, const TrackState<real_t>& t) {
    species[slot] = static_cast<int>(t.species);
    x[slot] = t.pos.x;   y[slot] = t.pos.y;   z[slot] = t.pos.z;
    dx[slot] = t.dir.x;  dy[slot] = t.dir.y;  dz[slot] = t.dir.z;
    ekin[slot] = t.ekin;
    volume[slot] = t.volume;
    step[slot] = t.step;
    msc_tlimit[slot] = t.msc_tlimit;
    msc_tlimitmin[slot] = t.msc_tlimitmin;
    // See `load`: a slot is written by the species that reads it.
    if (carries_step_state(t.species)) {
      ngp_left[slot] = t.ngp_left;
      ngp_prev_step[slot] = t.ngp_prev_step;
    }
    if (carries_radiative_state(t.species)) {
      rad_word0[slot] = t.rad_word0;
      rad_word1[slot] = t.rad_word1;
    }
    status[slot] = static_cast<int>(t.status);
    flags[slot] = t.flags;
    if (!kFullTrackState) { return; }
    global_time[slot] = t.global_time;
    local_time[slot] = t.local_time;
    proper_time[slot] = t.proper_time;
    track_length[slot] = t.track_length;
    weight[slot] = t.weight;
    polx[slot] = t.polarization.x;
    poly[slot] = t.polarization.y;
    polz[slot] = t.polarization.z;
    user_data[slot] = t.user_data;
  }

  /// What a step kernel does with its track at the end: the survivor back into its own seat, or the seat
  /// free; and the event's live count moved by the net change, its `born` children included. Two-copy
  /// engine: append the survivor.
  __device__ void settle(int own, const TrackState<real_t>& t, bool alive, int born) {
    if (alive) { check_alive(t); } else { end(t); }
    int slot = own;
    const bool flows = grants.flowing();
#ifdef G4GPU_SEATS_SABOTAGE
    if (grants.counted() && alive && lose_now(grants.books, 1)) {
      species[own] = kFreeSeat;
      return;
    }
    if (grants.counted() && !alive && lose_now(grants.books, 2)) {
      // To keep its seat is, in a flowing launch, to take a place at the head: after one that takes every track the old
      // places are outside the table, and a word left there is no track.
      if (flows) {
        TrackState<real_t> u = t;
        u.volume = t.volume < 0 ? 0 : t.volume;
        const int s = atomicAdd(count, 1);
        if (s < capacity) {
          put_birth(s, u);
          put_moved(s, u);
        }
      }
      return;
    }
    if (flows && alive && lose_now(grants.books, 4)) {
      species[own] = kFreeSeat;
      atomicAdd(count, 1);
      return;
    }
#endif
    if (grants.counted()) {
      if (!alive) { species[own] = kFreeSeat; }
      const int net = born - (alive ? 0 : 1);
      if (net != 0 && grants.live != nullptr) { atomicAdd(&grants.live[t.event], net); }
      if (born != 0 && grants.live != nullptr && grants.made_at != 0) {
        atomicAdd(&grants.live[grants.made_at + t.event], born);
      }
    }
    if (alive && !grants.on()) {
      slot = flows ? atomicAdd(count, 1) : next_place(t.event);
      if (flows && slot >= capacity) {
        slot = own;
        atomicAdd(overflow, 1);
      } else if (slot >= 0) {
        put_birth(slot, t);
        if (flows) { species[own] = kFreeSeat; }
      }
    }
    // One copy of these stores for both engines: written twice they would grow every kernel.
    if (alive && slot >= 0) { put_moved(slot, t); }
  }

  /// The same for a track that has left its seat for a reaction queue: still one live track.
  __device__ void settle_filed(int own, const TrackState<real_t>& t, int born) {
    end(t);
    if (!grants.counted()) { return; }
    species[own] = kFreeSeat;
    if (born != 0 && grants.live != nullptr) {
      atomicAdd(&grants.live[t.event], born);
      if (grants.made_at != 0) { atomicAdd(&grants.live[grants.made_at + t.event], born); }
    }
  }
};

/// Allocates every array in a TrackBuffer, and frees them.
///
/// These live next to the struct because the alternative was two copies of the list, and the
/// second copy went stale the moment the G4Track block was added: b1_gpu_sched.cu had its own
/// allocator, the fifteen new arrays stayed null in it, and load() dereferenced a null pointer
/// on the first track of the first step. Nothing could have caught that but running it - which
/// is exactly what a duplicated list buys you.
///
/// A field added to TrackBuffer now needs one edit, here, or it fails to compile rather than
/// failing at run time in whichever caller was forgotten.
/// Carves aligned sub-ranges out of one device allocation.
///
/// The species buffers used to be five independent cudaMalloc sets with capacities fixed in
/// advance, which is why those capacities had to be guessed: memory handed to gammas could not
/// be used by electrons however the shower actually turned out. Separate ALLOCATIONS were never
/// what the kernels needed - what they need is for each species to occupy a contiguous RANGE,
/// so that one thread per track runs identical physics with no type divergence in a warp. Those
/// two things had simply been tied together.
///
/// A slab separates them. One allocation, ranges carved from it, warp coherence unchanged - and
/// the split becomes a decision that can be revisited between iterations rather than a constant
/// chosen before the run.
///
/// The alignment is CUDA's own: cudaMalloc returns 256-byte-aligned memory, and every sub-range
/// here is aligned the same way, so a carved buffer's loads coalesce exactly as a separately
/// allocated one's did. That matters - this refactor is required to leave the dose bit-identical
/// and the throughput unmoved, and an alignment change would quietly break the second half.
struct TrackSlab {
  char* base = nullptr;
  size_t used = 0;
  size_t capacity = 0;
  bool overflowed = false;

  static constexpr size_t kAlign = 256;
  static __host__ __device__ size_t align_up(size_t n) {
    return (n + kAlign - 1) / kAlign * kAlign;
  }

  void* take(size_t n) {
    const size_t at = used;
    used += align_up(n);
    if (used > capacity) {
      overflowed = true;
      return nullptr;
    }
    return base + at;
  }
};

/// Allocates a TrackBuffer.
///
/// Three modes, one field list. `dry` non-null measures what would be allocated - including the
/// alignment padding, so a measurement and a carve agree to the byte. `slab` non-null carves
/// from a shared allocation. Neither means one cudaMalloc per array, which is what this did
/// before the slab existed and what b1_gpu_sched.cu still does.
template <typename real_t>
inline cudaError_t allocate_track_buffer(TrackBuffer<real_t>& v, int capacity,
                                         size_t* dry = nullptr, TrackSlab* slab = nullptr) {
  v.capacity = capacity;
  const size_t nr = sizeof(real_t) * capacity;
  const size_t ni = sizeof(int) * capacity;
  const size_t nu = sizeof(unsigned int) * capacity;
  cudaError_t e = cudaSuccess;
  auto get = [&](void** p, size_t n) {
    if (dry != nullptr) {
      *dry += TrackSlab::align_up(n);
      return;
    }
    if (slab != nullptr) {
      *p = slab->take(n);
      if (*p == nullptr) { e = cudaErrorMemoryAllocation; }
      return;
    }
    if (e == cudaSuccess) { e = cudaMalloc(p, n); }
  };
  get(reinterpret_cast<void**>(&v.species), ni);
  get(reinterpret_cast<void**>(&v.ion_za), sizeof(unsigned short) * capacity);
  get(reinterpret_cast<void**>(&v.x), nr);
  get(reinterpret_cast<void**>(&v.y), nr);
  get(reinterpret_cast<void**>(&v.z), nr);
  get(reinterpret_cast<void**>(&v.dx), nr);
  get(reinterpret_cast<void**>(&v.dy), nr);
  get(reinterpret_cast<void**>(&v.dz), nr);
  get(reinterpret_cast<void**>(&v.ekin), nr);
  get(reinterpret_cast<void**>(&v.volume), ni);
  get(reinterpret_cast<void**>(&v.event), ni);
  get(reinterpret_cast<void**>(&v.rng_key), nu);
  get(reinterpret_cast<void**>(&v.step), nu);
  get(reinterpret_cast<void**>(&v.msc_tlimit), nr);
  get(reinterpret_cast<void**>(&v.msc_tlimitmin), nr);
  get(reinterpret_cast<void**>(&v.ngp_left), nr);
  get(reinterpret_cast<void**>(&v.ngp_prev_step), nr);
  get(reinterpret_cast<void**>(&v.rad_word0), nr);
  get(reinterpret_cast<void**>(&v.rad_word1), nr);
  get(reinterpret_cast<void**>(&v.status), ni);
  get(reinterpret_cast<void**>(&v.flags), nu);
  if (!kFullTrackState) {
    get(reinterpret_cast<void**>(&v.count), sizeof(int));
    get(reinterpret_cast<void**>(&v.overflow), sizeof(int));
    return e;
  }
  get(reinterpret_cast<void**>(&v.parent_key), nu);
  get(reinterpret_cast<void**>(&v.global_time), nr);
  get(reinterpret_cast<void**>(&v.local_time), nr);
  get(reinterpret_cast<void**>(&v.proper_time), nr);
  get(reinterpret_cast<void**>(&v.track_length), nr);
  get(reinterpret_cast<void**>(&v.vx), nr);
  get(reinterpret_cast<void**>(&v.vy), nr);
  get(reinterpret_cast<void**>(&v.vz), nr);
  get(reinterpret_cast<void**>(&v.vdx), nr);
  get(reinterpret_cast<void**>(&v.vdy), nr);
  get(reinterpret_cast<void**>(&v.vdz), nr);
  get(reinterpret_cast<void**>(&v.vertex_ekin), nr);
  get(reinterpret_cast<void**>(&v.vertex_volume), ni);
  get(reinterpret_cast<void**>(&v.creator_process), ni);
  get(reinterpret_cast<void**>(&v.weight), nr);
  get(reinterpret_cast<void**>(&v.polx), nr);
  get(reinterpret_cast<void**>(&v.poly), nr);
  get(reinterpret_cast<void**>(&v.polz), nr);
  get(reinterpret_cast<void**>(&v.user_data), nu);
  get(reinterpret_cast<void**>(&v.count), sizeof(int));
  get(reinterpret_cast<void**>(&v.overflow), sizeof(int));
  return e;
}

/// Device bytes one track buffer of `capacity` slots occupies, measured by walking the
/// allocator itself.
template <typename real_t>
inline size_t track_buffer_bytes(int capacity) {
  TrackBuffer<real_t> probe{};
  size_t bytes = 0;
  allocate_track_buffer<real_t>(probe, capacity, &bytes);
  return bytes;
}

/// Device bytes ONE more track slot costs.
///
/// The difference between two capacities rather than the size at capacity 1, because a
/// buffer also allocates its count and overflow counters - eight bytes that do not scale
/// with capacity. Reading them as part of a slot over-counted every slot by 8 of 236 bytes,
/// which made the automatic batch about 3.5% smaller than it needed to be. Conservative, so
/// nothing broke; wrong, so it is subtracted here rather than left as a fudge factor.
template <typename real_t>
inline size_t track_bytes_per_slot() {
  // Measured at a LARGE capacity, and this matters. Taking the difference between one slot
  // and two returns very nearly zero: every array is aligned up to 256 bytes, so an eight
  // byte array and a sixteen byte array occupy the same 256 and the difference vanishes.
  // That is not a rounding error, it is the whole quantity - and it under-sized the track
  // arena until a re-carve ran out of room mid-run.
  //
  // At 65536 slots every array is an exact multiple of the alignment, so align_up is the
  // identity and the difference is exactly per_slot * 65536.
  constexpr int kN = 65536;
  return (track_buffer_bytes<real_t>(2 * kN) - track_buffer_bytes<real_t>(kN)) / kN;
}

/// Device bytes one half of the arena needs to hold `pool` live-track slots.
///
/// EXACT, not estimated: it dry-runs the same allocator the carve then walks, so the number
/// that sizes the arena and the number that is consumed out of it are produced by the same
/// code and agree to the byte. It used to be per-slot times the pool plus a slack term sized
/// for five buffers, which is what the arena held before one pool replaced them; with one
/// buffer per half there is nothing left to be slack about.
///
/// That also makes the alignment structural rather than lucky. Every array is taken with
/// align_up, so a sum of them is already a multiple of kAlign - which matters because the
/// engine allocates both halves as one block and puts the second at `base + this`, making it
/// the alignment of every array in the second half. The estimate it replaces was
/// `236 * pool + slack`, and 236 is not a multiple of 8, so an ODD pool put the whole second
/// half at 4 mod 8 and every double in it was misaligned: a device-side "misaligned address"
/// from whichever kernel touched it first, reported at the next cudaMemcpy with no hint of
/// where it came from. An odd pool is not exotic - `batch * live_per_event` gives one whenever
/// the product is not whole, so `-live 2.5` reached it and the default `-live 4` never could.
/// The align_up below is now belt and braces; tests/test_track_arena.cu asserts both that it
/// holds and that this equals what a carve consumes. See docs/RISK.md V11.
///
/// A pool larger than an int can hold reports an impossible size rather than a truncated one.
/// A capacity is an int everywhere - in TrackBuffer, in allocate_track_buffer, in the carve
/// this measures - so the honest answer for a pool that does not fit one is "this does not
/// fit", and the batch sizer bisecting on this number then walks down until it does.
///
/// Saturating rather than truncating is the whole point. The estimate this replaced computed
/// `per_slot * pool` in size_t, so an over-large pool came out enormous and memory refused it;
/// an exact measurement of a TRUNCATED capacity would instead agree with an equally truncated
/// carve, and the run would proceed quietly with a pool that is not the one it was asked for.
/// Being exact is only an improvement where it does not buy silence.
template <typename real_t>
inline size_t track_arena_half_bytes(long long pool) {
  if (pool < 0 || pool > static_cast<long long>(2147483647)) {
    return static_cast<size_t>(-1) / 4;  // /4 so that doubling it cannot wrap
  }
  return TrackSlab::align_up(track_buffer_bytes<real_t>(static_cast<int>(pool)));
}

template <typename real_t>
inline void free_track_buffer(TrackBuffer<real_t>& v) {
  cudaFree(v.species);
  cudaFree(v.ion_za);
  cudaFree(v.x); cudaFree(v.y); cudaFree(v.z);
  cudaFree(v.dx); cudaFree(v.dy); cudaFree(v.dz);
  cudaFree(v.ekin); cudaFree(v.volume); cudaFree(v.event);
  cudaFree(v.rng_key); cudaFree(v.step);
  cudaFree(v.msc_tlimit); cudaFree(v.msc_tlimitmin);
  cudaFree(v.ngp_left); cudaFree(v.ngp_prev_step);
  cudaFree(v.rad_word0); cudaFree(v.rad_word1);
  cudaFree(v.parent_key); cudaFree(v.global_time); cudaFree(v.local_time);
  cudaFree(v.proper_time); cudaFree(v.track_length);
  cudaFree(v.vx); cudaFree(v.vy); cudaFree(v.vz);
  cudaFree(v.vdx); cudaFree(v.vdy); cudaFree(v.vdz);
  cudaFree(v.vertex_ekin); cudaFree(v.vertex_volume); cudaFree(v.creator_process);
  cudaFree(v.weight); cudaFree(v.polx); cudaFree(v.poly); cudaFree(v.polz);
  cudaFree(v.status); cudaFree(v.flags); cudaFree(v.user_data);
  cudaFree(v.count); cudaFree(v.overflow);
  v = TrackBuffer<real_t>{};
}

/// Fills the G4Track block of one slot for a track that is starting there.
///
/// The seeding kernels write TrackBuffer arrays directly rather than through a TrackState, so
/// this is the shared version of what TrackState::begin does - for the same reason the
/// allocator above is shared.
template <typename real_t>
__host__ __device__ inline void seed_track_slot(TrackBuffer<real_t>& v, int slot,
                                                const Vec3<real_t>& pos,
                                                const Vec3<real_t>& dir, real_t ekin, int vol,
                                                real_t t0, unsigned short ion_za = 0, real_t weight = real_t(1)) {
  // The nuclide, for a `kGenericIon` primary (P30: `/gun/ion Z A`, carried on
  // `Primary::ion_za`), and zero for every other species. It is the ONLY thing a primary ion
  // needs that a primary proton does not: `step_hadron` derives the mass (AME2012 and the rest of
  // G4NucleiProperties' levels), the charge, the spin and the scaled tables from it through
  // `em::stepped_ion`, and `run_step_hadron` the track's velocity through `ion_particle_def` -
  // exactly as for a secondary ion, whose `BufferEmitter::push_nucleus` writes the same field.
  // Written rather than left to the caller's memset because this function is the one place a
  // primary's slot is filled. Defaulted because `b1_gpu_sched` seeds gammas only.
  v.ion_za[slot] = ion_za;
  v.status[slot] = static_cast<int>(TrackStatus::fAlive);
  // A primary begins its life inside a volume, so its first step is the first in that volume.
  v.flags[slot] = kFirstStepInVolume;
  // P22: StartTracking and SetInitialStep for the neutron general process's count, as
  // TrackState::begin does for a secondary. Written for every species, because the seeding
  // kernel does not branch on one and a primary neutron reads it on its first step.
  v.ngp_left[slot] = real_t(-1);
  v.ngp_prev_step[slot] = real_t(0);
  v.rad_word0[slot] = real_t(0);
  v.rad_word1[slot] = real_t(0);
  if (!kFullTrackState) { return; }
  v.parent_key[slot] = 0u;
  v.global_time[slot] = t0;
  v.local_time[slot] = real_t(0);
  v.proper_time[slot] = real_t(0);
  v.track_length[slot] = real_t(0);
  v.vx[slot] = pos.x;   v.vy[slot] = pos.y;   v.vz[slot] = pos.z;
  v.vdx[slot] = dir.x;  v.vdy[slot] = dir.y;  v.vdz[slot] = dir.z;
  v.vertex_ekin[slot] = ekin;
  v.vertex_volume[slot] = vol;
  v.creator_process[slot] = static_cast<int>(ProcessId::fNotDefined);
  v.weight[slot] = weight;
  v.polx[slot] = real_t(0);
  v.poly[slot] = real_t(0);
  v.polz[slot] = real_t(0);
  v.user_data[slot] = 0u;
}

/// Where the secondaries created during a step are recorded, so that
/// G4Step::GetSecondaryInCurrentStep() can hand back the tracks themselves.
///
/// THERE IS NO PER-STEP LIMIT, which is the whole design constraint. The obvious
/// implementation - a fixed array on the emitter - puts a cap on how many secondaries one step
/// may make, and any number chosen for that cap is a claim about physics that has not happened
/// yet. Today nothing here makes more than three; a hadronic inelastic interaction makes
/// dozens, and the cap would be discovered by someone losing data.
///
/// So each secondary instead takes one slot from a shared arena and points at the previous
/// slot from the same step. A step's secondaries are a backward-linked chain, and a step can
/// have as many as it likes. What is bounded is the arena as a whole - the total across every
/// track in flight in one kernel launch - which is a resource, sized once and reported when
/// exhausted, rather than a statement about what a process is allowed to do.
///
/// A slot holds four bytes of payload, not a copy of the track: the species buffer the
/// secondary landed in, and its index there. Reading a secondary therefore reads the real
/// track out of the real buffer - it IS the G4Track, the way Geant4's `const G4Track*` is -
/// and costs nothing at all for a hook that never asks.
struct SecondaryArena {
  /// Encoded (buffer id, slot) for each recorded secondary.
  unsigned int* entry = nullptr;
  /// Index of the previous secondary of the SAME step, or -1. This is the chain.
  int* prev = nullptr;
  /// Bump cursor, reset once per kernel launch.
  int* cursor = nullptr;
  /// Secondaries that did not fit. Never silent.
  int* overflow = nullptr;
  int capacity = 0;

  __host__ __device__ static unsigned int encode(int buffer_id, int slot) {
    return (static_cast<unsigned int>(buffer_id) << 30) | static_cast<unsigned int>(slot);
  }
  __host__ __device__ static int buffer_of(unsigned int e) { return static_cast<int>(e >> 30); }
  __host__ __device__ static int slot_of(unsigned int e) {
    return static_cast<int>(e & 0x3FFFFFFFu);
  }
};

/// The two per-run ledgers an emitter writes to when it does NOT make a track.
///
/// Bundled because every stepping kernel constructs a BufferEmitter and every one of them has
/// to be able to reach both - so this is one kernel argument rather than one per counter, and
/// the next disposition that needs recording is one field here instead of a signature change
/// in four kernels. Null pointers disable a ledger; the run then still reports the counts it
/// does keep, so nothing is silently off.
struct EmitterBooks {
  /// Energy carried out of each event, MeV, indexed by the batch-local event id. Sized at the
  /// batch. Written with a double atomicAdd, so the order of accumulation - and therefore the
  /// last bits - is not reproducible, exactly as the scorer's is not.
  double* carried_away = nullptr;
  /// How many of each booked-not-stepped species were made, one counter per ParticleType.
  ///
  /// Per type rather than one total, at the same cost, because "1.4 GeV left in neutrinos" and
  /// "1.4 GeV left in nu_mu specifically" are different amounts of evidence about a decay
  /// chain: a pi+ decay makes a nu_mu and a mu+ decay makes a nu_e and an anti_nu_mu, so the
  /// flavour mix is a check on the channels rather than a label on the energy.
  int* carried_by_type = nullptr;
  /// One counter per ParticleType, for species this port refuses to transport.
  int* refused_by_type = nullptr;
  /// The kinetic ENERGY of those refused secondaries, MeV, one per ParticleType.
  ///
  /// Added by P8 because a count is not a size. Elastic scattering makes recoil nuclei, and
  /// every recoil heavier than an alpha maps to `kGenericIon`, which has no kernel and is
  /// refused - so a proton beam in water now loses the oxygen recoils above the 70 keV
  /// production threshold, and "how many" does not say how much dose that is. `carried_away`
  /// has had the same field for neutrinos since P1 for the same reason; this is the other
  /// disposition catching up.
  ///
  /// Not per event, unlike `carried_away`: a refused particle is a defect in the port rather
  /// than a term in an energy balance, so what is wanted is one number per run per species and
  /// not a distribution.
  double* refused_energy = nullptr;
  /// P23a's study knob, OFF by default: refuse the sixteen strange species at emission exactly
  /// as the port did before they had kernels - counted by name, no child index consumed, no
  /// track. With it set a run reproduces the pre-P23a stream of every other species to the bit,
  /// which is what lets ONE engine measure both the refusal counts the strange tracks retire
  /// and the share of the dose they carry (docs/RISK.md V240, V244). `G4GPU_STRANGE_TRACKS=0`.
  bool refuse_strange = false;
  /// Rows of `score` between a scorer's deposits and its non-ionizing part (G4Step::GetNonIonizingEnergyDeposit);
  /// 0: nobody asked for that part (seats::Config::sum_non_ionizing). P49.
  int non_ionizing_rows = 0;
  template <typename real_t>
  __device__ void add_non_ionizing(double* score, int slot, int stride, int event, real_t mev) const {
    if (non_ionizing_rows > 0 && mev != real_t(0)) {
      atomicAdd(&score[static_cast<size_t>(slot + non_ionizing_rows) * stride + event], static_cast<double>(mev));
    }
  }
};
/// It is an argument of every stepping and interaction kernel: units of different age may only be linked while it keeps
/// its size and the places of what they read.
static_assert(sizeof(EmitterBooks) == 40 && offsetof(EmitterBooks, refuse_strange) == 32
              && offsetof(EmitterBooks, non_ionizing_rows) == 36);

/// Adapter giving the physics models the push() signature they already expect.
///
/// ONE POOL, NOT ONE BUFFER PER SPECIES. This used to route each secondary into its own
/// species' buffer with a switch, and the switch had a `default: return -1` at the bottom -
/// a silent drop for any particle the transport had no buffer for. The comment above it said
/// such a case "should fail to compile rather than be routed somewhere plausible", which is
/// what was wanted but not what the code did: it was a runtime discard waiting for the first
/// process that made a neutron.
///
/// There is nothing to route now. A track carries its species, the pool takes anything, and a
/// process that starts producing a new particle needs no change here at all. Which kernel
/// eventually steps it is decided later, by the index lists, and that is a dispatch question
/// rather than a storage one.
///
/// What DOES have to be decided here is the other two dispositions, because both are answered
/// by not making a track and a track is the only thing this function makes. A neutrino's
/// energy is booked as leaving the event; a species this port cannot transport is counted
/// under its own name. Neither is a `default:` and neither is silent - see
/// SpeciesDisposition above and RunStats in host/transport_run.cuh for what is reported.
template <typename real_t>
struct BufferEmitter {
  /// Where every secondary goes, whatever it is.
  TrackBuffer<real_t> out;
  Vec3<real_t> pos;
  int volume;
  int event;
  /// Parent identity, so each secondary can be given a deterministic RNG key.
  unsigned int parent_key;
  unsigned int parent_step;
  /// Secondaries pushed so far in this step. Counted per emitter, which lives for exactly
  /// one step of one track, so it is a deterministic child index - not a shared atomic.
  unsigned int child_count;

  /// The parent's PRE-step clock and its weight, so a secondary starts where its parent is
  /// rather than at zero. Set once in the kernel, alongside the buffer.
  ///
  /// PRE-step, and the secondary does NOT get this value - see `parent_velocity` below and
  /// `post_step_time()`.
  real_t parent_time;
  real_t parent_weight;
  /// The parent's pre-step velocity, mm/ns, so push() can work out the POST-step time.
  ///
  /// A SECONDARY IS BORN AT THE POST-STEP POINT'S TIME, AND THIS FIELD IS WHAT MAKES THAT
  /// POSSIBLE HERE.
  ///
  /// In Geant4 the parent track's clock is already advanced by the time any process creates a
  /// secondary. `G4SteppingManager::InvokeAlongStepDoItProcs` ends with `fStep->UpdateTrack()`,
  /// and `G4Step::UpdateTrack` copies the POST-step point's global, local and proper times onto
  /// the track; `InvokePSDIP` calls it again after each PostStepDoIt. Every producer of a
  /// secondary then reads that clock: `G4ParticleChange::AddSecondary` builds
  /// `new G4Track(dp, theTimeChange, *thePositionChange)` where `theTimeChange` came from
  /// `track.GetGlobalTime()` in Initialize; `G4VEmProcess::PostStepDoIt` and
  /// `G4VEnergyLossProcess::PostStepDoIt` both do `G4double time = track.GetGlobalTime()`
  /// before the loop that wraps each G4DynamicParticle in a G4Track; and
  /// `G4HadronicProcess::FillResult` does `if(time < 0.0) { time = aT.GetGlobalTime(); }` on the
  /// same already-advanced track. So a secondary's t0 is the end of its parent's step, not the
  /// beginning.
  ///
  /// This emitter is constructed before the step runs and `TrackState::advance` is called after
  /// it, so `parent_time` alone is one step's flight time early on EVERY secondary this
  /// transport has ever made. Carrying the velocity instead of restructuring the kernels is
  /// what makes the fix one field: `report->true_length` is set by every stepper before its
  /// first push - it has to be, because the step report is written in the same block that
  /// decides which process won - so the post-step time is available at push time as
  /// `parent_time + length/velocity`, computed by the same two statics `advance` uses, on the
  /// same pre-step velocity Geant4 times the whole step with.
  ///
  /// One real_t rather than the parent's mass and pre-step energy, because
  /// `run_step_hadron`/`run_step_neutral` are at 255 registers with spill already
  /// (docs/RISK.md V22) and the kernel has both numbers at construction anyway.
  real_t parent_velocity;
  /// Where to record each secondary, and the last slot this step took. A null arena disables
  /// recording; `last_secondary` is then never anything but -1.
  SecondaryArena arena;
  int last_secondary = -1;
  /// The step in progress, so push() can record which process created the secondary. Points at
  /// the caller's StepReport, which outlives every push within the step.
  const StepReport<real_t>* report;

  /// Where the two non-track dispositions are recorded. See EmitterBooks.
  EmitterBooks books{};

  /// Seat scheduler: the first granted place of this step, how many it has, and how many tracks it has
  /// wanted to make. Unused, and zero, when `out` appends.
  int grant_first = 0, granted = 0, born = 0;
  int place1 = 0, place2 = 0, place3 = 0;  ///< flowing: where the later children are, the first at `grant_first`
  /// The parent's `user_data` when that is a host's mark (kHostMark), and that flag.
  unsigned int mark = 0u, mark_flag = 0u;

  /// Called by every kernel that builds an emitter: what its children take from their parent, and, for
  /// a stepping kernel, the seats that launch item `item` was granted.
  __device__ void adopt(const TrackState<real_t>& parent, int item = -1) {
    mark_flag = parent.flags & kHostMark;
    mark = (kFullTrackState && mark_flag != 0u) ? parent.user_data : 0u;
    if (out.grants.counted() && item >= 0) {
      grant_first = out.grants.first_of(item);
      granted = out.grants.granted_to(item);
    }
  }

  /// The step made more tracks than it was granted seats. NOTHING of it may stand: `give_back` empties
  /// the seats it did fill and marks the parent, which has not been written, with the number it needs; the
  /// step is then taken again with that many, and is the same step because its random numbers are
  /// named by the track's key and step number. The ledgers of tracks not made (`books`) have been
  /// written, which is right once: the second launch is given none.
  __device__ bool short_of_seats() const { return out.grants.counted() && born > granted; }
  __device__ int place_of(int k) const {
    if (!out.grants.flowing()) { return out.grants.seat(grant_first + k); }
    return k == 0 ? grant_first : k == 1 ? place1 : k == 2 ? place2 : place3;
  }
  __device__ void give_back(int own, bool filed) {
    for (int k = 0; k < granted; ++k) { out.species[place_of(k)] = kFreeSeat; }
    const int need = (born < kSeatNeedMask) ? born : kSeatNeedMask;
    out.species[own] = (out.species[own] & (kSeatSpeciesMask | kSeatCaptain)) | (need << kSeatNeedShift);
    if (filed && out.grants.books != nullptr) { atomicAdd(&out.grants.books->fault, 1); }
    // Of a flowing launch the overflow counts the tracks that stayed in their old seats.
    if (out.grants.flowing()) { atomicAdd(out.overflow, 1); }
#ifdef G4GPU_SEATS_SABOTAGE
    if (lose_now(out.grants.books, 5)) { out.species[own] = kFreeSeat; }
#endif
  }

  /// The global time a secondary created by this step starts at: the POST-step point's.
  ///
  /// `parent_time + true_length/pre_step_velocity`, which is exactly what
  /// `TrackState::advance` adds to the parent after the step. With no step report - the emitter
  /// allows a null one - there is no step length to time, so the answer is the parent's clock,
  /// which is also what a zero-length step gives.
  __host__ __device__ real_t post_step_time() const {
    if (report == nullptr) { return parent_time; }
    return parent_time
           + TrackState<real_t>::step_delta_time(report->true_length, parent_velocity);
  }

  /// A NUCLEUS, which is the one secondary whose species does not say what it is.
  ///
  /// Every other `push` argument is a complete particle: `kElectron` is an electron. A recoil
  /// nucleus is (Z, A), and `particle_type_of_nucleus` answers with one of five species that
  /// carry their own definition - proton, deuteron, triton, He3, alpha - or with `kGenericIon`,
  /// which does not: `particle_def(kGenericIon)` is G4GenericIon's 938.2723 MeV placeholder.
  /// So the nuclide has to travel with the track, and this overload is the only thing that puts
  /// it there.
  ///
  /// A separate entry point rather than two more parameters on `push`, because every caller
  /// that emits something other than a nucleus would then have to pass two zeros - and one that
  /// forgot would be emitting an ion with no nuclide, which is a massless nucleus and therefore
  /// a particle with beta exactly 1. `step_hadron` refuses a zero `ion_za` by name for the same
  /// reason, so a track that got here without one is loud rather than fast.
  __device__ int push_nucleus(int z, int a, const Vec3<real_t>& dir, real_t ekin, int event_id) {
    return push(particle_type_of_nucleus(z, a), dir, ekin, event_id, ion_za_of(z, a));
  }

  /// @param za the nuclide, for a `kGenericIon`; zero for everything else. Defaulted so that
  ///        every existing call site - a delta ray, a brems photon, a decay product that is not
  ///        a nucleus - is unchanged.
  __device__ int push(ParticleType type, const Vec3<real_t>& dir, real_t ekin,
                      int /*event_id*/, unsigned short za = 0) {
    SpeciesDisposition disp = species_disposition(type);
    if (books.refuse_strange && disp == SpeciesDisposition::kStepped
        && (is_strange_charged_track(type) || is_strange_neutral_track(type))
        // P23c: the anti-neutron and the four anti-nuclei share the group kernels but are not
        // the sixteen this knob was made to refuse; it leaves them on tracks.
        && type != ParticleType::kAntiNeutron && !is_light_anti_ion(type)
        // P31: nor the eta and the eta_prime, which share the neutral group kernel.
        && type != ParticleType::kEta && type != ParticleType::kEtaPrime) {
      disp = SpeciesDisposition::kRefused;  // see EmitterBooks::refuse_strange
    }
    if (disp != SpeciesDisposition::kStepped) {
      if (disp == SpeciesDisposition::kCounted) {  // NOLINT - see SpeciesDisposition
        // A neutrino IS a secondary of this step as far as Geant4 is concerned, so it
        // consumes a child index - which keeps the RNG keys of its siblings the same whether
        // or not this transport chooses to materialise it - and it is counted in
        // GetNumberOfSecondariesInCurrentStep. It is not put in the arena, because the arena
        // holds (buffer, slot) pairs pointing at real tracks and there is no track. That
        // makes the count larger than the chain for a step that emits one, which is the same
        // relationship an arena overflow already produces and is documented at SecondaryArena.
        ++child_count;
        if (books.carried_away != nullptr) {
          atomicAdd(&books.carried_away[event], static_cast<double>(ekin));
        }
        if (books.carried_by_type != nullptr) {
          atomicAdd(&books.carried_by_type[static_cast<int>(type)], 1);
        }
        return -1;
      }
      // Refused. Counted under its own species so the report can name it, and NOT counted as
      // a secondary, because the honest statement is that this step's product does not exist
      // here rather than that it exists and was mislaid.
      if (books.refused_by_type != nullptr) {
        atomicAdd(&books.refused_by_type[static_cast<int>(type)], 1);
      }
      if (books.refused_energy != nullptr) {
        atomicAdd(&books.refused_energy[static_cast<int>(type)], static_cast<double>(ekin));
      }
      return -1;
    }
    TrackState<real_t> t{};
    t.species = type;
    t.ion_za = za;
    t.pos = pos;
    t.dir = dir;
    t.ekin = ekin;
    t.volume = volume;
    t.event = event;
    t.msc_tlimit = real_t(0);
    t.msc_tlimitmin = real_t(0);
    t.rng_key = child_rng_key(parent_key, parent_step, child_count++);
    t.step = 0u;
    t.begin(pos, dir, ekin, volume, parent_key,
            (report != nullptr) ? report->process : ProcessId::fNotDefined, post_step_time(),
            parent_weight);
    t.flags |= kBornInEngine | mark_flag;
    if (kFullTrackState) { t.user_data = mark; }
    int slot = -1;
    if (out.grants.counted()) {
      const int k = born++;
      if (k >= granted) { return -1; }
      if (out.grants.flowing()) {
        slot = atomicAdd(out.count, 1);
        if (slot >= out.capacity) {
          granted = k;  // these it has, and `born` goes on counting what it needs
          return -1;
        }
        (k == 0 ? grant_first : k == 1 ? place1 : k == 2 ? place2 : place3) = slot;
      } else {
        slot = out.grants.seat(grant_first + k);
      }
    } else {
      slot = out.next_place(event);
      if (slot < 0) { return slot; }
    }
    out.check_alive(t);
    out.put(slot, t);
    if (out.grants.counted()) { out.species[slot] = static_cast<int>(type) | kSeatNew; }
#ifdef G4GPU_SEATS_SABOTAGE
    if (lose_now(out.grants.books, 3)) { out.species[slot] = kFreeSeat; }
#endif
    if (arena.entry != nullptr) {
      const int at = atomicAdd(arena.cursor, 1);
      if (at < arena.capacity) {
        arena.entry[at] = SecondaryArena::encode(0, slot);
        arena.prev[at] = last_secondary;
        last_secondary = at;
      } else {
        atomicAdd(arena.overflow, 1);
      }
    }
    return slot;
  }
};

}  // namespace g4gpu

