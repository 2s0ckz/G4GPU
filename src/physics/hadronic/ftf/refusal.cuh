// How the FTFP package refuses a sub-case, and why every refusal is a named value.
//
// docs/HADRONIC_PLAN.md section 6 rule 4: a sub-case that is not done is refused with a
// message that names it, at the point it would have been needed. The same argument
// xs/refusal.cuh makes applies here and harder: the natural sentinel for "I could not
// fragment this string" is an empty hadron list, and an empty hadron list is ALSO what
// Geant4 returns when the fragmentation genuinely fails and the caller is expected to retry
// (G4VPartonStringModel::Scatter's `if (strings->empty()) { Success = false; continue; }`).
// So a refusal that returns nothing is indistinguishable from a legitimate retry request, in
// the direction that silently deletes an inelastic interaction.
//
// Every entry names a symbol that exists in 11.1.1, so the message can be grepped for in the
// tree tools/g4src.sh points at.
#pragma once
#include <cstdio>
#include <cstdlib>
#include "core/fatal.hh"

namespace g4gpu::hadronic::ftf {

enum class FtfRefusal : int {
  kNone = 0,

  // ---- not in QBBC, refused by name rather than transcribed ----

  /// G4QGSModel / G4QGSParticipants and everything under parton_string/qgsm/. QBBC registers
  /// no QGSP builder - G4HadronInelasticQBBC gives FTFP the whole range above 3 GeV - so the
  /// quark-gluon-string model is not a gap in this port, it is out of scope. It is named here
  /// because G4GeneratorPrecompoundInterface::Propagate has a QGS *arm* which a wounded
  /// nucleus with off-shell nucleons selects (docs/RISK.md V50), and this package's hand-over
  /// has to say which arm it meant.
  kQGSModel,

  /// G4FTFTunings tune 1..9 (`baryon-tune2022-v0`, `pion-tune2022-v0`,
  /// `combined-tune2022-v0` and six dummies). Selectable only by the two UI commands
  /// `/process/had/models/ftf/selectTuneBy{Index,Name}`, and
  /// G4FTFTunings::fApplicabilityOfTunes is `{1,0,0,0,0,0,0,0,0,0}`, so
  /// GetIndexTune's scan over i = 1..9 finds nothing switched on and returns 0 for every
  /// projectile at every energy. ref/oracle/ftf_lund_params.csv dumps all ten states, so
  /// this is measured and not assumed. Tune 0 - the default set, which IS the tuned set,
  /// since every default comes from G4HadronicDeveloperParameters::SetDefault - is ported in
  /// full.
  kFtfTuneNonDefault,

  /// G4CRCoalescence. `G4HadronicParameters::EnableCRCoalescence()` is false by default, so
  /// G4TheoFSGenerator::ApplyYourself never constructs it. Dumped in
  /// ref/oracle/ftf_lund_params.csv.
  kCRCoalescence,

  /// G4QuasiElasticChannel. G4TheoFSGenerator's `theQuasielastic` is null unless
  /// SetQuasiElasticChannel is called, and no QBBC builder calls it for the FTFP model
  /// (G4HadronicBuilder and G4FTFBuilder construct G4TheoFSGenerator and set only the
  /// transport, the high-energy generator and the fragmentation). So the quasi-elastic
  /// branch of ApplyYourself is unreachable in QBBC and is refused rather than transcribed.
  kQuasiElasticChannel,

  // ---- species this package cannot be asked about ----

  /// A hyper-nucleus or anti-hyper-nucleus projectile - `IsHypernucleus()` /
  /// `IsAntiHypernucleus()`. P3 refuses the same path on the de-excitation side
  /// (docs/PORTED.md 2.1.3) and P1 does not transport one, so there is nothing downstream
  /// that could receive the lambda. G4TheoFSGenerator has a dummy elastic branch for one
  /// below 100 MeV and G4VPartonStringModel::Scatter has a whole residual-legality table for
  /// the projectile's lambdas; neither is ported.
  kHyperNucleus,

  /// A charm or bottom HADRON as the projectile. `EnableBCParticles` is 1 in 11.1.1, so QBBC
  /// does register FTFP_BERT for b- and c-hadrons, and G4TheoFSGenerator returns the primary
  /// unchanged below 100 MeV for one. They are reachable only as the projectile of a beam
  /// this port has no species for (P1's refused set), so the projectile case is refused.
  /// NOTE that charm and bottom hadrons as *products* are NOT refused: ProbCCbar = 2e-4 and
  /// ProbBBbar = 5e-5 in 11.1.1, so SampleQuarkFlavor draws a c or a b from the vacuum at
  /// that rate and G4HadronBuilder's substitution tables are reachable. They are ported.
  kHeavyFlavourProjectile,

  /// The Glauber-Gribov hadron-nucleon cross section under G4FTFParameters refused the
  /// projectile. It was raised for G4HadronNucleonXsc's two unported branches -
  /// HyperonNucleonXscNS for an s/c/b hyperon and SCBMesonNucleonXscNS for an s/c/b meson - and
  /// both are written now (P11c and P23b), so nothing in 11.1.1's dispatcher can raise it. The
  /// value stays because an enumerator's number is what a refused oracle row carries, and the
  /// xs-level reason is still carried alongside in FtfParameters::xs_refused.
  kHadronNucleonXscRefused,

  /// A projectile G4FTFParameters::InitForInteraction has no arm for and whose cross section
  /// came out zero, which its last `if (Xtotal == 0.0)` block silently replaces with a
  /// PROTON's. The port reports instead: substituting a proton for an unknown projectile is
  /// exactly the kind of plausible answer docs/HADRONIC_PLAN.md section 6 rule 4 forbids.
  kUndefinedProjectileNucleonAssumed,

  // ---- parts of the model not finished ----

  /// G4FTFModel::GetStrings failed to produce any string. Since P11b this is a RUN-TIME
  /// outcome and no longer "not written": ftf_model.cuh has the impact-parameter sampling,
  /// ReggeonCascade, PutOnMassShell, ExciteParticipants, BuildStrings and GetResiduals, and
  /// `FtfModelReport` says WHICH of them gave up. The value is kept because
  /// G4VPartonStringModel::Scatter treats an empty string vector as a retry request, and a
  /// retry that can never succeed has to be distinguishable from one that can.
  /// AdjustNucleons is the one method under GetStrings that is still not written; it has its
  /// own value below.
  kFtfModelGetStrings,

  /// G4FTFAnnihilation. WRITTEN since P11b (`ftf/annihilation.cuh`): all four channels, the
  /// nine-by-two weight table and the additional string. The value is kept for the one case
  /// Geant4 itself cannot answer - a target that is neither a nucleon nor a Delta, which its
  /// `isUnknown` branch reports to G4cout and then continues with unscaled cross sections. That
  /// continuation is reported as `kUndefinedProjectileNucleonAssumed` instead; this value is
  /// unused and is not removed, because an enumerator's numeric value is what the oracle rows
  /// of a refused case carry.
  kFtfAnnihilation,

  /// G4FTFModel::AdjustNucleons and its three algorithm methods
  /// (`AdjustNucleonsAlgorithm_beforeSampling`, `_Sampling`, `_afterSampling`), which run
  /// INSTEAD of ReggeonCascade and PutOnMassShell when `HighEnergyInter` is false - i.e. when
  /// the projectile's lab momentum per nucleon is below `LowEnergyLimit` = 1 GeV/c. The only
  /// projectile QBBC gives FTFP below that momentum is an anti-baryon, which
  /// `G4HadronicBuilder::BuildFTFP_BERT(..., bert=false)` registers at every energy; every
  /// other beam enters FTFP at 3 GeV kinetic energy and is far above it. WRITTEN since P11c
  /// (`ftf/adjust_nucleons.cuh`), together with the low-energy arm of `GetResiduals`, so the
  /// sub-GeV anti-nucleon arm runs; the value is kept because an enumerator's number is what
  /// the oracle rows of a refused case carry, and because the hypernucleus branch of the
  /// projectile residual's mass still reports - as `kHyperNucleus`, not here.
  kAdjustNucleons,

  /// G4GeneratorPrecompoundInterface::PropagateNuclNucl, which G4TheoFSGenerator calls instead
  /// of Propagate whenever the high-energy generator has a PROJECTILE nucleus. WIRED since
  /// P11c: P6's `preco::propagate_nucl_nucl_residuals` and `preco::make_coalescence` were
  /// already written, and `ftf_propagate_nucl_nucl` calls them behind the same `__noinline__`
  /// the hadron arm uses. The value is kept because an enumerator's number is what the oracle
  /// rows of a refused case carry, and because P6's own anti-nucleus and hypernucleus arms of
  /// that function are still refused - they report through `GeneratorRefusal` and not here.
  kPropagateNuclNucl,

  /// G4DecayStrongResonances (`G4TheoFSGenerator::theDecay`), the path taken when EVERY nucleon
  /// of the target was hit, i.e. when there is no residual nucleus left to de-excite. Reachable
  /// for hydrogen and the lightest targets. It decays the strong resonances among the
  /// secondaries instead of propagating them, and it is a different class in a different
  /// module; approximating it with Propagate would hand a zero-nucleon nucleus to P6.
  kDecayStrongResonances,

  /// An anti-NUCLEUS projectile (baryon number < -1). G4FTFModel::Init builds an ordinary
  /// G4Fancy3DNucleus and then calls `G4Nucleon::SetParticleType(G4AntiProton...)` on every
  /// nucleon of it. P9's `bic::Nucleon` has no anti-nucleon types - and
  /// bic/nucleus/nucleus_model.cuh refuses anti-nuclei by name for exactly this reason - so the
  /// re-typing has nothing to write into. NO LONGER RAISED since P11c: the re-typing happens
  /// after `Init`, so the nucleus is the same object either way and the only thing the
  /// anti-species changes downstream is the PDG code the SPLITABLE carries. A flag on the model
  /// workspace and a sign at the one place the splitable is made replace it, and the four
  /// anti-nuclei QBBC constructs build their strings. They still stop at the hand-over, on P6's
  /// own `GeneratorRefusal::anti_nucleus`. docs/RISK.md V117. An anti-NUCLEON (baryon number -1)
  /// was never refused here: it needs no projectile nucleus at all.
  kAntiNucleusProjectile,

  /// G4Fancy3DNucleus / G4NuclearFermiDensity / G4FermiMomentum / G4Nucleon, the nucleus
  /// model this package shares with the binary cascade. P9 owns it (bic/nucleus/).
  ///
  /// NO CONTRACT HEADER IS WRITTEN HERE, deliberately: the only consumer of the nucleus in
  /// FTFP is G4FTFModel::GetStrings, and that is not written either, so a
  /// `nucleus_interface.cuh` in this package would be a declaration with no caller and no
  /// test - and it would be the SECOND guess at P9's interface, to be reconciled with the
  /// first at integration. When GetStrings is written it needs `GetNucleus`, `StartLoop`,
  /// `GetNextNucleon`, `GetMassNumber`, `GetCharge`, `GetOuterRadius` and `DoLorentzBoost`
  /// from `G4V3DNucleus`, plus `G4Nucleon`'s position, momentum, mass and hit state, and
  /// those are the names to write the thin header against.
  kNucleusModelNotBound,

  /// G4DiffractiveSplitableHadron's kinky-string arm and G4FTFParameters' Pt2Kink. Pt2kink is
  /// set to 0 in the G4FTFParameters constructor with the comment "To switch off kinky
  /// strings (bad results obtained with 6.0*GeV*GeV)", so no run reaches it; the zero is
  /// carried and the arm refused.
  kKinkyStrings,

  /// A DiQuark - AntiDiQuark pair handed to G4HadronBuilder::Build, which dispatches it to
  /// Barion() and throws "Illegal quark content as input" there. Reachable in Geant4 only by
  /// calling Build directly with two diquarks, which no caller does: Splitup dispatches on
  /// DecayIsQuark, and both DiQuarkSplitup arms build from a quark pair. A kernel cannot
  /// throw, so it is reported.
  kHadronBuilderIllegalContent,

  /// G4VLongitudinalStringDecay::SetMinimalStringMass's two "Illegal quark content as input"
  /// exceptions - two partons of the same sub-type with the same sign, or of different
  /// sub-types with opposite signs.
  kIllegalPartonPair,

  /// A SHORT-LIVED product whose `G4SampleResonance::GetMinimumMass` the oracle could not
  /// answer for - `ftf_hadrons.csv` writes -1 where `IsShortLived()` is true and
  /// `GetDecayTable()` is null, because that function dereferences the decay table with no
  /// null check and Geant4 would crash. The only such particles are the diquarks, and
  /// G4ExcitedStringDecay::FragmentStrings resamples the mass of every short-lived product
  /// without that check either, so it is safe there only because a diquark is never a
  /// fragmentation product. Reported instead of assumed.
  kResonanceMinimumMassMissing,

  /// A hadron PDG code that the Meson / Baryon tables or G4HadronBuilder produced and
  /// data/ftf_hadrons.hh does not carry. In Geant4 FindParticle returns a null pointer and
  /// every caller has a branch for it; here the code is reported so that a missing table row
  /// cannot look like a legitimate null.
  kUnknownHadronCode,

  // ---- capacities, every one of them ----

  /// More hadrons from one string than the port's per-string list holds.
  kStringHadronCapacity,
  /// More strings from one interaction than the port's string list holds.
  kStringCapacity,
  /// More than 350 final states in SplitLast's FS_LeftHadron / FS_RightHadron / FS_Weight.
  /// Geant4 clamps NumberOf_FS to 349 with a JustWarning and keeps going; the port reports
  /// and clamps identically, so the numbers still match and the event is flagged.
  kFinalStateCapacity,
  /// More wounded nucleons than the hand-over's WoundedNucleus holds.
  kWoundedNucleonCapacity,

  // ---- loop guards, which in Geant4 are warnings and here are reports ----

  /// G4VPartonStringModel::Scatter's 1000 attempts exhausted. Geant4 raises a JustWarning and
  /// returns the primary unchanged as a single kinetic track; the port does the same and says
  /// so, because "the primary, unchanged" is also a legitimate elastic-looking final state.
  kScatterAttemptsExhausted,
  /// G4LundStringFragmentation::Loop_toFragmentString's StringLoopInterrupt (1000) attempts,
  /// or its inner 1000-iteration fragmentation loop.
  kFragmentLoopExhausted,
  /// G4ExcitedStringDecay::FragmentStrings' 100 attempts, or EnergyAndMomentumCorrector's 500
  /// scale iterations without reaching |Scale - 1| <= 1e-5.
  kEnergyCorrectorFailed,

  // ---- the shared decay engine, P9d's bic/kinetic_decay.cuh (P11d part 2) ----

  /// A string product that Geant4 WOULD decay - `G4ParticleDefinition::IsShortLived()` is true
  /// for it, from `data/ftf_hadrons.hh`, which is the oracle's own dump of the flag - and whose
  /// PDG code P9d's generated table does not carry, so `bic::kinetic_decay_knows` is false. The
  /// engine would leave such a track alone and only set `unknown_species`, which is NOT a
  /// refusal there (see `kDecayEngineUnknownSpecies`'s note below), so it has to be caught
  /// BEFORE the pass or it becomes a silently skipped decay.
  ///
  /// MEASURED: the only two codes in this class are `-3314` and `-3324`, anti-Xi(1530)- and
  /// anti-Xi(1530)0. That is not a sample - `G4HadronBuilder::Meson`/`Barion` were enumerated
  /// over every flavour, both signs, both spins and the mixing draw swept, and the builder can
  /// return 27 short-lived codes of which 25 are in P9d's 126-species closure and these two are
  /// not. Their rate is **0 of 161,568 string products over 14,000 events** on the seven
  /// configurations of docs/HADRONIC_PLAN.md 9.3, because an anti-Xi* needs an anti-strange
  /// diquark. The refusal carries the code in `FtfApplyReport::decay_refused_pdg`. Widening
  /// P9d's table is one line in its extractor's `kSeeds` and is P9d's call, not this package's.
  kDecayEngineUnknownSpecies,

  /// `bic::decay_kinetic_tracks` reported something it could not do: `list_full` (the decayed
  /// list outgrew `kMaxTracks`), `too_many_daughters`, `below_threshold` (Pmx would have thrown
  /// after 10,000 resamplings) or `phase_space_failed`. Which one is in
  /// `FtfApplyReport::decay`, and the code that caused it in `decay_refused_pdg`.
  ///
  /// `KineticDecayRefusal::unknown_species` is deliberately NOT in this list. The engine sets it
  /// for ANY code its table lacks, including codes Geant4 never decays: eta' (331), Omega-
  /// (3334), the anti-Xi pair and the charm and bottom hadrons all have `IsShortLived() == false`
  /// in 11.1.1 - read off the `G4ParticleDefinition` constructor arguments, where the flag is
  /// the second `false` - so `G4DecayKineticTracks` leaves them alone too and nothing is missed.
  /// eta' alone is 17 of 161,568 products (0.011%), all on a pion beam, so treating that flag as
  /// a refusal would refuse one FTFP event in several hundred for nothing. The flag is kept in
  /// the report for a test to read and `kDecayLeftShortLived` below is what actually catches a
  /// decay that did not happen.
  kDecayEngineRefused,

  /// A track that is STILL short-lived after the pass. Geant4 leaves such a track in the list -
  /// `G4DecayKineticTracks` only nulls a parent's slot when daughters came back - so this is
  /// reachable in 11.1.1 by a resonance whose total actual width evaluates to zero (every
  /// channel closed at its sampled mass) or whose channel search falls off the end
  /// (G4KineticTrack.cc:575, a `G4cerr` and `return 0`). P9d's contract header records both,
  /// and neither sets a flag the caller can read, so the only sound test is to ask again.
  /// Whatever the cause, handing a resonance to `G4GeneratorPrecompoundInterface` is what P6
  /// refuses as `short_lived_track`, so it is named here instead, with its code.
  kDecayLeftShortLived,
};

__host__ __device__ inline const char* ftf_refusal_name(FtfRefusal r) {
  switch (r) {
    case FtfRefusal::kNone: return "(none)";
    case FtfRefusal::kQGSModel: return "G4QGSModel / G4QGSParticipants";
    case FtfRefusal::kFtfTuneNonDefault: return "G4FTFTunings tune index != 0";
    case FtfRefusal::kCRCoalescence: return "G4CRCoalescence";
    case FtfRefusal::kQuasiElasticChannel: return "G4QuasiElasticChannel";
    case FtfRefusal::kHyperNucleus: return "a hyper-nucleus or anti-hyper-nucleus projectile";
    case FtfRefusal::kHeavyFlavourProjectile: return "a charm or bottom hadron projectile";
    case FtfRefusal::kHadronNucleonXscRefused:
      return "G4HadronNucleonXsc refused the projectile (see FtfParameters::xs_refused)";
    case FtfRefusal::kUndefinedProjectileNucleonAssumed:
      return "G4FTFParameters::InitForInteraction's `Xtotal == 0` nucleon substitution";
    case FtfRefusal::kFtfModelGetStrings: return "G4FTFModel::GetStrings";
    case FtfRefusal::kFtfAnnihilation: return "G4FTFAnnihilation";
    case FtfRefusal::kAdjustNucleons:
      return "G4FTFModel::AdjustNucleons (Plab/nucleon below 1 GeV/c)";
    case FtfRefusal::kAntiNucleusProjectile: return "an anti-nucleus projectile";
    case FtfRefusal::kPropagateNuclNucl:
      return "G4GeneratorPrecompoundInterface::PropagateNuclNucl";
    case FtfRefusal::kDecayStrongResonances: return "G4DecayStrongResonances";
    case FtfRefusal::kNucleusModelNotBound:
      return "G4Fancy3DNucleus (P9's bic/nucleus/) is not bound";
    case FtfRefusal::kKinkyStrings: return "G4FTFParameters::Pt2Kink / a kinky string";
    case FtfRefusal::kHadronBuilderIllegalContent:
      return "G4HadronBuilder::Barion: Illegal quark content as input";
    case FtfRefusal::kIllegalPartonPair:
      return "G4VLongitudinalStringDecay::SetMinimalStringMass: Illegal quark content";
    case FtfRefusal::kResonanceMinimumMassMissing:
      return "G4SampleResonance::GetMinimumMass for a short-lived particle with no decay table";
    case FtfRefusal::kUnknownHadronCode: return "a PDG code absent from data/ftf_hadrons.hh";
    case FtfRefusal::kStringHadronCapacity: return "hadrons-per-string capacity";
    case FtfRefusal::kStringCapacity: return "strings-per-interaction capacity";
    case FtfRefusal::kFinalStateCapacity: return "SplitLast's 350 final states";
    case FtfRefusal::kWoundedNucleonCapacity: return "wounded-nucleon capacity";
    case FtfRefusal::kScatterAttemptsExhausted:
      return "G4VPartonStringModel::Scatter's 1000 attempts";
    case FtfRefusal::kFragmentLoopExhausted:
      return "G4LundStringFragmentation::Loop_toFragmentString's loop limits";
    case FtfRefusal::kEnergyCorrectorFailed:
      return "G4ExcitedStringDecay::EnergyAndMomentumCorrector";
    case FtfRefusal::kDecayEngineUnknownSpecies:
      return "a short-lived code absent from bic/im_r/decay_tables.hh (anti-Xi(1530))";
    case FtfRefusal::kDecayEngineRefused:
      return "bic::decay_kinetic_tracks (see FtfApplyReport::decay)";
    case FtfRefusal::kDecayLeftShortLived:
      return "G4KineticTrack::Decay left a resonance undecayed";
  }
  return "(unknown)";
}

/// The host-side end of a refusal, for a table builder or a test. Device callers read the
/// field; nothing in this package returns a plausible number in place of one.
inline void ftf_fatal_if_refused(FtfRefusal r, const char* where) {
  if (r != FtfRefusal::kNone) {
    std::fprintf(stderr, "FATAL: %s: FTFP refuses %s\n", where, ftf_refusal_name(r));
    g4gpu::seats::leave(1);
  }
}

}  // namespace g4gpu::hadronic::ftf
