// Single-step physics for the track-parallel scheduler.
//
// Restructured from "follow one track to
// completion" into "advance one track by one step". That is what removes the per-thread
// secondary stack and the loop-carried state that drove register pressure to 108 in the
// thread-per-event kernel.
#pragma once
#include "core/step_report.cuh"
#include "core/track_buffer.cuh"
#include "data/materials.cuh"
#include "geometry/navigator.cuh"
#include "geometry/safety.cuh"
#include "physics/em/electron_processes.cuh"
#include "physics/em/fluctuation.cuh"
#include "physics/em/ion_fluctuation.cuh"
#include "physics/em/hadron_delta.cuh"
#include "physics/em/hadron_range.cuh"
#include "physics/em/nuclear_stopping.cuh"
#include "physics/em/coulomb_scattering.cuh"
#include "physics/em/wentzel_msc.cuh"
#include "physics/em/gamma_processes.cuh"
#include "physics/em/klein_nishina.cuh"
#include "physics/em/annihilation.cuh"
#include "physics/em/pair_production.cuh"
#include "physics/em/urban_msc.cuh"
#include "physics/decay/decay.cuh"
#include "physics/hadronic/neutron_general_xs.cuh"
#include "physics/hadronic/wiring.cuh"
#include "physics/scene.cuh"
#include "render/trajectory.cuh"

namespace g4gpu {

/// `G4CoulombScattering::PostStepDoIt`, applied to a track. The wiring half of P14's model.
///
/// Called from `step_lepton` and `step_hadron` on the POST-step state, which is what
/// `G4VEmProcess::PostStepDoIt` reads: `G4Step::UpdateTrack` has already run, so
/// `track.GetKineticEnergy()` is the energy after the continuous loss. Written once for both
/// because the sequence is the same and the ORDER inside it is Geant4's.
///
/// THE INTEGRAL-CROSS-SECTION REJECTION IS HERE AND IT IS NOT OPTIONAL.
///
/// `G4CoulombScattering::InitialiseProcess` calls `SetCrossSectionType(fEmIncreasing)` when
/// MscThetaLimit is pi (G4CoulombScattering.cc:102), which it is in option0. So
/// `G4VEmProcess::PostStepDoIt` runs
///
///     const G4double lx = std::max(GetCurrentLambda(finalT, logFinalT), 0.0);
///     if(preStepLambda*G4UniformRand() >= lx) { return &fParticleChange; }
///
/// - the mean free path was drawn with the cross section at the START of the step and the
/// interaction is then thrown away with probability `1 - lx/preStepLambda`, which makes the
/// effective rate the cross section at the step's END. Without it a charged hadron that lost a
/// lot of energy over a long step would scatter at the wrong rate, and the rate would be wrong
/// in the direction of too many scatters. `hadronic/process.cuh::integral_xs_rejects` is the
/// same mechanism for the hadronic processes.
///
/// For a muon, a hadron and its antiparticle the pre-step value is Geant4's cached one since P52
/// (`em/hadron_lambda.cuh`), which matters: the type says the cross section rises with energy and it
/// falls, so the cached value is BELOW the true one and no rejection can make that up. An e+- above
/// 100 MeV still draws with the model at the step's own energy.
///
/// @param xs_at_step_start the cross section the step's interaction length was drawn with,
///        1/mm - `preStepLambda`.
/// @param xs_post `lx`, where the caller reads it from the process's lambda table (P52: a muon or a
///        hadron, `em::HadronLambdaTables::coul_post`). Negative: the model at the energy now.
template <typename real_t, typename Rng, typename Emitter>
__host__ __device__ __noinline__ void coulomb_apply(const Scene<real_t>& s, TrackState<real_t>& p,
                                     ParticleType type, int mat, real_t xs_at_step_start,
                                     Rng& rng, Emitter& em, real_t& edep,
                                     StepReport<real_t>& rep,
                                     real_t xs_post = real_t(-1)) {
  const data::Material<real_t>& mm = s.materials[mat];
  // One value, used as `cutEnergy` in SetupTarget and as the recoil threshold: in 11.1.1 they
  // are literally the same cuts vector, the PROTON's, because the process declares
  // SetSecondaryParticle(G4Proton::Proton()). See em/coulomb_scattering.cuh's file header.
  const real_t cut = em::coulomb_secondary_cut(s.range_cut);

  const real_t xs_now =
      (xs_post >= real_t(0))
          ? xs_post
          : em::coulomb_xs_per_volume(mm, type, p.ekin, cut, real_t(-1), real_t(-1));
  // Geant4's own test, including its direction at equality.
  if (xs_at_step_start * rng.uniform() >= xs_now) { return; }

  // The element from the model's selector (V1051). Only a species with the process gets here: e+- and the
  // five rows of `hadron_coul_row`.
  const em::EmElementSelectors<real_t>& els = element_selectors(s);
  const bool lep = (type == ParticleType::kElectron || type == ParticleType::kPositron);
  const auto r = em::coulomb_fire(mm, type, p.ekin, p.dir, cut, rng,
                                  lep ? els.coul_lepton[type == ParticleType::kPositron ? 1 : 0][mat]
                                      : els.coul_hadron[em::hadron_coul_row(type)][mat]);
  if (!r.fired) { return; }

  p.dir = r.dir;
  p.ekin = r.final_t;
  // ProposeLocalEnergyDeposit AND ProposeNonIonizingEnergyDeposit, with the same value: a
  // sub-threshold nuclear recoil is entirely non-ionizing, so a scorer that separates the two
  // sees it there. G4Step::GetNonIonizingEnergyDeposit is part of edep, not additional to it.
  if (r.edep > real_t(0)) {
    if (p.volume >= 0 && s.geometry.volumes[p.volume].score_index >= 0) { edep += r.edep; }
    rep.non_ionizing += r.edep;
  }
  if (r.emit_ion) {
    em.pos = p.pos;
    em.volume = p.volume;
    em.event = p.event;
    // Hydrogen recoils as a proton and is transported; everything heavier maps to
    // `kGenericIon`, which has no kernel, so `BufferEmitter::push` counts it by name with its
    // kinetic energy. That is a hole in the answer with a number attached rather than a silent
    // drop - see EmitterBooks::refused_energy, which P8 added for exactly this shape of
    // secondary.
    em.push_nucleus(r.ion_z, r.ion_a, r.ion_dir, r.ion_ekin, p.event);
  }
}

/// Z of the atom a photon converts on or scatters coherently from: `SelectTargetAtom` of
/// G4PairProductionRelModel, `SelectRandomAtom` of G4LivermoreRayleighModel, both of them the model's
/// G4EmElementSelector (docs/RISK.md V1051). `__noinline__` to keep the photon kernel's registers out of it (V210).
template <typename real_t>
__host__ __device__ __noinline__ int gamma_element(const Scene<real_t>& s, int mat, real_t e, bool pair,
                                                   real_t u) {
  const em::EmElementSelectors<real_t>& els = element_selectors(s);
  const int ie = (pair ? els.conv[mat] : els.rayl[mat]).select(e, log(e), u);
  return static_cast<int>(s.materials[mat].z[ie] + real_t(0.5));
}

/// THE ION'S URBAN MSC IS LIVE. It was written and oracled by P14b and then held off for a
/// whole package by a compiler rather than by the physics: docs/RISK.md V63 is the wall, and
/// V65 is the translation-unit split that took it down.
///
/// Every piece of physics below is transcribed and checked: `tests/test_ion_msc.cu` compares it
/// against `ref/oracle/ion_msc_{step,limit,sample}.csv` - the transport mean free path to
/// 6.9e-16 over 1,200 points, the step limit and both path conversions to exactly 0 over 750
/// rows, the angle within 3.4 sigma at chi2/bin 2.18 over 300 cells of 400,000 draws - and
/// `tests/test_step_hadron.cu` runs it on the DEVICE, host against device to 1.06e-13 over 900
/// steps, with `tests/test_ion_transport.cu` stepping an alpha, a deuteron, a triton, He3 and
/// an oxygen recoil to a stop through it.
///
/// WHAT HELD IT OFF. `src/host/transport_run.cu` instantiated all eighteen stepping kernels in
/// one translation unit, and with this branch live ptxas died there with
/// `0xC0000005 (ACCESS_VIOLATION)`, deterministically, in every one of the nine arrangements
/// V63 tried - none of which was a fault in the physics or in the register budget, and one of
/// which compiled and then faulted on the device in a way that could not be localised. There is
/// now one translation unit per kernel, so the five species Geant4 scatters by Urban - alpha,
/// He3, deuteron, triton, GenericIon - are five units of their own, each compiling in about 90
/// seconds, which is the shape V55's one-kernel reproducer always compiled in.
///
/// WHAT THE SUBSTITUTION COST, measured with the flag true rather than asserted. The step count
/// is the sensitive end and the dose is the insensitive one, and the order of the three is the
/// lesson: alpha 200 MeV 16.5 steps -> 16.0, deuteron 50 MeV 14.5 -> 14.0, He3 20 MeV 3.5 ->
/// 3.0, O16 20 MeV 1.6 -> 1.0 with the total path length unmoved to 4e-7 and the proton
/// bit-identical; `facrange*max(range, lambda0)` exceeds the whole remaining range in 436 of 450
/// oracle cells, so Geant4's model mostly declines to shorten an ion's step where the
/// substituted one shortened it; and example B1's stage-1 alpha at 840 MeV over 500,000 events
/// moves from 12,313.6 +/- 13.0 nGy to what docs/RISK.md V66 records, against Geant4's 12,336.9
/// +/- 13.0. B1's scoring volume is 12 cm wide and multiple scattering moves a track sideways.
///
/// Keep the Urban code out of the kernel body all the same. The three `urban_hadron_*` functions
/// below are entered once per step each and everything they need is computed inside them; their
/// shared header says why, and that reason did not go away with the split.
constexpr bool kUrbanIonMscWired = true;

/// THE ELECTRON'S `extremesmallstep` BRANCH. docs/RISK.md V62 found it missing from the lepton
/// path and left it off; V66 decides it by measurement, and this comment carries the numbers.
///
/// `G4UrbanMscModel::SampleCosineTheta` has a sub-case for a step shorter than
/// `tsmall = min(tlimitmin, lambdalimit)`: it evaluates theta0 at `tsmall` and scales it by
/// `sqrt(t/tsmall)`, and sixteen lines further down it takes the tail parameter `u` from
/// `log(tsmall/lambda0)` rather than from `log(tau)`. Both halves are in
/// `em::urban_sample_cos_theta` and have been since P14b generalised it; what the lepton path
/// lacked was the THRESHOLD, which it passed as zero.
///
/// It is reachable for an electron. `ComputeTlimitmin` gives `0.87*Z23*stepmin`, about 2.3e-4 mm
/// for a 1 MeV electron in water against `lambdalimit`'s 1 mm, and steps that short happen at
/// the end of a range, which is where most of the dose is.
///
/// THE THRESHOLD IS THE ONE THE TRACK CARRIES and that is the whole correctness of the branch.
/// `p.msc_tlimitmin` is written by `urban_step_limit` at the first step and after each boundary
/// and held for every step in between, exactly as Geant4 holds its member; a tlimitmin
/// recomputed at the sampling site would be a different number wherever the branch actually
/// fires, which is many steps after the last refresh. See `em::urban_t_small`.
///
/// WHAT IT COSTS, which is why V62 could leave it off and V66 could not. Five seeds of example
/// B1's 2,000,000-event gamma gate with this constexpr the only difference: the dose moves by at
/// most 0.0023 pGy and by -0.00036 +/- 0.00053 on the mean of the five, against the 0.87 pGy that
/// each run's own rms gives it, so the port reads 1.25138 sigma from Geant4 before and 1.25195
/// after. The branch fires on about one lepton step in 10^5 - B1's track-step count moves by tens
/// out of 26 million - and the stage-1 alpha row does not move to any printed digit even though
/// every delta ray an 840 MeV alpha makes is stepped here. The kernel is 3024 bytes of frame,
/// 84/32 of spill and 255 registers either way. So V62's "it moves every lepton number" is true,
/// the gate is NOT bit-identical across this flag, and the size of it is the seventh digit.
///
/// The threshold x1000 - same seed, same binary but this one unit - moves the dose 27 times as
/// far, to 425.828 pGy and 1.26693 sigma, which is how it is known that the gate can see this
/// code at all and that the small number above is the physics rather than a measurement asleep.
constexpr bool kLeptonExtremeSmallStep = true;

/// URBAN'S STEP FOR A HEAVY PARTICLE IS THREE `__noinline__` FUNCTIONS AND THE KERNEL BODY
/// HOLDS ONLY THE CALLS, BECAUSE OTHERWISE ptxas DIES SOONER. docs/RISK.md V55 and V63.
///
/// Inlined at the call site, the Urban branch put the sampler, the Zeff coefficients and five
/// more expansions of the ion's energy machinery - `energy_from_range_for` and `dedx_for`
/// inline `G4ionEffectiveCharge` and its correction for a real ion - into thirteen
/// `run_step_hadron` instantiations, and `transport_run.cu` ended in
///
///     ptxas warning : Stack size for entry function 'run_step_hadron<double, 13, ...>'
///                     cannot be statically determined
///     Internal error
///     nvcc error   : 'ptxas' died with status 0xC0000005 (ACCESS_VIOLATION)
///
/// in three minutes, against the same file at 2a6b379 which grinds for twenty-four and
/// succeeds. Species 13 is `kGenericIon`, and 12, 16 and 17 - He3, deuteron, triton - appear in
/// the same warnings: the Urban kernels and only those, so the message named the culprit. The
/// failure is deterministic - the same source twice dies at the same four minutes - and it is a
/// CLIFF rather than a slope: neighbouring arrangements of the same code fall on either side of
/// it for no reason visible in the source. docs/RISK.md V63 has the seven builds it took to
/// find a shape on the right side, and the two theories they killed.
///
/// What survives, and the rule for anyone editing this: **keep the Urban code out of the kernel
/// body.** The three functions below are entered once per step each; everything they need -
/// the Zeff coefficients, the mean free path, the range-table lookups - is computed inside
/// them. None is on the lepton path, which is the point of their being separate functions
/// rather than `__noinline__` on the shared ones: an inlining boundary changes which
/// multiply-adds nvcc contracts, and the electron's last bits are B1's gamma gate.
///
/// `ComputeTruePathLengthLimit`'s fMinimal branch, and the transport mean free path it needs.
/// @p tlimit is the state the track carries; see `em::kMscAtBoundary`.
/// @return the msc step limit, and lambda0 for the two calls below.
template <typename real_t>
struct UrbanHadronLimit {
  real_t t_msc;
  real_t lambda0;
};

template <typename real_t, typename Rng>
__host__ __device__ __noinline__ UrbanHadronLimit<real_t> urban_hadron_limit(
    const data::Material<real_t>& mm, const ParticleDef<real_t>& pd, real_t kinetic,
    real_t range, real_t safety, real_t t_path, bool msc_on, Rng& rng, real_t& tlimit) {
  // The transport mean free path, EVALUATED AND NOT LOOKED UP. No ion has a cross-section
  // table: `G4VMscModel::GetParticleChangeForMSC` builds one only for a particle under 1 GeV
  // not named GenericIon, and `SetForceBuildTable` is called nowhere in 11.1.1, so
  // `GetTransportMeanFreePath` falls through to `CrossSectionPerVolume` at the energy asked
  // for. See `em::urban_heavy_lambda`.
  //
  // The charge is the BARE one from the definition - 2 for an alpha, Z for a recoil ion - and
  // not the effective charge. `G4UrbanMscModel::SetParticle` reads `GetPDGCharge()/eplus` when
  // the track starts and never refreshes it, unlike `G4VEnergyLossProcess`, which refreshes
  // `chargeSqRatio` from the model on every step under `if(isIon)`. So the same ion scatters
  // with Z and loses energy with q_eff(E).
  UrbanHadronLimit<real_t> out{geom::kInfinity<real_t>(), real_t(0)};
  out.lambda0 = em::urban_heavy_lambda(mm, kinetic, pd.mass, pd.charge);
  if (msc_on) {
    // COMPUTED FROM Zeff AND NOT READ OFF `s.msc`, though the electron's table holds exactly
    // these numbers for exactly these materials: `build_urban_table` fills it by calling this
    // same function, so the values are bit-identical (tests/test_ion_msc.cu section 8 asserts
    // that on every field of every material), and computing drops both a global load whose
    // struct is not 16-byte-regular and the ion's dependence on a LEPTON table being present,
    // which `Scene` does not promise.
    const em::UrbanCoeffs<real_t> uc = em::urban_coeffs(mm);
    out.t_msc = em::urban_step_limit_heavy(uc, out.lambda0, em::kFacRangeMuHad<real_t>(),
                                           kinetic, pd.mass, range, safety, t_path, rng,
                                           tlimit);
  }
  return out;
}

/// `ComputeGeomPathLength`, with the lambda lookup its general branch needs:
///
///     rfin = max(currentRange - tPathLength, 0.01*currentRange)
///     lambda1 = GetTransportMeanFreePath(particle, GetEnergy(particle, rfin, couple))
///
/// The 1% floor is what keeps a step that consumes the whole range from asking for the mean
/// free path at zero energy.
template <typename real_t>
__host__ __device__ __noinline__ real_t urban_hadron_geom_path(
    const Scene<real_t>& s, const data::Material<real_t>& mm, const em::SteppedHadron<real_t>& h,
    int mat, real_t lambda0, real_t range, real_t t_step, real_t kinetic,
    em::MscStep<real_t>& st) {
  real_t lam_rfin = real_t(-1);
  const real_t rfin = fmax(range - t_step, real_t(0.01) * range);
  const real_t e_rfin = s.hadron_range->energy_from_range_for(mm, h, mat, rfin, kinetic);
  if (e_rfin > real_t(0)) {
    lam_rfin = em::urban_heavy_lambda(mm, e_rfin, h.def.mass, h.def.charge);
  }
  return em::urban_geom_path(t_step, lambda0, range, lam_rfin, kinetic, h.def.mass, st);
}

/// What `G4WentzelVIModel` takes at the mean of the energies before and after a true path @p t: that energy, the
/// largest angle of multiple scattering there and the transport mean free path. Asked for only at t > 0.1 lambda - a
/// muon below 10 MeV in lead, any species at its end - once for the whole step and, where a face cuts it, again
/// for the part (V1056). Out of line for the reason `urban_hadron_geom_path` is.
template <typename real_t>
__host__ __device__ __noinline__ void wentzel_hadron_mean(
    const Scene<real_t>& s, const data::Material<real_t>& mm, const em::SteppedHadron<real_t>& h,
    ParticleType type, int mat, real_t range, real_t t, em::WentzelMscState<real_t>& st) {
  const real_t e1 = (range > t)
                        ? s.hadron_range->energy_from_range_for(mm, h, mat, range - t, st.pre_kin_energy)
                        : real_t(0);
  st.eff_kin_energy = real_t(0.5) * (e1 + st.pre_kin_energy);
  st.cos_tet_max_nuc =
      em::wentzel_cos_tet_max_nuc(particle_def<real_t>(type), st.eff_kin_energy, mm.inv_a23, real_t(-1));
  st.lambda_eff = s.wv_lepton->hadron.lambda_at(type, mat, st.eff_kin_energy);
}

/// The displacement of multiple scattering, only as far as the post-step safety allows, exactly as
/// G4VMultipleScattering::AlongStepDoIt has it: shift fully if it fits, scale it down to the safety if it does
/// not, and drop it if there is no room at all.
template <typename real_t>
__host__ __device__ inline void msc_displace(const Scene<real_t>& s, TrackState<real_t>& p, const Vec3<real_t>& d) {
  const real_t r2 = d.x * d.x + d.y * d.y + d.z * d.z;
  if (!(r2 > em::kGeomMin<real_t>() * em::kGeomMin<real_t>())) { return; }
  const real_t disp_r = sqrt(r2);
  const real_t post_safety = real_t(0.99) * geom::compute_safety(s.geometry, p.volume, p.pos);
  if (disp_r <= post_safety) {
    p.pos = p.pos + d;
  } else if (post_safety > em::kGeomMin<real_t>()) {
    p.pos = p.pos + (post_safety / disp_r) * d;
  }
}

/// `SampleScattering`, with the post-step energy it samples at.
///
/// Its first four lines replace the pre-step energy with a post-step one in three bands of
/// tPathLength/currentRange (0.05 = dtrl, then 0.01), which is `em::urban_scatter_energy` - and
/// both of the table lookups that needs are here rather than at the call site. The MEAN loss
/// reaches it and not the fluctuated one, for the reason step_lepton gives: Geant4 samples
/// scattering in `G4VMultipleScattering::AlongStepDoIt`, which runs before the energy-loss
/// process's.
///
/// @return the new direction. The displacement is not returned because it is identically zero:
///         `MuHadLateralDisplacement` is false, which `ref/oracle/ion_msc_sample.csv` confirms
///         on all 300 of its rows.
template <typename real_t, typename Rng>
__host__ __device__ __noinline__ Vec3<real_t> urban_hadron_scatter(
    const Scene<real_t>& s, const data::Material<real_t>& mm, const em::SteppedHadron<real_t>& h,
    int mat, real_t lambda0, const Vec3<real_t>& dir, real_t step_len, real_t geom_step,
    real_t range, real_t e_before, Rng& rng) {
  const em::UrbanCoeffs<real_t> uc = em::urban_coeffs(mm);
  const real_t e_scat = em::urban_scatter_energy(
      e_before, step_len, range,
      s.hadron_range->energy_from_range_for(mm, h, mat, fmax(range - step_len, real_t(0)),
                                            e_before),
      s.hadron_range->dedx_for(mm, h, mat, e_before));
  const real_t lam_scat = (e_scat > real_t(0))
                              ? em::urban_heavy_lambda(mm, e_scat, h.def.mass, h.def.charge)
                              : real_t(-1);
  const auto sc = em::urban_sample_scattering<real_t, Rng>(
      mm, uc, lambda0, dir, step_len, geom_step, e_scat, e_before,
      em::kHadronLateralDisplacement<real_t>(), h.def.mass, h.def.charge, false,
      em::kTlimitMinMinimal<real_t>(), rng, lam_scat);
  return sc.dir;
}

/// Advances one photon by a single step.
/// @param edep energy deposited in the scoring volume by this step, MeV
/// @param rep what the step did, beyond depositing energy: the true path length, the process
///        that ended it, the material, the safety. See core/step_report.cuh. Every field on it
///        is a value this function already computes; nothing here is calculated for its sake.
/// @param had P19: the hadronic wiring, for `photonNuclear`, and since P21 for the state of
///        `G4GammaGeneralProcess` - whose zones decide whether Rayleigh is in the sum and whose
///        table 9 is zone 2's photo-nuclear share. Null - the default, and what
///        `src/host/b1_gpu_sched.cu` passes - is a photon with no nuclear process and no general
///        process, Rayleigh at every energy: this function exactly as it was before P19.
/// @param queued set true when the step ended in a photo-nuclear interaction, which goes to
///        `HadronicWiring::emx_queue` and is applied by `run_emextra_drain`. The caller must
///        then neither append the photon nor call the step hook - see `step_hadron`'s own
///        `queued`, which this is the same contract as.
/// @return true if the photon is still alive and should be requeued
template <typename real_t, typename Rng, typename Emitter>
__host__ __device__ inline bool step_gamma(const Scene<real_t>& s, TrackState<real_t>& p, Rng& rng,
                                           Emitter& em, real_t& edep, StepReport<real_t>& rep,
                                           vis::TrajectoryBuffer traj = vis::no_capture(),
                                           const had::HadronicWiring<real_t>* had = nullptr,
                                           bool* queued = nullptr) {
  edep = real_t(0);
  rep = StepReport<real_t>{};
  const Vec3<real_t> pos_before = p.pos;
  if (queued != nullptr) { *queued = false; }
  if (p.volume == geom::kOutsideWorld) { return false; }

  if (p.ekin < em::kPhotonAbsorbCut<real_t>()) {
    rep.material = geom::material_at(s.geometry, p.volume, p.pos);
    rep.status = StepStatus::fStopAndKill;
    rep.process = ProcessId::fBelowTrackingCut;
    if (s.geometry.volumes[p.volume].score_index >= 0) { edep = p.ekin; }
    return false;
  }

  const int mat = geom::material_at(s.geometry, p.volume, p.pos);
  rep.material = mat;
  // P21: THE GENERAL PROCESS'S ZONES DECIDE WHETHER RAYLEIGH IS IN THE SUM.
  // `G4GammaGeneralProcess` sums `sigR` into zones 0 and 1 only, so from 2 m_e up a QBBC photon
  // never Rayleigh-scatters - 0 of forty million first interactions at 1.5 MeV in water and in
  // bone in the running Geant4, where the cross section's share is 17,293 and 30,846 of them
  // (docs/RISK.md V208, V223). The general process's state is the wiring's, so a null `had` -
  // `src/host/b1_gpu_sched.cu`'s call - keeps P1's photon, Rayleigh at every energy, which is
  // `/process/em/UseGeneralProcess false`.
  const bool general_on =
      (had != nullptr && had->gamma_general == had::GammaGeneralProcess::kOn);
  const auto xs =
      em::gamma_macroscopic_xs(s.materials[mat], p.ekin,
                               s.processes.photoelectric ? s.photoelectric : nullptr,
                               s.processes.rayleigh ? s.rayleigh : nullptr,
                               s.processes.compton, s.processes.pair_production, general_on);

  int next_volume = geom::kOutsideWorld;
  const real_t d_boundary =
      geom::step_to_boundary(s.geometry, p.volume, p.pos, p.dir, next_volume);

  // ---- `photonNuclear`: the fifth term of `G4GammaGeneralProcess`'s total (P19), and in zone 2
  //      table 9's share of it (P21).
  //
  // NOT A FIFTH COMPETITOR WITH A LENGTH OF ITS OWN. Inside the general process there is one
  // summed cross section, one interaction length and one selection uniform, and this photon's
  // step already has exactly that shape - so the photo-nuclear term is added to the total the
  // length is drawn from and given the TOP slice of the selection uniform, which is where
  // `G4GammaGeneralProcess::PostStepDoIt` puts it in zone 2 (`q > P9`).
  //
  // ZONE 2, GENERAL PROCESS ON: TABLE 9, NOT THE CROSS SECTION (P21, docs/RISK.md V209). The
  // general process applies `1 - P9(E)`, its 51-node linear table, where P19 applied
  // sigN/(total + sigN) - 16% apart at 22 MeV in bone, and the running Geant4 follows the table.
  // So the photon goes to a nucleus exactly when `q > P9`, the comparison `case 2` makes on the
  // same uniform, and the photo-nuclear part of the total is the one the table implies,
  // `xs.total/P9 - xs.total`: the EM rate stays the models' (P1's direct evaluation - Geant4's is
  // its own tables 6-8, which this port does not read; docs/RISK.md has the measurement) and the
  // nuclear share is Geant4's. Nothing is evaluated in the data store per step any more.
  //
  // ZONE 3, AND ANY ENERGY WITH THE GENERAL PROCESS OFF: P19's sigN from the store, its slice
  // a conversion in zone 3 (V207) and photonNuclear with the process off.
  //
  // AND WHEN THERE IS NO TERM THIS STEP IS THE STEP WITHOUT ONE, TO THE BIT. The total is the
  // same double (`xs.total`, not `xs.total + 0` nor `xs.total / 1`), the length uniform is the
  // same draw, and the selection is P1's own `select_gamma_process` on the same uniform. No
  // uniform is added anywhere. `tests/test_emextra_transport.cu` asserts it on the device below
  // 2 m_e and in water below table 9's last 1.0 node, 11.08 MeV.
  //
  // THE ZONE AND THE THRESHOLDS ARE TESTED HERE, INLINE, before either `__noinline__` function
  // is called. A call out of this 255-register kernel saves and restores what is live around it
  // - which the first version of P19 paid on EVERY photon step, below 2 m_e included, for a
  // function that returned zero without evaluating anything (docs/RISK.md V210). Table 9's
  // threshold is its last leading node of exactly 1.0, the store's is the material's; below
  // either, the answer is known without a call.
  //
  // P26: THE GENERAL PROCESS'S OWN TABLES, WHEN THEY ARE THIS RUN'S. `TotalCrossSectionPerVolume`
  // reads the zone's total off LambdaGeneral0/2/6/10 (zone 0 adding the photoelectric model's
  // lambda) and `PostStepDoIt` walks ProbGeneral1, 3, 4, 7-9, 11-13 on one uniform - tables built
  // from the sub-processes' own lambda tables, off the models at the photon's energy by up to
  // 0.57% in zone 0, 0.38% at 1.2 MeV, 0.93% across the giant resonance (docs/RISK.md V225 and
  // P26's entry). They are read only for the configuration they were built for: the general
  // process on, all four EM processes present, and photonNuclear in the run if it was in the
  // tables. Anything else - and G4GPU_GAMMA_GENERAL_TABLES=0 at upload - is P1's models and P21's
  // table 9 below, unchanged.
  const had::GammaGeneralTable9<real_t>* gg = general_on ? had->emextra.p9 : nullptr;
  const bool read_tables =
      gg != nullptr && gg->read_tables != 0 && gg->t[0] != nullptr && s.processes.compton
      && s.processes.pair_production && s.processes.photoelectric && s.processes.rayleigh
      && s.photoelectric != nullptr && s.rayleigh != nullptr
      && (had->photon_nuclear || gg->built_with_nuclear == 0);
  const int gg_zone = read_tables ? had::gamma_general_zone<real_t>(p.ekin) : -1;
  had::GammaGeneralRead<real_t> gg_read{};
  if (read_tables) { gg_read = had::gamma_general_read<real_t>(*gg, gg_zone, mat, p.ekin); }
  const had::GammaNuclearSlot gn_slot =
      (!read_tables && had != nullptr && had->photon_nuclear)
          ? had::gamma_nuclear_slot<real_t>(had->gamma_general, p.ekin)
          : had::GammaNuclearSlot::kAbsent;
  real_t p9 = real_t(1);
  real_t sig_n = real_t(0);
  if (gn_slot == had::GammaNuclearSlot::kPhotoNuclear && general_on) {
    const had::GammaGeneralTable9<real_t>* t9 = had->emextra.p9;
    if (t9 != nullptr && p.ekin > t9->threshold[mat]) {
      p9 = had::gamma_general_p9<real_t>(*t9, mat, p.ekin);
    }
  } else if (gn_slot != had::GammaNuclearSlot::kAbsent
             && p.ekin > had::emextra_threshold<real_t>(had->emextra,
                                                        had::kGammaNuclearThreshold, mat)) {
    sig_n = had::photon_nuclear_xs<real_t>(had->emextra, had->gamma_general, mat,
                                           s.materials[mat], p.ekin);
  }
  const real_t xs_total = read_tables           ? ((gg_zone == 0) ? gg_read.lambda + xs.photoelectric
                                                                  : gg_read.lambda)
                          : (p9 < real_t(1))    ? xs.total / p9
                          : (sig_n > real_t(0)) ? xs.total + sig_n
                                                : xs.total;

  const real_t s_int =
      (xs_total > real_t(0)) ? -log(rng.uniform()) / xs_total : geom::kInfinity<real_t>();

  // Streaming to the boundary counts as one step; the photon is requeued.
  if (s_int >= d_boundary) {
    rep.true_length = d_boundary + geom::kPushDistance<real_t>();
    rep.status = StepStatus::fGeomBoundary;
    rep.process = ProcessId::fTransportation;
    p.pos = p.pos + (d_boundary + geom::kPushDistance<real_t>()) * p.dir;
    traj.add(pos_before, p.pos, ParticleType::kGamma, p.event, p.rng_key);
    p.volume = geom::resolve_after_step(s.geometry, next_volume, p.pos);
    return p.volume != geom::kOutsideWorld;
  }

  // A discrete process fired, so the step ended on physics rather than on geometry. Which one
  // is recorded in each branch below rather than from `proc` here, because a branch can be
  // skipped when its data table is absent and the one that actually ran is what a stepping
  // action must be told about.
  rep.true_length = s_int;
  rep.status = StepStatus::fPostStepDoItProc;
  p.pos = p.pos + s_int * p.dir;
  traj.add(pos_before, p.pos, ParticleType::kGamma, p.event, p.rng_key);
  em.pos = p.pos;
  em.volume = p.volume;
  em.event = p.event;

  // THE SELECTION UNIFORM, drawn here exactly where P1 drew it. With no photo-nuclear term the
  // walk is P1's function on it, unchanged; with one, the EM walk is entered with the product
  // against the larger total only if `q` falls below the photo-nuclear slice.
  const real_t q_sel = rng.uniform();
  em::GammaProcess proc = em::GammaProcess::kNone;
  bool to_nucleus = false;
  if (read_tables) {
    // P26: `PostStepDoIt`'s switch on the zone, every comparison the source's
    // (`had::gamma_general_select`). Zone 2's last arm is photonNuclear when it is a sub-process,
    // and its P9 is what the queue entry's cross section and table 9's edge count read below.
    // Zone 3's last arm is the photo-nuclear share 11.1.1 gives to conversion (V207), counted.
    bool zone3_slice = false;
    proc = had::gamma_general_select<real_t>(gg_read, gg_zone, xs_total, xs.photoelectric, q_sel,
                                             had->photon_nuclear, to_nucleus, zone3_slice);
    if (gg_zone == 2) { p9 = gg_read.p2; }
    if (zone3_slice && had->emx_stats != nullptr) {
      atomicAdd(&had->emx_stats[had::kEmxZone3Conversion], 1ull);
    }
  } else if (p9 < real_t(1)) {
    // ZONE 2: `case 2` of `PostStepDoIt`, whose EM arms all test `q <= P7/P8/P9` and whose
    // photonNuclear arm is what is left - `q > P9` - on the same `q`. Below it `q * xs_total` is
    // `q/P9` of the EM total, uniform over it, and P1's walk splits it by the models' shares; a
    // product a rounding residue over the EM total takes the walk's last slice
    // (`em::gamma_walk_last_slice`).
    to_nucleus = (q_sel > p9);
    if (!to_nucleus) { proc = had::select_gamma_process_at<real_t>(xs, q_sel * xs_total); }
  } else if (sig_n > real_t(0)) {
    const real_t r_sel = q_sel * xs_total;
    if (r_sel >= xs.total) {
      if (gn_slot == had::GammaNuclearSlot::kConversion) {
        // ZONE 3: THE PHOTO-NUCLEAR SLICE BELONGS TO CONVERSION. Table 14 is table 13 in QBBC,
        // the photonNuclear branch tests the complement of the one that just failed, and the
        // `else` gives the share to `theConversionEE` (emextra_wiring.cuh's header; docs/RISK.md
        // V207). The pair block below draws its own target atom and sampling, exactly as for a
        // conversion selected from the EM share.
        proc = em::GammaProcess::kPair;
        // Counted, because it is the finding: every one of these is a photon QBBC would have
        // put on a nucleus had table 14 been `sigM/sum`. One atomic on a rare branch.
        if (had->emx_stats != nullptr) {
          atomicAdd(&had->emx_stats[had::kEmxZone3Conversion], 1ull);
        }
      } else {
        to_nucleus = true;  // the general process off: photonNuclear is a competitor
      }
    } else {
      proc = had::select_gamma_process_at<real_t>(xs, r_sel);
    }
  } else {
    proc = em::select_gamma_process(xs, q_sel);
  }
  if (to_nucleus) {
    // `G4GammaGeneralProcess::SelectHadProcess` - `photonNuclear`'s PostStepDoIt, which is
    // `G4HadronicProcess`'s and runs in `run_emextra_drain` with the models (docs/RISK.md V188).
    // The photon leaves this kernel through the queue; its energy and direction are unchanged,
    // because a photon has no along-step physics. The entry's cross section is the photo-nuclear
    // part of the total its length was drawn from.
    rep.process = ProcessId::fPhotoNuclear;
    const int slot = s.geometry.volumes[p.volume].score_index;
    const real_t sig_n_total = read_tables       ? xs_total * (real_t(1) - p9)
                               : (p9 < real_t(1)) ? xs_total - xs.total
                                                  : sig_n;
    // TABLE 9's EDGE, counted (P21): a photon put on a nucleus at or below the material's
    // threshold, where the data store's cross section is exactly zero and the general process's
    // linear table is not. `run_emextra` applies it as Geant4 does, on the first element.
    if (p9 < real_t(1) && had->emx_stats != nullptr
        && !(p.ekin > had::emextra_threshold<real_t>(had->emextra, had::kGammaNuclearThreshold,
                                                     mat))) {
      atomicAdd(&had->emx_stats[had::kEmxTable9Edge], 1ull);
    }
    if (had->emx_queue.items != nullptr
        && had::enqueue_interaction<real_t>(
               had->emx_queue, p, had::InteractionKind::kInelastic, ParticleType::kGamma, rep,
               edep, p.ekin, pos_before, p.dir, p.volume, slot,
               static_cast<unsigned int>(em.child_count), had::emitter_last_secondary(em),
               rep.status, sig_n_total, had::InteractionBucket::kPhotoNuclear,
               had::InelasticModel::kNone)) {
      if (had->emx_stats != nullptr) { atomicAdd(&had->emx_stats[had::kEmxQueued], 1ull); }
      if (queued != nullptr) { *queued = true; }
      return false;
    }
    // A full (or absent) queue - a tripwire, see `emx_queue`'s bound. The conservative
    // disposal every P15 refusal uses: the photon is killed with its energy deposited here,
    // and both halves of the ledger say so.
    had::book_refusal<real_t>(had->books, had::HadronicRefusal::kInelasticQueueFull, p.ekin);
    had::book_refusal<real_t>(had->books, had::HadronicRefusal::kPhotoNuclear, p.ekin);
    rep.status = StepStatus::fStopAndKill;
    if (slot >= 0) { edep = p.ekin; }
    p.ekin = real_t(0);
    return false;
  }

  if (proc == em::GammaProcess::kCompton) {
    rep.process = ProcessId::fCompton;
    const auto r = em::sample_klein_nishina<real_t>(
        p.ekin, p.dir, rng, em, p.event, em::kElectronTrackingCut<real_t>(), real_t(1e-6));
    if (s.geometry.volumes[p.volume].score_index >= 0) { edep = r.local_deposit; }
    if (!r.gamma_survives) { return false; }
    p.ekin = r.gamma_energy;
    p.dir = r.gamma_dir;
    return true;
  }

  if (proc == em::GammaProcess::kRayleigh && s.rayleigh != nullptr) {
    rep.process = ProcessId::fRayleigh;
    // Coherent: the photon is redirected, no energy transferred, nothing deposited.
    const int z = gamma_element(s, mat, p.ekin, false, rng.uniform());
    p.dir = data::sample_rayleigh_direction(z, p.ekin, p.dir, rng);
    return true;
  }

  if (proc == em::GammaProcess::kPhotoelectric && s.photoelectric != nullptr) {
    rep.process = ProcessId::fPhotoelectric;
    // Weighted by the photoelectric cross sections at the energy: G4LivermorePhotoElectricModel asks the
    // material and not the couple, so it is the one model here without a selector.
    const data::Material<real_t>& mm = s.materials[mat];
    const real_t target = rng.uniform() * xs.photoelectric;
    real_t acc = real_t(0);
    int z = static_cast<int>(mm.z[0] + real_t(0.5));
    for (int i = 0; i < mm.n_elements; ++i) {
      z = static_cast<int>(mm.z[i] + real_t(0.5));
      acc += mm.n_atoms[i] * data::photoelectric_xs_per_atom(*s.photoelectric, z, p.ekin);
      if (acc >= target) { break; }
    }
    const auto r = data::sample_photoelectric(*s.photoelectric, z, p.ekin, p.dir, rng);
    if (s.geometry.volumes[p.volume].score_index >= 0) { edep = r.local_deposit; }
    if (r.electron_produced) {
      em.push(ParticleType::kElectron, r.electron_dir, r.electron_ekin, p.event);
    }
    return false;  // photon absorbed
  }

  {
    rep.process = ProcessId::fGammaConversion;
    const int zp = gamma_element(s, mat, p.ekin, true, rng.uniform());
    const auto pr = em::sample_pair_production<real_t>(p.ekin, p.dir, zp, rng,
                                                      s.materials[mat].radiation_length);
    if (!pr.ok) {
      if (s.geometry.volumes[p.volume].score_index >= 0) { edep = p.ekin; }
      return false;
    }
    em.push(ParticleType::kElectron, pr.electron_dir, pr.electron_ekin, p.event);
    em.push(ParticleType::kPositron, pr.positron_dir, pr.positron_ekin, p.event);
  }
  return false;  // photon consumed
}

/// Advances one electron or positron by a single step. A positron that falls below the
/// tracking cut emits its two annihilation photons before dying.
///
/// MULTIPLE SCATTERING IS TWO MODELS HERE, SPLIT BY ENERGY AT `em::kMscEnergyLimit()`.
/// `G4EmStandardPhysics::ConstructProcess` (11.1.1, lines 179-183 and 199-203) builds one
/// `G4UrbanMscModel` and one `G4WentzelVIModel` per lepton, calls
/// `msc1->SetHighEnergyLimit(MscEnergyLimit())` and `msc2->SetLowEnergyLimit(MscEnergyLimit())`
/// and hands both to `G4EmBuilder::ConstructElectronMscProcess`, which registers them on one
/// `G4eMultipleScattering` in that order. `G4EmModelManager::SelectModel` then resolves an
/// energy through `G4RegionModels::SelectIndex`:
///
///     G4int idx = nModelsForRegion;
///     do {--idx;} while (idx > 0 && e <= lowKineticEnergy[idx]);
///
/// - a `<=` against the second model's low edge, so **at exactly 100 MeV the model is Urban**
/// and WentzelVI starts strictly above it. The same `SelectIndex` decides the Seltzer-Berger /
/// relativistic bremsstrahlung split at 1 GeV, which is why `use_rel` below is also a strict
/// `>`. The model is chosen once per step from the PRE-step energy and both halves of the step
/// - the limit and the sampling - belong to it, which is what `wv_msc` is.
///
/// @param had P19: the hadronic wiring, for `electronNuclear` / `positronNuclear`. Null - the
///        default, and what `src/host/b1_gpu_sched.cu` passes - is a lepton with no nuclear
///        process, which is this function exactly as it was before P19.
/// @param queued set true when the step ended in a lepto-nuclear interaction; see
///        `step_gamma`'s and `step_hadron`'s, which are the same contract.
template <typename real_t, typename Rng, typename Emitter>
__host__ __device__ inline bool step_lepton(const Scene<real_t>& s, TrackState<real_t>& p, bool is_positron,
                                   Rng& rng, Emitter& em, real_t& edep, StepReport<real_t>& rep,
                                   vis::TrajectoryBuffer traj = vis::no_capture(),
                                   const had::HadronicWiring<real_t>* had = nullptr,
                                   bool* queued = nullptr) {
  edep = real_t(0);
  rep = StepReport<real_t>{};
  const Vec3<real_t> pos_before = p.pos;
  // The pre-step state a lepto-nuclear queue entry carries: `ekin_pre` is ALSO the energy the
  // target is drawn at, because the process is fHadNoIntegral (emextra_wiring.cuh's header).
  const real_t ekin_pre_step = p.ekin;
  const Vec3<real_t> dir_pre_step = p.dir;
  const int volume_pre_step = p.volume;
  if (queued != nullptr) { *queued = false; }
  if (p.volume == geom::kOutsideWorld) { return false; }

  const ParticleType lepton_type =
      is_positron ? ParticleType::kPositron : ParticleType::kElectron;

  // ---- A KINETIC ENERGY PAST THE TOP OF GEANT4'S OWN TABLES IS REFUSED, NOT CLAMPED.
  //
  // This is the shape of docs/RISK.md V64 and the reason it went unseen for so long. The old
  // e+- table stopped at 100 MeV and `lookup` returned its last bin above that, so every
  // electron above 100 MeV was transported as a 100 MeV electron and the difference was
  // deposited nowhere: not locally, not in a secondary, and not in any counter. The table now
  // runs to `G4EmParameters::MaxKinEnergy` - 100 TeV - which is as far as Geant4 goes, and
  // above that there is no Geant4 answer to reproduce. So the track is killed and its energy
  // is BOOKED under its own species, where the refusal ledger already reports the recoil ions
  // `step_hadron` cannot transport. A number in a ledger is a hole in the answer with a size
  // attached; a clamp is a hole with a plausible number in front of it.
  if (s.range_table->above_table(p.ekin)) {
#ifdef __CUDA_ARCH__   // the host copy is tests/test_mfp_energy.cu's (P52), which stays inside the table
    if (em.books.refused_by_type != nullptr) {
      atomicAdd(&em.books.refused_by_type[static_cast<int>(lepton_type)], 1);
    }
    if (em.books.refused_energy != nullptr) {
      atomicAdd(&em.books.refused_energy[static_cast<int>(lepton_type)],
                static_cast<double>(p.ekin));
    }
#endif
    rep.status = StepStatus::fStopAndKill;
    rep.process = ProcessId::fNotDefined;
    return false;
  }

  // ---- P44 (docs/RISK.md V350, V351): THE ONLY LOCAL-DEPOSIT RULE IS GEANT4'S.
  //
  // `G4VEnergyLossProcess::AlongStepDoIt` stops a track in two cases and no third:
  //
  //     if (length >= fRange || preStepKinEnergy <= lowestKinEnergy) { eloss = preStepKinEnergy; ... }
  //     if (finalT <= lowestKinEnergy) { eloss += finalT; finalT = 0.0; }
  //
  // with `lowestKinEnergy` = `LowestElectronEnergy()` = 1 keV for e+- - the tracking cut below
  // and the stopping rule in the continuous loss further down, both already here. Until P44 a
  // third rule stood in front of them: a lepton with less than 10 um of residual range was
  // killed where it stood, before geometry was asked anything (docs/RESULT.md's "absolute range
  // guard", added for an FP32 stall and kept in FP64 for 1.7x). It is not Geant4's and it is not
  // harmless: it is a deposit in the WRONG VOLUME whenever the track is nearer a boundary than its
  // range. In water 10 um is ~22 keV of electron; such an electron born within 10 um of a gas
  // cavity never crosses into it, and the cavity's dose is fed by exactly those crossings (the
  // e- and e+ at 100 keV in an air trapezoid read -1.5% / -1.7%, V341). In a dense scorer the
  // in- and out-crossings it suppresses nearly cancel, which is why water and bone never saw it.
  //
  // What replaces the guard is nothing: a slow electron's last step is taken like any other, its
  // limit is `range` (the step function's `x = range` below finalRange, and Urban's
  // `currentRange < presafety` exit away from a boundary), and `step_len >= range` deposits the
  // remainder at the end of it - in the volume the step ended in. The stall the guard was added
  // for was FP32's `energy_from_range` making no progress; the linear loss and the 1 keV line
  // below are Geant4's own termination and cannot make zero progress in double.
  const int mat0 = geom::material_at(s.geometry, p.volume, p.pos);
  rep.material = mat0;

  const bool below_cut = (p.ekin < em::kElectronTrackingCut<real_t>());
  // ---- end P44
  if (!below_cut) {
    const int mat = mat0;
    const real_t range = s.range_table->lookup(mat, is_positron, p.ekin);

    int next_volume = geom::kOutsideWorld;
    const real_t d_boundary =
        geom::step_to_boundary(s.geometry, p.volume, p.pos, p.dir, next_volume);

    // Discrete delta-ray emission competes with the boundary and the step limits. Geant4
    // splits ionisation the same way: transfers below the production cut are the continuous
    // restricted dE/dx, transfers above it produce a transportable electron. These
    // interaction lengths are *true* path lengths, like every other limit below.
    //
    // ---- P44 (docs/RISK.md V351): THE INTEGRAL APPROACH, `em/lepton_lambda.cuh`. With the tables
    // uploaded (the default; `G4GPU_EM_INTEGRAL=0` leaves `s.lepton_lambda` null and every line
    // below is what it was before P44, uniform for uniform), the three rates are Geant4's
    // `preStepLambda`: eIoni and eBrem from their lambda tables at the majorant energy
    // `ComputeLambdaForScaledEnergy` picks, the annihilation from the model at lambdaFactor*E
    // (fEmDecreasing). Each one is then thinned at the post-step energy below
    // (`integral_accept`), which is `PostStepDoIt`'s first act. The draws are the same three
    // `-log(u)` in the same order, so only the rates differ.
    const em::LeptonLambdaTables<real_t>* const llt = s.lepton_lambda;
    // The energy each majorant was taken at travels with the track (V1065).
    const real_t delta_xs =
        (llt != nullptr) ? llt->ioni_majorant(mat, is_positron, p.ekin, p.mfp_lepton_ioni())
                         : em::delta_ray_xs(s.materials[mat], p.ekin, is_positron);
    const real_t d_delta = (delta_xs > real_t(0)) ? -log(rng.uniform()) / delta_xs
                                                 : geom::kInfinity<real_t>();
    // Bremsstrahlung photon emission is a third discrete competitor.
    const real_t brem_xs =
        (s.brems != nullptr && s.processes.bremsstrahlung)
            ? ((llt != nullptr) ? llt->brem_majorant(mat, is_positron, p.ekin, p.mfp_brem())
                                : s.brems->xs_at(mat, is_positron, p.ekin))
            : real_t(0);
    const real_t d_brem = (brem_xs > real_t(0)) ? -log(rng.uniform()) / brem_xs
                                                : geom::kInfinity<real_t>();
    // A positron can also annihilate in flight (G4eplusAnnihilation), a fourth competitor.
    const real_t annih_xs =
        (is_positron && s.processes.annihilation)
            ? ((llt != nullptr) ? em::annihilation_majorant(s.materials[mat], p.ekin, p.mfp_annihil())
                                : em::annihilation_xs(s.materials[mat], p.ekin))
            : real_t(0);
    // ---- end P44
    const real_t d_annih = (annih_xs > real_t(0)) ? -log(rng.uniform()) / annih_xs
                                                  : geom::kInfinity<real_t>();
    // ---- G4CoulombScattering, a fifth discrete competitor, and ONLY above 100 MeV.
    //
    // THE ENERGY GATE IS THE PROCESS AND NOT A SHORTCUT. `G4EmStandardPhysics` fetches
    // `G4EmParameters::MscEnergyLimit()` once and hands it to the e+- single-scattering model
    // as SetMinKinEnergy, SetLowEnergyLimit AND SetActivationLowEnergyLimit
    // (em/coulomb_scattering.cuh's table), so an electron below 100 MeV has the process on its
    // manager and inactive. Above it, Urban msc stops and WentzelVI plus single scattering take
    // over - the split is in ENERGY, because in option0 MscThetaLimit is pi and the two cover
    // the same angular range.
    //
    // AND THE DRAW IS CONDITIONAL, for the reason `step_hadron`'s decay draw is: below 100 MeV
    // no uniform is consumed, so every existing electron and positron result is unmoved. That
    // is not a small claim for this repository - B1 is a 6 MeV gamma beam whose secondaries
    // never reach 100 MeV, so its dose cannot move at all, and the proton and alpha depth-dose
    // curves are checked to a fraction of a sigma. The port's MSC below 100 MeV is still Urban,
    // which is what Geant4 runs there.
    const real_t coul_xs =
        (s.processes.coulomb_scattering && p.ekin >= em::kMscEnergyLimit<real_t>())
            // Geant4's table, seven nodes a decade and linear between them: off the model it is made of
            // by several per cent between 100 and 139 MeV (P52, docs/RISK.md V1061).
            ? ((llt != nullptr)
                   ? llt->coul_majorant(mat, is_positron, p.ekin, p.mfp_lepton_coulomb())
                   : em::coulomb_xs_per_volume(s.materials[mat],
                                               is_positron ? ParticleType::kPositron
                                                           : ParticleType::kElectron,
                                               p.ekin, em::coulomb_secondary_cut(s.range_cut),
                                               real_t(-1), real_t(-1)))
            : real_t(0);
    const real_t d_coul = (coul_xs > real_t(0)) ? -log(rng.uniform()) / coul_xs
                                                : geom::kInfinity<real_t>();
    // ---- `electronNuclear` / `positronNuclear`, a sixth discrete competitor (P19).
    //
    // LAST ON THE PROCESS MANAGER - `ref/oracle/species_processes.csv` lists it after
    // CoulombScat for both leptons, because `G4EmExtraPhysics` is constructed after
    // `G4EmStandardPhysics` - so it is drawn last here and loses every tie below.
    //
    // AND ONLY ABOVE THE MATERIAL'S THRESHOLD, WHERE THE CROSS SECTION IS NOT ZERO: the draw is
    // conditional inside `emextra_length` for the reason `d_coul`'s is above. Below it every
    // lepton keeps the stream it had before P19 - in B1 that is every electron in water under
    // 7.296 MeV - and with the wiring null (the reference driver) nothing here is even built.
    // The threshold is tested inline first, for the reason `step_gamma` gives for its own: no
    // call out of this kernel below it.
    real_t enuc_xs = real_t(0);
    const real_t d_enuc =
        (had != nullptr && had->electro_nuclear
         && p.ekin > had::emextra_threshold<real_t>(had->emextra, had::kElectroNuclearThreshold,
                                                    mat))
            ? had::emextra_length<real_t>(
                  had->emextra,
                  is_positron ? had::EmExtraProcess::kPositronNuclear
                              : had::EmExtraProcess::kElectronNuclear,
                  mat, s.materials[mat], p.ekin, rng, enuc_xs)
            : geom::kInfinity<real_t>();

    // Continuous-loss step limit, verbatim from
    // G4VEnergyLossProcess::AlongStepGetPhysicalInteractionLength with the G4EmParameters
    // defaults dRoverRange = 0.2 and finalRange = 1 mm (cutAsFinalRange is off, so the
    // production cut does not enter).
    const real_t finR = em::kFinalRange<real_t>();
    const real_t max_step =
        (range > finR) ? range * em::kDRoverRange<real_t>()
                             + finR * (real_t(1) - em::kDRoverRange<real_t>())
                                   * (real_t(2) - finR / range)
                       : range;

    // ---- MULTIPLE SCATTERING: URBAN AT OR BELOW 100 MeV, WENTZELVI ABOVE IT.
    //
    // See the header above this function for the `SelectIndex` semantics that make the split a
    // strict `>`. What the two branches share is the SHAPE - a limit on the true path, a
    // true -> geometric conversion, geometry, the conversion back, then the sampling - and
    // nothing else: Urban fits one deflection to a distribution and WentzelVI walks the step
    // alternating small multiple-scattering sub-steps with explicit single Coulomb scatters.
    //
    // THE BRANCH IS ON ENERGY AND THEREFORE CONSUMES NO UNIFORM BELOW 100 MeV. That is the
    // same claim P8b made for the `G4CoulombScattering` draw above and it matters for the same
    // reason: B1's gate is a 6 MeV gamma beam whose secondaries never reach 100 MeV, so no
    // uniform this branch draws can reach it and the only thing that can move the gate is the
    // dE/dx and range table itself. The Urban side of this function is untouched.
    //
    // Urban's coefficients are read either way, because `uc.doverra` is also the lateral
    // displacement test below.
    const em::UrbanCoeffs<real_t>& uc = s.msc->coeffs[mat];
    const real_t safety = geom::compute_safety(s.geometry, p.volume, p.pos);
    rep.safety = safety;
    // `em::kWentzelLeptonMscWired` is TRUE since P14d, and its own comment says what held it
    // false for a package: the model, its table and this dispatch were all transcribed and
    // tested by P14c, and `transport_run.cu` - one unit with twenty kernels - did not survive
    // ptxas with the branch instantiated. docs/RISK.md V63, V81, V83, and V65 for the split
    // that removed the wall. It stays `if constexpr` below rather than a runtime test, because
    // a runtime `false` leaves every arm in the translation unit and the unit was the thing
    // that died - which is the arrangement the next branch added here will need too.
    const bool wv_msc = em::kWentzelLeptonMscWired && (p.ekin > em::kMscEnergyLimit<real_t>());

    // `currentMinimalStep` as Geant4 hands it to the msc model: the interaction lengths and the ionisation's step
    // limit. Msc is before ionisation in the DoIt order, and `G4ProcessManager::CreateGPILvectors` makes the GPIL
    // order its reverse (V1064; the port had left `max_step` out).
    //
    // ONLY FOR A LIMIT THAT IS NOT RANDOM, which is WentzelVI's. Geant4 carries what is left of an interaction length to the
    // next step; here the lengths are new at every step, and that gives the right rate only while nothing else that ends
    // the step depends on them. Urban's limit is drawn, in Geant4 only where it is shorter than the interaction in front of
    // it: with new lengths every interaction just inside it happens and some just outside as well, 1 to 4% too many
    // (docs/RISK.md V1125). So Urban is asked with `max_step` alone, here and in step_hadron.
    const real_t d_others =
        fmin(fmin(fmin(fmin(d_delta, d_brem), fmin(d_annih, d_coul)), d_enuc), max_step);

    const ParticleDef<real_t> lpd = particle_def<real_t>(lepton_type);
    // `[[maybe_unused]]` on this and the six below, and it is KEPT with
    // `em::kWentzelLeptonMscWired` now true: the attribute says these may be unused in some
    // instantiation, not that they are unused in this one, and building the port with the flag
    // false - which is how V95's before-column was taken - has `if constexpr` discard every
    // arm that reads them again. They are declared here, out of the arms, because the two
    // halves of a WentzelVI step share them.
    [[maybe_unused]] constexpr real_t kCosThetaLim = real_t(-1);  // MscThetaLimit() = pi
    // The cut the msc model is handed is the material's ELECTRON production threshold, which
    // is what `G4WentzelVIModel::ComputeTransportXSectionPerVolume` reads out of
    // `(*currentCuts)[currentMaterialIndex]`. It is NOT the cut the transport mean free path
    // table is built with - that one is zero - and `em/wentzel_msc.cuh`'s header block has
    // why the same model uses two.
    [[maybe_unused]] const real_t msc_cut = s.materials[mat].cut_electron;

    real_t lambda0 = real_t(0);         // Urban's transport mfp at the pre-step energy
    real_t t_msc = geom::kInfinity<real_t>();
    [[maybe_unused]] em::WentzelMscState<real_t> st{};
    [[maybe_unused]] em::WentzelElementXs<real_t> els{};
    if (!wv_msc) {
      lambda0 = s.msc->lambda_at(mat, is_positron, p.ekin);
      t_msc = em::urban_step_limit(uc, lambda0, p.ekin, range, safety, max_step, is_positron, rng,
                                   p.msc_tlimit, p.msc_tlimitmin);
    } else if constexpr (em::kWentzelLeptonMscWired) {
      // OUT OF LINE, and `em/wentzel_msc.cuh`'s block above `wv_lepton_limit` says why: four
      // more inlined copies of this branch is what `transport_run.cu` does not survive.
      //
      // lambda_eff FROM THE TABLE. `G4VMscModel::GetTransportMeanFreePath` reads
      // `xSectionTable` when one exists, and for a particle lighter than 1 GeV that is not
      // GenericIon one always does - which is e- and e+. docs/PORTED.md 4.4 is the general
      // rule and this is the case of it; evaluating the cross section here instead would be
      // 4.3's defect over again, in the quantity that sets the step length.
      t_msc = em::wv_lepton_limit(s.materials[mat], lpd, lepton_type, p.ekin, range, msc_cut,
                                  kCosThetaLim, safety, s.range_cut, d_others,
                                  s.wv_lepton->lambda_at(mat, is_positron, p.ekin), st, els);
    }
    // With MSC off, the step is not limited by scattering and no deflection is applied. The
    // track then travels in a straight line, losing energy continuously - which is what a
    // "no multiple scattering" study means.
    const real_t t_msc_eff = s.processes.multiple_scattering ? t_msc : geom::kInfinity<real_t>();

    // The true path length this step would take if geometry did not interrupt it.
    real_t t_step = fmin(fmin(max_step, t_msc_eff), fmin(fmin(d_delta, d_brem), d_annih));
    t_step = fmin(fmin(fmin(t_step, d_coul), d_enuc), range);

    // The energy left after the whole true step, and the transport mfp that goes with it -
    // both models need one and they ask for different ones. Urban's `ComputeGeomPathLength`
    // wants lambda at the energy of the RESIDUAL RANGE; WentzelVI's wants it at the MEAN of
    // the pre- and post-step energies, and also the nuclear cut-off angle there.
    em::MscStep<real_t> msc_state;
    [[maybe_unused]] real_t e_end = real_t(0);
    [[maybe_unused]] real_t wv_lambda_end = real_t(0);
    [[maybe_unused]] real_t wv_cos_max_end = real_t(0);
    real_t z_step = t_step;
    if (!wv_msc) {
      real_t lambda1 = real_t(-1);
      const real_t rfin = fmax(range - t_step, real_t(0.01) * range);
      const real_t e_rfin = s.range_table->energy_from_range(mat, is_positron, rfin);
      if (e_rfin > real_t(0)) { lambda1 = s.msc->lambda_at(mat, is_positron, e_rfin); }
      z_step = em::urban_geom_path(t_step, lambda0, range, lambda1, p.ekin,
                                   units::electron_mass_c2<real_t>(), msc_state);
    } else if constexpr (em::kWentzelLeptonMscWired) {
      e_end = s.range_table->energy_from_range(mat, is_positron,
                                               fmax(range - t_step, real_t(0)));
      const real_t e_mid = real_t(0.5) * (e_end + p.ekin);
      z_step = em::wv_lepton_geom(
          s.materials[mat], lpd, lepton_type, st, t_step, e_end, e_mid,
          (e_mid > real_t(0)) ? s.wv_lepton->lambda_at(mat, is_positron, e_mid) : real_t(0),
          msc_cut, kCosThetaLim, s.processes.multiple_scattering, wv_cos_max_end,
          wv_lambda_end);
    }

    // Geometry acts on the *geometric* length; a boundary can cut the step short.
    const bool hits_boundary = (d_boundary < z_step);
    const real_t geom_step = hits_boundary ? d_boundary : z_step;

    // ...and the energy loss and scattering act on the true length that corresponds to it.
    real_t step_len = geom_step;
    if (!wv_msc) {
      step_len = em::urban_true_path(geom_step, t_step, msc_state);
    } else if constexpr (em::kWentzelLeptonMscWired) {
      if (s.processes.multiple_scattering) {
        step_len = em::wv_lepton_true(s.materials[mat], lpd, lepton_type, st, els, geom_step,
                                      e_end, wv_lambda_end, wv_cos_max_end, msc_cut,
                                      kCosThetaLim);
      }
    }
    // The true path, not the chord: MSC deflects within the step, so the displacement
    // |pos_after - pos_before| is shorter than the distance the electron actually ran and a
    // LET computed from it would be biased high. This is what G4Step::GetStepLength returns.
    rep.true_length = step_len;

    // A discrete process fires only if it was the limiting true length and geometry did not
    // cut in first.
    const bool annihilates =
        !hits_boundary && (d_annih <= t_step) && (d_annih <= d_brem) && (d_annih <= d_delta);
    const bool emits_brem =
        !hits_boundary && !annihilates && (d_brem <= t_step) && (d_brem <= d_delta);
    const bool emits_delta = !hits_boundary && !annihilates && !emits_brem && (d_delta <= t_step);
    // Coulomb scattering is LAST in the tie order, which is the order `G4EmStandardPhysics`
    // registers the processes in: msc, eIoni, eBrem, (annihilation for e+), then
    // `G4CoulombScattering`. `G4SteppingManager::DefinePhysicalStepLength` keeps the smallest
    // with a strict `<`, so a tie goes to whichever process the manager holds first. A tie
    // between two continuous distributions has probability zero; what the order must not do is
    // fire two processes on one step.
    const bool coulomb_scatters = !hits_boundary && !annihilates && !emits_brem && !emits_delta
                                  && (d_coul <= t_step);
    // PostStepDoIt of the process that won forgets its majorant, whether or not the candidate is accepted below.
    if (annihilates) { p.mfp_annihil() = real_t(-1); }
    if (emits_brem) { p.mfp_brem() = real_t(0); }
    if (emits_delta) { p.mfp_lepton_ioni() = real_t(0); }
    if (coulomb_scatters) { p.mfp_lepton_coulomb() = real_t(0); }
    // And the lepto-nuclear process after all of them, for the order the manager holds them in
    // (see `d_enuc`). The same tie rule, and the same measure-zero event it guards.
    //
    // `enuc_xs > 0` IS NOT REDUNDANT. `d_enuc` is 1e30 with no process, and a lepton in a
    // near-vacuum at a high enough energy has a range - and so a `t_step` - of that order
    // (G4_Galactic's 20 MeV electron range is 6.6e26 mm, docs/RISK.md V84), so the length test
    // alone could name a process that does not exist and dereference a null wiring.
    const bool electro_nuclear = !hits_boundary && !annihilates && !emits_brem && !emits_delta
                                 && !coulomb_scatters && (enuc_xs > real_t(0))
                                 && (d_enuc <= t_step);

    // The same competition, read back out as G4StepPoint::GetProcessDefinedStep would report
    // it. When nothing discrete won, the step was defined along its length by whichever limit
    // was tightest - the continuous-loss limit or multiple scattering - which is exactly the
    // distinction Geant4 draws between fAlongStepDoItProc attributed to eIoni and to msc.
    if (hits_boundary) {
      rep.status = StepStatus::fGeomBoundary;
      rep.process = ProcessId::fTransportation;
    } else if (annihilates) {
      rep.status = StepStatus::fPostStepDoItProc;
      rep.process = ProcessId::fAnnihilation;
    } else if (emits_brem) {
      rep.status = StepStatus::fPostStepDoItProc;
      rep.process = ProcessId::fBremsstrahlung;
    } else if (emits_delta) {
      rep.status = StepStatus::fPostStepDoItProc;
      rep.process = ProcessId::fIonisation;
    } else if (coulomb_scatters) {
      rep.status = StepStatus::fPostStepDoItProc;
      rep.process = ProcessId::fCoulombScattering;
    } else if (electro_nuclear) {
      rep.status = StepStatus::fPostStepDoItProc;
      rep.process = ProcessId::fElectroNuclear;
    } else {
      rep.status = StepStatus::fAlongStepDoItProc;
      rep.process = (t_msc_eff < max_step && t_msc_eff < range) ? ProcessId::fMultipleScattering
                                                                : ProcessId::fIonisation;
    }

    // The energy the MSC model scatters at, and it is a TABLE LOOKUP and not `e_before - loss`.
    //
    // `G4UrbanMscModel::SampleScattering` (standard/src/G4UrbanMscModel.cc:786-792) opens with
    //
    //     G4double kinEnergy = currentKinEnergy;
    //     if (tPathLength > currentRange*dtrl) {
    //       kinEnergy = GetEnergy(particle,currentRange-tPathLength,couple);
    //     } else if(tPathLength > currentRange*0.01) {
    //       kinEnergy -= tPathLength*GetDEDX(particle,currentKinEnergy,couple,...);
    //     }
    //
    // - the inverse range table, read fresh. It has to be: `G4PhysicsListHelper` gives msc an
    // AlongStep order of 1 and ionisation 2, so `G4VMultipleScattering::AlongStepDoIt` runs
    // BEFORE `G4VEnergyLossProcess::AlongStepDoIt` and there is no `eloss` in existence yet for
    // it to read. Keeping it a lookup is also what makes the restructuring below a change to
    // the ENERGY LOSS and to nothing about the scattering: `em::urban_scatter_energy` is handed
    // exactly the number it was handed before, so every uniform this function draws is unmoved.
    const real_t e_after_mean =
        s.range_table->energy_from_range(mat, is_positron, range - step_len);

    // ---- THE CONTINUOUS LOSS, `G4VEnergyLossProcess::AlongStepDoIt`
    //      (utils/src/G4VEnergyLossProcess.cc:811-835), AND IT USED TO BE AN INVERSION ALONE.
    //
    // What stood here was `loss = p.ekin - energy_from_range(range - step_len)` with a guard
    // underneath it - "the step must strictly reduce the energy" - that took the WHOLE kinetic
    // energy whenever the inversion came back unchanged. Geant4 does not compute the loss that
    // way and never did:
    //
    //     if (length >= fRange || preStepKinEnergy <= lowestKinEnergy) {   // :812  "stopping"
    //       eloss = preStepKinEnergy; ... SetProposedKineticEnergy(0.0); return;
    //     }
    //     eloss = length*GetDEDXForScaledEnergy(preStepScaledEnergy, ...); // :825  "Short step"
    //     if(eloss > preStepKinEnergy*linLossLimit) {                      // :830  "Long step"
    //       G4double x = (fRange - length)/reduceFactor;
    //       eloss = preStepKinEnergy - ScaledKinEnergyForLoss(x)/massRatio;
    //     }
    //
    // The linear form FIRST, and the range inversion only when the linear answer is more than
    // `linLossLimit` of the energy. `G4EmParameters::LinearLossLimit` is 0.01 and `G4eIonisation`
    // does not override it (`G4ionIonisation` sets 0.02, which is why `step_hadron` carries a
    // per-species constant and this does not). For an e+- `massRatio` and `chargeSqRatio` are 1
    // and so is `reduceFactor` (G4VEnergyLossProcess.cc:198), so `x` is `fRange - length` and the
    // long branch is exactly the expression this port always used. `lowestKinEnergy` for e+- is
    // `G4EmParameters::LowestElectronEnergy()` = 1 keV, which is `em::kElectronTrackingCut`.
    //
    // WHAT THE INVERSION-ONLY FORM DID, AND IT IS docs/RISK.md V84. `G4_Galactic` is hydrogen at
    // 1e-25 g/cm3, so a 20 MeV electron's range in it is 6.61e26 mm and `range - step_len` for a
    // 1 mm step IS `range` in double - the subtraction is below the last bit. The inversion then
    // returned the pre-step energy, the guard fired, and the entire kinetic energy was taken as
    // the loss of a 1 mm vacuum step. Every lepton fired through the depth-dose harness's world
    // died before reaching the phantom: a 20 MeV electron deposited 0.0000% of a 4 m water
    // phantom and a positron 1.03%, which was its two annihilation photons and nothing else. The
    // linear form gives `1e-26 MeV/mm * 1 mm` there, which is the right answer; no epsilon on the
    // inversion could, because the information is not in the difference of two equal doubles.
    // It is also the more accurate of the two for the short steps a boundary produces, for the
    // same reason: it does not difference two large nearly-equal ranges.
    const real_t e_before = p.ekin;
    real_t loss;
    if (step_len >= range || e_before <= em::kElectronTrackingCut<real_t>()) {
      loss = e_before;
    } else {
      loss = step_len * s.range_table->dedx_at(mat, is_positron, e_before);
      if (loss > e_before * em::kLinearLossLimit<real_t>()) {
        loss = e_before - s.range_table->energy_from_range(mat, is_positron, range - step_len);
      }
      loss = fmin(fmax(loss, real_t(0)), e_before);
    }
    real_t e_after = e_before - loss;

    // ---- energy-loss fluctuations, G4UrbanFluctuation.
    //
    // Applied to the *whole* continuous loss, not to the ionisation part of it, and that is
    // Geant4's structure rather than a simplification. G4LossTableManager builds one restricted
    // DEDX table per particle by summing every energy-loss process, hands it to the process it
    // has flagged `SetIonisation(true)` - G4eIonisation for a lepton - and every other loss
    // process returns from AlongStepDoIt immediately on `if(!isIonisation)`. So a single
    // AlongStepDoIt applies the combined ionisation-plus-sub-cut-radiative loss and fluctuates
    // it with the one model attached to G4eIonisation. The collision/radiative split below is
    // still applied afterwards, to decide how much is deposited here.
    //
    // The electron always takes the Glandz branch: sample_fluctuation's Gaussian branch
    // requires mass > electron_mass_c2, which is Geant4's own condition for it.
    if (loss < e_before && step_len > real_t(0)) {
      const real_t tmax = em::max_secondary_energy(e_before, is_positron);
      const real_t tcut = fmin(s.materials[mat].cut_electron, tmax);
      loss = em::sample_fluctuation(s.materials[mat], lpd, e_before, tcut, tmax, step_len, loss,
                                    real_t(1), rng);
      loss = fmin(fmax(loss, real_t(0)), e_before);
      e_after = e_before - loss;
    }

    // `G4VEnergyLossProcess::AlongStepDoIt`'s own energy balance, G4VEnergyLossProcess.cc:913-919:
    //
    //     G4double finalT = preStepKinEnergy - eloss - esec;
    //     if (finalT <= lowestKinEnergy) { eloss += finalT; finalT = 0.0; }
    //
    // `esec` is zero here - it collects atomic de-excitation, which option0 has off, and the
    // sub-cutoff secondary producer, which is null unless a region asks for one - so this is
    // `loss = e_before` and `e_after = 0`, written out.
    //
    // THIS IS ALSO THE REPLACEMENT FOR THE GUARD THE OLD INVERSION NEEDED, and it is the reason
    // the guard could go rather than merely being moved. What the guard was protecting against
    // is a step that makes no progress and requeues a track for ever - in FP32 that stalled
    // every batch until it was added. The linear branch above cannot produce one, because
    // `step_len * dedx` is strictly positive wherever there is any stopping power at all; the
    // long branch is only entered when the loss is already over 1% of the energy; and this line
    // is Geant4's own answer for the end of a range, at the same 1 keV the tracking cut uses.
    if (e_after <= em::kElectronTrackingCut<real_t>()) {
      loss = e_before;
      e_after = real_t(0);
    }

    // THE WHOLE CONTINUOUS LOSS IS DEPOSITED, AND IT USED TO BE `loss * col/(col + rad)`.
    //
    // `G4VEnergyLossProcess::AlongStepDoIt` ends `fParticleChange.SetProposedKineticEnergy
    // (finalT); fParticleChange.ProposeLocalEnergyDeposit(eloss);` (G4VEnergyLossProcess.cc
    // :924-925) with no collision/radiative split anywhere in it - the only things subtracted
    // from `eloss` before that line are atomic de-excitation, which option0 has off, and the
    // sub-cutoff secondary producer, which is null unless a region asks for one. The
    // RESTRICTED radiative term is already the part below the gamma production cut, so the
    // photon that would have carried it does not exist and its energy is local by
    // construction; everything above the cut leaves as an explicit photon from the discrete
    // branch below and was never in `loss`.
    //
    // The split dropped that share: it was neither deposited nor handed to a secondary, and
    // `tests/test_lepton_transport.cu`'s energy balance is what found it - 5.3e-5 of a 1 MeV
    // electron in water, 2.1e-6 of a 1 GeV one, growing towards low energy because the gamma
    // cut is a larger fraction of a smaller electron's spectrum. Small, and the wrong kind of
    // small: an energy that no counter held. See docs/RISK.md V82 for what it moves.
    if (s.geometry.volumes[p.volume].score_index >= 0) { edep = loss; }
    p.ekin = e_after;

    p.pos = p.pos + geom_step * p.dir;
    if (hits_boundary) {
      p.pos = p.pos + geom::kPushDistance<real_t>() * p.dir;
      p.volume = geom::resolve_after_step(s.geometry, next_volume, p.pos);
      p.msc_tlimit = real_t(0);  // stepStatus == fGeomBoundary: refresh rangeinit and fr
      // `DefineMaterial`: another couple forgets the majorants, another volume of the same material does not.
      if (llt != nullptr
          && (p.volume == geom::kOutsideWorld || geom::material_at(s.geometry, p.volume, p.pos) != mat)) {
        p.forget_lepton_energies();
      }
    }
    // Multiple scattering: deflection plus the correlated lateral displacement.
    //
    // `G4VMultipleScattering::AlongStepDoIt` samples scattering under
    // `if(tPathLength < range && tPathLength > geomMin)` for BOTH models - the first two terms
    // below - and the third is the model's own: Urban's `ComputeTruePathLengthLimit` sets
    // `latDisplasment = false` and returns early when the track is far enough from any
    // boundary that a sideways shift cannot change which volume it is in (the `doverra` test),
    // and WentzelVI's never clears it (V1064). `G4EmParameters::LateralDisplacement` is TRUE for e+-
    // (`G4VMscModel::InitialiseParameters`, the `abs(PDGEncoding) == 11` branch), where
    // `MuHadLateralDisplacement` is false for everything `step_hadron` steps - so this is the one
    // path where WentzelVI adds the random part; the rest of its displacement every particle has (V1066).
    // `AlongStepDoIt`'s guard on calling SampleScattering at all. Written out for the
    // WentzelVI branch and folded into `lat_disp` for the Urban one, which is where it has
    // always been - `urban_sample_scattering` carries the rest of Geant4's guards inside it.
    const bool do_scatter = (step_len < range) && (step_len > em::kGeomMin<real_t>());
    const bool lat_disp =
        do_scatter && (wv_msc || !(range * uc.doverra < safety));
    Vec3<real_t> msc_dir = p.dir;
    Vec3<real_t> msc_disp{real_t(0), real_t(0), real_t(0)};
    if (!wv_msc) {
      const real_t e_scat =
          // G4VMscModel::GetDEDX: the summed table of the loss process (V1059), not the formulas it was made from.
          em::urban_scatter_energy(e_before, step_len, range, e_after_mean,
                                   s.range_table->dedx_at(mat, is_positron, e_before));
      const auto msc_out = em::urban_sample_scattering(
          s.materials[mat], uc, lambda0, p.dir, step_len, geom_step, e_scat, e_before, lat_disp,
          is_positron, rng,
          (e_scat > real_t(0)) ? s.msc->lambda_at(mat, is_positron, e_scat) : real_t(-1),
          // `tsmall` from the tlimitmin `urban_step_limit` FROZE above, not from this step's energy -
          // see kLeptonExtremeSmallStep, where that distinction is the whole correctness of the branch.
          kLeptonExtremeSmallStep ? em::urban_t_small(p.msc_tlimitmin) : real_t(0));
      msc_dir = msc_out.dir;
      msc_disp = msc_out.displacement;
    } else if constexpr (em::kWentzelLeptonMscWired) {
      // The DEFLECTION happens whenever `do_scatter` holds; `lat_disp` only decides whether
      // the sampler accumulates a sideways shift, which is exactly the split Geant4 has
      // between `AlongStepDoIt`'s guard and the model's `latDisplasment` member.
      if (s.processes.multiple_scattering && do_scatter) {
        const auto sc = em::wv_lepton_scatter(s.materials[mat], lpd, lepton_type, st, els,
                                              msc_cut, kCosThetaLim, p.dir, lat_disp, rng);
        msc_dir = sc.dir;
        msc_disp = sc.displacement;
      }
    }
    if (s.processes.multiple_scattering) { p.dir = msc_dir; }

    msc_displace(s, p, msc_disp);

    // AFTER the displacement, and this is load-bearing rather than tidy.
    //
    // The step ends where MSC leaves the track, not where the straight-line advance put it.
    // Recorded before the displacement, every segment ended at a point the track then left
    // sideways, and the next step began from the displaced position - so consecutive segments
    // of one track did not share an endpoint and a charged trajectory drew as a row of
    // disconnected dashes with a gap of |displacement| between them. Visible in the viewer as
    // exactly that, and reported as such.
    //
    // The transport was never wrong: the displacement is applied to the track state and the
    // next step proceeds from there. It was the RECORD that drew a line to a place the track
    // did not end. Which is worse than cosmetic, because the viewer exists to make a transport
    // bug visible - docs/RISK.md R1, G5, G6 are all things a picture found - and a picture with
    // a built-in discontinuity is one nobody can read a real discontinuity out of.
    //
    // Geant4 draws a step as a straight line between its two step points, and the post-step
    // point is post-AlongStepDoIt, so this is also what Geant4 draws.
    traj.add(pos_before, p.pos,
             is_positron ? ParticleType::kPositron : ParticleType::kElectron, p.event,
             p.rng_key);

    // ---- `electronNuclear` / `positronNuclear`: the step ENDS HERE and the final state is
    // `run_emextra_drain`'s (P19).
    //
    // On the POST-step state, like every other discrete process in this function: the
    // continuous loss, the multiple scattering and the displacement have been applied, which is
    // `G4Step::UpdateTrack` before the one PostStepDoIt that won. The queue entry IS the lepton;
    // `G4ElectroVDNuclearModel` scatters it and hands it back alive (`isAlive`, the energy
    // less the virtual photon's), so it is the interaction kernel that writes it into the pool
    // again, with the hadrons the equivalent photon made - and that calls the step hook, once.
    if (electro_nuclear && p.ekin > real_t(0)) {
      em.pos = p.pos;
      em.volume = p.volume;
      em.event = p.event;
      const int eslot = s.geometry.volumes[p.volume].score_index;
      if (had->emx_queue.items != nullptr
          && had::enqueue_interaction<real_t>(
                 had->emx_queue, p, had::InteractionKind::kInelastic, lepton_type, rep, edep,
                 ekin_pre_step, pos_before, dir_pre_step, volume_pre_step, eslot,
                 static_cast<unsigned int>(em.child_count), had::emitter_last_secondary(em),
                 rep.status, enuc_xs, had::InteractionBucket::kLeptoNuclear,
                 had::InelasticModel::kNone)) {
        if (had->emx_stats != nullptr) { atomicAdd(&had->emx_stats[had::kEmxQueued], 1ull); }
        if (queued != nullptr) { *queued = true; }
        return false;
      }
      // A full (or absent) queue: the tripwire and the conservative disposal, as in
      // `step_gamma`. A positron disposed of this way still annihilates - it drops into the
      // dying branch below with its energy deposited - because a nucleus that was never hit
      // leaves the positron's rest mass where it was.
      had::book_refusal<real_t>(had->books, had::HadronicRefusal::kInelasticQueueFull, p.ekin);
      had::book_refusal<real_t>(had->books, had::HadronicRefusal::kLeptoNuclear, p.ekin);
      rep.status = StepStatus::fStopAndKill;
      if (eslot >= 0) { edep += p.ekin; }
      p.ekin = real_t(0);
    }

    // ---- P44 (docs/RISK.md V351): `PostStepDoIt`'s integral-approach rejection, on the
    // post-step energy - after the continuous loss and the scattering, as `G4Step::UpdateTrack`
    // leaves the track before the one PostStepDoIt that won - and BEFORE the model draws anything,
    // which is where `G4VEnergyLossProcess::PostStepDoIt` (and G4VEmProcess's, for the
    // annihilation) puts its `G4UniformRand()`. A rejected interaction leaves the step defined by
    // its process and the track untouched, as Geant4's `return &fParticleChange` does. A positron
    // the step brought to rest is not thinned: Geant4's G4VEmProcess returns on fStopButAlive
    // before the rejection, and the at-rest annihilation below is that branch.
    bool do_annih = annihilates, do_brem = emits_brem, do_delta = emits_delta;
    if (llt != nullptr && p.ekin > real_t(0)) {
      if (annihilates) {
        do_annih = em::integral_accept(annih_xs, em::annihilation_xs(s.materials[mat], p.ekin),
                                       rng);
      } else if (emits_brem) {
        do_brem = em::integral_accept(brem_xs, llt->brem_post(mat, is_positron, p.ekin), rng);
      } else if (emits_delta) {
        do_delta = em::integral_accept(delta_xs, llt->ioni_post(mat, is_positron, p.ekin), rng);
      }
    }
    // ---- end P44

    // In-flight annihilation consumes the positron: two photons, no track survives.
    if (do_annih) {
      // If the step took the positron to rest, Geant4 takes the at-rest branch; the
      // in-flight sampler divides by tau and would produce a NaN direction at zero.
      const auto a = (p.ekin > real_t(0))
                         ? em::sample_annihilation_in_flight(p.ekin, p.dir, rng)
                         : em::sample_annihilation_at_rest<real_t>(rng);
#if G4GPU_G4_PHYSICS >= 1150
      if (!(p.ekin > real_t(0))) { em.parent_time -= em::kTauParaPositronium<real_t>() * log(rng.uniform()); }  // V954
#endif
      em.pos = p.pos;
      em.volume = p.volume;
      em.event = p.event;
      em.push(ParticleType::kGamma, a.dir1, a.energy1, p.event);
      em.push(ParticleType::kGamma, a.dir2, a.energy2, p.event);
      return false;
    }

    if (do_brem && p.ekin > real_t(0) && s.sb != nullptr) {
      const data::Material<real_t>& mm = s.materials[mat];
      // The element comes from the model's G4EmElementSelector (V1050). Z^2 * n, which stood here, gave
      // hydrogen 3% of water's photons where Geant4 gives it 7, and its photons are the softest.
      const int ie = element_selectors(s).brem_element(mat, is_positron, p.ekin, rng.uniform());
      const int z = static_cast<int>(mm.z[ie] + real_t(0.5));
      const int zi = s.sb->z_to_index[z];
      // Above 1 GeV G4eBremsstrahlung samples from G4eBremsstrahlungRelModel instead of the
      // Seltzer-Berger tables, which is also where those tables run out of data.
      const bool use_rel = (p.ekin > data::kSeltzerBergerLimit<real_t>());
      if (zi >= 0 || use_rel) {
        const real_t total_e = p.ekin + em::units_me<real_t>();
        const real_t dc = data::migdal_constant<real_t>() * mm.electron_density * total_e
                          * total_e;
        const real_t k =
            use_rel ? em::sample_rel_brem_energy(mm, z, p.ekin, mm.cut_gamma, p.ekin, rng)
                    : data::sample_brems_energy(s.sb->elements[zi], p.ekin, mm.cut_gamma,
                                                p.ekin, dc, is_positron, rng);
        if (k > real_t(0) && k < p.ekin) {
          // G4ModifiedTsai samples from the pre-emission electron kinetic energy.
          const auto gdir = data::sample_brems_direction(p.ekin, p.dir, rng);
          em.pos = p.pos;
          em.volume = p.volume;
          em.event = p.event;
          em.push(ParticleType::kGamma, gdir, k, p.event);
          // The electron takes the momentum the photon left (G4SeltzerBergerModel.cc:302,
          // G4eBremsstrahlungRelModel.cc:602). The nucleus' share is not in it, in either model.
          p.dir = normalize(sqrt(p.ekin * (total_e + em::units_me<real_t>())) * p.dir - k * gdir);
          p.ekin -= k;
        }
      }
    }

    if (do_delta && p.ekin > real_t(0)) {
      const auto d = em::sample_delta_ray(s.materials[mat], p.ekin, p.dir, is_positron, rng);
      if (d.produced) {
        em.pos = p.pos;
        em.volume = p.volume;
        em.event = p.event;
        em.push(ParticleType::kElectron, d.delta_dir, d.delta_ekin, p.event);
        p.ekin = d.primary_ekin;
        p.dir = d.primary_dir;
      }
    }

    // ---- G4CoulombScattering::PostStepDoIt, on the POST-step state.
    //
    // After the continuous loss and after the multiple scattering, because that is the order
    // Geant4 runs them in: every AlongStepDoIt, `G4Step::UpdateTrack`, then the one PostStepDoIt
    // that won. So `p.ekin` here is `track.GetKineticEnergy()`, which is the energy
    // `G4VEmProcess::PostStepDoIt` reads and passes to SampleSecondaries.
    // Not below 100 MeV: `G4VEmProcess::PostStepDoIt` returns where the model is not active.
    if (coulomb_scatters && p.ekin >= em::kMscEnergyLimit<real_t>()) {
      const ParticleType lt =
          is_positron ? ParticleType::kPositron : ParticleType::kElectron;
      coulomb_apply(s, p, lt, mat, coul_xs, rng, em, edep, rep,
                    (s.lepton_lambda != nullptr)
                        ? s.lepton_lambda->coul_at(mat, is_positron, p.ekin)
                        : real_t(-1));
    }

    if (p.ekin >= em::kElectronTrackingCut<real_t>() && p.volume != geom::kOutsideWorld) {
      return true;
    }
  }

  // Dying: deposit whatever is left, then annihilate if it is a positron.
  //
  // Reached both by a track that was already below its cut on entry and by one that fell below
  // it during the step, so the process that defined the step is left alone if the transport
  // above already determined one. And by one that left the world alive, which has not stopped: its step ended on a
  // boundary, and the kernel turns that into fWorldBoundary for a stepping action (docs/RISK.md V1067).
  if (p.volume != geom::kOutsideWorld) { rep.status = StepStatus::fStopAndKill; }
  if (rep.process == ProcessId::fNotDefined) { rep.process = ProcessId::fBelowTrackingCut; }
  if (p.volume >= 0 && s.geometry.volumes[p.volume].score_index >= 0) { edep += p.ekin; }
  if (is_positron && p.volume != geom::kOutsideWorld) {  // one that left the world alive does not stop there
    const auto a = em::sample_annihilation_at_rest<real_t>(rng);
#if G4GPU_G4_PHYSICS >= 1150
    em.parent_time -= em::kTauParaPositronium<real_t>() * log(rng.uniform());  // V954
#endif
    em.pos = p.pos;
    em.volume = p.volume;
    em.event = p.event;
    em.push(ParticleType::kGamma, a.dir1, a.energy1, p.event);
    em.push(ParticleType::kGamma, a.dir2, a.energy2, p.event);
  }
  return false;
}

/// Advances one proton or alpha by a single step.
///
/// The same shape as step_lepton - limits compete, geometry cuts in, the continuous loss comes
/// out of the range table by inversion - but almost none of the same numbers. What is genuinely
/// different, rather than merely renamed:
///
///   * **Multiple scattering is TWO models, and which one is a property of the species.**
///     Geant4 prints its own answer at initialisation and it reads:
///
///         msc:  for proton  SubType= 10
///                 WentzelVIUni : Emin=    0 eV  Emax=  100 TeV
///         msc:  for alpha  SubType= 10
///                     UrbanMsc : Emin=    0 eV  Emax=  100 TeV
///
///     `G4EmBuilder::ConstructLightHadrons` calls `SetEmModel(new G4WentzelVIModel())` on the
///     `G4hMultipleScattering` it gives mu+-, pi+-, K+- and p/pbar; nothing calls it on the
///     ions', and `G4hMultipleScattering::InitialiseProcess` then defaults to
///     `new G4UrbanMscModel()`. So the table this function dispatches on is
///
///         mu+- pi+- K+- p pbar        WentzelVIUni      SetEmModel, ConstructLightHadrons
///         alpha He3 deuteron triton   UrbanMsc          no model set, the default
///         GenericIon                  UrbanMsc          the shared "ionmsc", no model set
///
///     and it is not written from the source alone: the `models` column of
///     `ref/oracle/species_processes.csv` is model 0's name off each species' own process
///     manager in a constructed QBBC - the same thing `/particle/process/dump` prints - and
///     `tests/test_species.cu` compares `uses_wentzel_msc` against it species by species.
///     `uses_wentzel_msc` in core/particle.cuh is where the table lives; because `type` is a
///     template parameter of `run_step_hadron` the branch here is resolved at compile time and
///     neither kernel carries the other model.
///
///     Until P14b that predicate named a SUBSTITUTION rather than a dispatch - every ion went
///     through WentzelVI, because this file's Urban had only the electron's stepping half
///     (`is_positron` in its step limit and its sampler, and an e-/e+ transport-mfp table).
///     em/urban_msc.cuh is now general across mass and charge and the substitution is gone.
///     What it was worth is in docs/RISK.md V61.
///
///     What differs between the two, and all of it is `G4EmParameters` picking on the
///     PARTICLE rather than on the model (`G4EmTableUtil::PrepareMscProcess` on
///     `GetPDGMass() > MeV`, `G4VMscModel::InitialiseParameters` on `abs(PDGEncoding) == 11`):
///     both get `facrange` 0.2 rather than the lepton's 0.04, both get the `fMinimal` step
///     limit type, and both have `MuHadLateralDisplacement` false. For Urban that is no
///     displacement; WentzelVI leaves out only its random part and still returns where its walk
///     in halves and single scatters ends (docs/RISK.md V1066), so a proton IS shifted sideways. A
///     comment that attributes 0.2 to WentzelVI and 0.04 to Urban - which this one used to -
///     has the mechanism backwards.
///
///     One thing Urban needs that WentzelVI does not: a step-limit state carried between
///     steps. fMinimal recomputes its limit only at a geometry boundary, so `msc_tlimit` on
///     the track holds it, in three states rather than two - see `em::kMscAtBoundary`.
///
///   * **Nuclear stopping is applied after the continuous loss**, not integrated into the range
///     table. G4NuclearStopping is a G4VEmProcess that acts along the step and builds no DEDX
///     table, so Geant4's range for a proton is its range against ionisation alone. Putting
///     nuclear stopping into the table put the proton range 25% short at 10 keV; leaving it out
///     of the *stepper* would lose the energy entirely. See hadron_total_dedx.
///
///   * hBrems and hPairProd of pi+-, K+- and p, pbar are here since P53, the muon's two since P46: the losses below the
///     photon and the positron cut are in the dE/dx table (`build_hadron_range_table`), the photons and pairs above them are
///     drawn here. The light ions, GenericIon and the hyperons have neither process in QBBC.
///
///   * **THE NUCLEAR INTERACTIONS ARE DECAY AND ELASTIC SCATTERING**, and single Coulomb
///     scattering beside them. This used to read "there are no nuclear interactions"; P8 added
///     `G4Decay` and P8b added `hadElastic` and `CoulombScat`. Four discrete competitors now:
///     the delta ray, the decay, `CoulombScat` and `hadElastic`, in the order the process
///     manager holds them.
///
///     `hadElastic` was P8's one named blocker and it was the TARGET DRAW rather than the
///     physics: `xs::store_sample_za` needs an `ElementIsotopes` per element and no table held
///     abundances. `data/isotope_abundance.hh` is G4NistElementBuilder's, compared isotope by
///     isotope against a QBBC-initialised G4NistManager, so the recoil is (Z, A)-resolved as
///     `G4ChipsElasticModel`'s per-isotope tables require rather than approximated by aeff[Z].
///     Which (cross section, model) pair per species is `had::elastic_channel`.
///
///     What QBBC still gives a charged hadron and this function does not do, each with a
///     package and a counter:
///
///       - the inelastic final state (P9-P11), the large hole: docs/RESULT.md puts it at 19%
///         of a 210 MeV proton's dose and 33% of an 840 MeV alpha's. Absent from the cross
///         section rather than present and refused, so `kChargedHadronInelastic` is
///         structurally zero.
///       - the at-rest capture of a stopped negative hadron (P12), refused by name and
///         counted with the rest mass it costs - see `had::HadronicRefusal`, and note that in
///         stage 1 it is Geant4 that has it switched off and both sides decay instead.
///       - the ANTIPROTON's elastic scattering, for the opposite reason to everything else
///         here: `G4AntiNuclElastic` was not started in P5 and `G4ComponentAntiNuclNuclearXS`
///         is refused by P2, so `elastic_channel` answers `kAntiNucleusRefused` and a pbar
///         draws no hadronic interaction length while every other charged hadron does.
///
///     An elastic recoil heavier than an alpha maps to `kGenericIon`, which has no kernel, so
///     it is counted by name with its kinetic energy rather than transported. For a 200 MeV
///     proton in water that is the oxygen recoils above the 70 keV threshold.
///
/// @param queued set true when this step ended in an interaction the stepper did NOT run - a
///        `*Inelastic` or an at-rest capture, both of which go to `had::InteractionQueue` and
///        are applied by `run_interaction`. The caller must then neither append the track to
///        the output pool nor call the step hook: the queue entry IS the track, and the
///        interaction kernel does both. Defaulted to null so that every caller written before
///        P15 - `tests/test_step_hadron.cu`, `src/host/b1_gpu_sched.cu` - is unchanged and
///        simply never enqueues, because `HadronicWiring::queue` is empty in those runs.
/// @param kernel_type P23a: the species that decides the function's STRUCTURE - which msc model,
///        whether CoulombScat, muonNuclear, an ion's effective charge or nuclear stopping exist
///        at all - where `type` decides its DATA (mass, charge, base table, decay table,
///        hadronic channels). Every kernel before P23a was one species and passes nothing here,
///        so the two are the same constant and every branch folds exactly as it did. The
///        strange group kernel passes a REPRESENTATIVE of its eight species as a compile-time
///        constant and the track's own species as `type`: the eight share every structural
///        answer (Urban, no CoulombScat, no muonNuclear, G4hIonisation with UrbanFluc - see
///        `is_strange_charged_track`), so the branches still fold and the group kernel carries
///        neither WentzelVI nor any ion arm. `tests/test_species.cu` asserts that the eight agree
///        with their representative on every one of those predicates, which is what makes a
///        representative a correct choice rather than a convenient one.
template <typename real_t, typename Rng, typename Emitter>
__host__ __device__ inline bool step_hadron(const Scene<real_t>& s, TrackState<real_t>& p,
                                   ParticleType type, const had::HadronicWiring<real_t>& had,
                                   Rng& rng, Emitter& em, real_t& edep,
                                   StepReport<real_t>& rep,
                                   vis::TrajectoryBuffer traj = vis::no_capture(),
                                   bool* queued = nullptr,
                                   ParticleType kernel_type = ParticleType::kNumTypes) {
  const ParticleType kt = (kernel_type == ParticleType::kNumTypes) ? type : kernel_type;
  edep = real_t(0);
  rep = StepReport<real_t>{};
  const Vec3<real_t> pos_before = p.pos;
  // The pre-step state, for the queue entry a `*Inelastic` or an at-rest capture writes. The
  // kernel captures the same three for the step hook and cannot pass them here, because a
  // stepper that took them as arguments would be taking them from the only caller that has
  // them - and `tests/test_step_hadron.cu` runs this function on the host without one.
  const real_t ekin_pre_step = p.ekin;
  const Vec3<real_t> dir_pre_step = p.dir;
  const int volume_pre_step = p.volume;
  if (queued != nullptr) { *queued = false; }
  if (p.volume == geom::kOutsideWorld || s.hadron_range == nullptr) { return false; }

  // ---- WHICH PARTICLE THIS IS, and for `kGenericIon` that is two answers.
  //
  // `type` is the species: it selects the process, the model, the table row and the elastic
  // channel. `h.def` is the DEFINITION: the mass and the charge. For every species but a real
  // nucleus they are two views of one thing; for `kGenericIon` they are not, because
  // `particle_def(kGenericIon)` is G4GenericIon's 938.2723 MeV placeholder and the track is an
  // oxygen recoil. See `em::SteppedHadron`, which carries both plus the nuclide.
  const em::SteppedHadron<real_t> h =
      (kt == ParticleType::kGenericIon)
          ? em::stepped_ion<real_t>(ion_z_of(p.ion_za), ion_a_of(p.ion_za))
          : em::stepped_hadron<real_t>(type);
  const ParticleDef<real_t> pd = h.def;

  const int mat = geom::material_at(s.geometry, p.volume, p.pos);
  rep.material = mat;
  const data::Material<real_t>& mm = s.materials[mat];

  // ---- a nucleus with no nuclide, or one outside AME2012, is refused by name.
  //
  // Two ways to get here and both are loud rather than fast. A `kGenericIon` track whose
  // `ion_za` is zero is a bug in whatever emitted it - `BufferEmitter::push_nucleus` sets the
  // field for a secondary and `seed_track_slot` for a primary from the gun's `/gun/ion Z A`
  // (P30), and the bare GenericIon placeholder is what `/run/beamOn` refuses by name. A nuclide
  // outside `data::nuclear_mass`'s AME2012 table gives mass zero, which
  // `dynamic_particle_beta` reads as a photon: beta exactly 1, no stopping power, and a nucleus
  // that crosses the geometry depositing nothing. That is the shape of failure this project
  // keeps writing up, so it is a counter and a deposit instead.
  if (kt == ParticleType::kGenericIon && !(pd.mass > real_t(0))) {
    had::book_refusal<real_t>(had.books, had::HadronicRefusal::kIonWithoutNuclide, p.ekin);
    rep.status = StepStatus::fStopAndKill;
    rep.process = ProcessId::fBelowTrackingCut;
    if (p.volume >= 0 && s.geometry.volumes[p.volume].score_index >= 0) { edep += p.ekin; }
    return false;
  }

  // ---- the range, THROUGH THE SCALING, and that is not a cosmetic change.
  //
  // `range_for`, `dedx_for` and `energy_from_range_for` are `G4VEnergyLossProcess`'s
  // base-particle scaling: a species with no table of its own reads its base particle's at
  // `E * massRatio` and rescales by `chargeSqRatio` (em/hadron_range.cuh's own header block).
  // This function used to call `lookup(sp, ...)`, `dedx_at(sp, ...)` and
  // `energy_from_range(sp, ...)` - the SPECIES-level entry points, which take an energy already
  // in the table's own terms and apply no scaling at all.
  //
  // For the ten species that own a table both ratios are exactly 1, so every number those ten
  // have ever produced is unchanged - which is why this went unnoticed. For the DEUTERON and
  // the TRITON, which P1 gave kernels, massRatio is `m_p/m_d = 0.500246` and `m_p/m_t = 0.334`,
  // and the transport was reading a PROTON's range and dE/dx at the deuteron's own kinetic
  // energy. `core/particle.cuh`'s `hadron_base_particle` warns about exactly this arithmetic
  // ("a deuteron's range would have come out as a proton's of the same kinetic energy, which is
  // a factor of about two") and the fix it describes was made in the table and not at the call
  // site. docs/RISK.md V57 has the measurement.
  const real_t range = s.hadron_range->range_for(mm, h, mat, p.ekin);

  // THE 10 um RESIDUAL-RANGE GUARD THAT STOOD HERE IS GONE. It was "the same two termination
  // guards step_lepton needs" - a floor against a track that makes no progress near the end of
  // its range. P45 (docs/RISK.md V342-V343) lifted it for a real nucleus first: Fe56 at 1 MeV/n
  // has 6.40 um of range in water and C12 9.32 um, so P27's C12 and Fe56 fired 1 um before the
  // trapezoid were deposited in the envelope where Geant4 takes a 1 um Transportation step and
  // puts the other ~51 MeV of the Fe56 in the trapezoid. P44 (V350-V351) then removed it for every
  // species, here and in step_lepton. The guard's own worry does not arise without it: with the
  // range under `finalRange` the physics step IS the range, `step_len >= range` takes the whole
  // energy, and a step a boundary cuts short crosses the boundary.
  //
  // ---- P44 (docs/RISK.md V350, V351): Geant4's stop and no other - `LowestMuHadEnergy()` = 1 keV
  // (`kHadronTrackingCut`) here, and `step_len >= range` in the continuous loss below. The 10 um
  // residual-range guard that stood beside it killed a proton of less than ~0.45 MeV, and every
  // slower nucleus, where it was created, without asking geometry whether the track was nearer a
  // boundary than its range (step_lepton's P44 block has the history). That is the gas dose:
  // 1 MeV neutrons reaching the water wall of an air cavity make recoil protons (0.2 MeV mean,
  // a few um of range in water) and oxygen recoils ON the wall - 11.1.1's neutron general process
  // charges the step it took in the gas at the WATER's mean free path (V219), so the neutron
  // interacts at the wall - and Geant4's `G4SteppingManager::SetInitialStep` relocates a
  // secondary born on a surface into the volume its DIRECTION points into. The port's protons
  // were deposited in the water instead, a tenth of a nanometre from the gas: -85% of the
  // air's dose (V350's tape: Geant4 51,552 protons born on the cavity's walls into the air per
  // 4M neutrons, 11,336 MeV; the port none). The secondary needs no relocation here: born in the parent's volume
  // `kPushDistance` (1e-7 mm) past the surface the neutron crossed, its first step meets the
  // boundary after a tenth of a nanometre of water and it crosses on that step, which is the
  // same dose to the digits a run prints. P45 owns the GenericIon branch of
  // this function; this condition is shared by every hadron, a nucleus included.
  if (p.ekin >= em::kHadronTrackingCut<real_t>()) {
  // ---- end P44 (the block's body is unchanged)
    const real_t cut = mm.cut_electron;

    int next_volume = geom::kOutsideWorld;
    const real_t d_boundary =
        geom::step_to_boundary(s.geometry, p.volume, p.pos, p.dir, next_volume);

    // ---- P52 (docs/RISK.md V1041): THE INTEGRAL APPROACH, `em/hadron_lambda.cuh`. With the tables
    // uploaded, every charged competitor below is drawn with Geant4's `preStepLambda`: the
    // ionisation, CoulombScat and the muon's two radiative processes from their lambda tables,
    // hadElastic and the inelastic from their cross sections, each at the energy the process last
    // computed one at - which the track carries (`TrackState::mfp_*`) - and each is thinned at the
    // step's end against the value there. Null, or the half a study switch turned off, is the
    // model at this step's own energy. The draws are the same, in the same order.
    const em::HadronLambdaTables<real_t>* const hlt = s.hadron_lambda;
    const bool em_int = (hlt != nullptr) && hlt->em_on;
    const bool had_int = (hlt != nullptr) && hlt->hadronic_on;
    const int ioni_row = em::hadron_ioni_row(type);
    const int peak_row = em::hadron_peak_row(type);
    const em::XsShape had_shape = static_cast<em::XsShape>(static_cast<int>(
        had::hadronic_shape_of(type)));

    // Discrete delta-ray production competes with the boundary and the step limits.
    //
    // A REAL ION'S DELTA RAYS (P26b; until then refused by name on every step, V200/V248).
    //
    // `em::hadron_delta_xs` derives the projectile's definition from its SPECIES, and for
    // `kGenericIon` that is G4GenericIon's placeholder. A real nucleus is two particles here, as in
    // G4VEnergyLossProcess: its RATE is GenericIon's cross section at the scaled energy times the
    // dynamic charge-square ratio (`em::ion_delta_xs`), and its SPECTRUM is the ion's own
    // definition's - mass, form factor, and the spin and magnetic moment G4IonTable::CreateIon
    // reads from G4ENSDFSTATE (`em::sample_ion_delta`, below). The window opens at about
    // 147 MeV per nucleon in water's 350 keV cut, far lower in air's 990 eV.
    //
    // REFUSED BY NAME WHERE G4ENSDFSTATE HAS NO GROUND-STATE ROW (`!h.spin_known`). Geant4's
    // CreateIon then keeps J = 0 and mu = 0 and samples on those; this port counts the step
    // instead of leaning on that default, with the window tested on the ion's own definition as
    // before P26b. The count is per STEP, as `hadronic_refusal_name` says. docs/RISK.md V260.
    real_t delta_xs = real_t(0);
    if (h.is_real_ion()) {
      if (h.spin_known) {
        delta_xs = em_int ? hlt->ioni_pre(mm, h, ioni_row, mat, p.ekin, p.mfp_ioni())
                          : em::ion_delta_xs(mm, h, p.ekin, cut, real_t(1e30));
      } else if (em::hadron_max_secondary_energy(pd, p.ekin) > cut) {
        had::book_refusal<real_t>(had.books, had::HadronicRefusal::kIonDeltaRay, p.ekin);
      }
    } else {
      delta_xs = em_int ? hlt->ioni_pre(mm, h, ioni_row, mat, p.ekin, p.mfp_ioni())
                        : em::hadron_delta_xs(mm, type, p.ekin, cut, real_t(1e30));
    }
    const real_t d_delta = (delta_xs > real_t(0)) ? -log(rng.uniform()) / delta_xs
                                                  : geom::kInfinity<real_t>();

    // ---- G4Decay in flight, a second discrete competitor.
    //
    // THE DRAW IS CONDITIONAL AND THAT IS LOAD-BEARING. `decays_in_flight` is false for every
    // stable species, so a proton, an alpha, a deuteron and a He3 consume exactly the uniforms
    // they consumed before P8 and their B1 doses are unmoved - which matters because the
    // proton's is this project's headline number and is checked to a fraction of a sigma. An
    // unconditional `-log(rand)` here would shift it, and the shift would look like physics.
    //
    // The triton is the interesting row: `G4Decay::IsApplicable` reads the LIFETIME, so the
    // triton gets the process (17.774 years >= 0), and `GetPDGStable()` is true, so it never
    // fires. `decays_in_flight` asks both questions in that order, as P4's file does.
    //
    // A REAL NUCLEUS NEVER DECAYS HERE, and that is QBBC rather than a gap. An unstable
    // nuclide's decay is `G4RadioactiveDecay`, which QBBC does not register at all -
    // docs/HADRONIC_PLAN.md section 2 lists the `RadioactiveDecay` dataset as present on this
    // machine and out of scope - and `G4Decay` is given to a species by `G4DecayPhysics`'s loop
    // over the particle table, which runs before any real ion exists. `decays_in_flight` would
    // be asked about G4GenericIon's own placeholder PDG code (1000000000, Z = A = 0), which is
    // not a nuclide and is in no decay table, so the answer would be right by accident; this
    // says it on purpose.
    const real_t d_decay =
        (had.decay && !h.is_real_ion() && had::decays_in_flight(type))
            ? had::decay_in_flight_length<real_t>(type, pd.mass, p.ekin, rng)
            : geom::kInfinity<real_t>();

    // ---- G4CoulombScattering in flight, a third discrete competitor.
    //
    // WHICH SPECIES, AND THE THRESHOLD THAT IS NOT AN ENERGY LIMIT.
    //
    // `has_coulomb_scattering` is the table in em/coulomb_scattering.cuh's header: mu+-, pi+-,
    // K+- and p/pbar get `G4CoulombScattering` from `G4EmBuilder::ConstructLightHadrons`
    // alongside their WentzelVI msc, and the ions - alpha, He3, deuteron, triton, GenericIon -
    // do not get it at all, because the only constructor that gives them one is
    // `ConstructIonEmPhysicsSS` and option0 never calls it. So a stepped alpha draws no uniform
    // here and its B1 dose is unmoved, which is checked to about a per cent.
    //
    // The lower edge is `coulomb_table_min_energy`: the process's own 100 eV floor raised by
    // `MinPrimaryEnergy(part, mat)`, which is `sqrt(q2Max*<A^-2/3>/2 + m^2) - m` and therefore
    // MATERIAL-dependent. In water that is 1.75 MeV for a proton and 0.283 MeV for a muon; in
    // lead 0.295 and 0.0477. It is the energy `SetStartFromNullFlag` puts the table's first
    // non-zero node at, so below it the cross section is a tabulated zero rather than a small
    // number - and a port that used a single constant instead would give a 200 MeV proton this
    // process over its whole track in lead and over only part of it in water, or the reverse.
    //
    // CONDITIONAL, like the decay draw above and for the same reason: a species or an energy
    // that has no process must consume no uniform, or every existing number for it moves.
    const bool coul_on = s.processes.coulomb_scattering && em::has_coulomb_scattering(kt);
    const bool has_coul = coul_on && !em_int
                          && p.ekin >= em::coulomb_table_min_energy<real_t>(type, pd.mass,
                                                                           mm.inv_a23);
    const real_t coul_xs =
        (coul_on && em_int)
            ? hlt->coul_pre(em::hadron_coul_row(kt), mat, p.ekin, p.mfp_coulomb())
        : has_coul ? em::coulomb_xs_per_volume(mm, type, p.ekin,
                                             em::coulomb_secondary_cut(s.range_cut),
                                             real_t(-1), real_t(-1))
                 : real_t(0);
    const real_t d_coul = (coul_xs > real_t(0)) ? -log(rng.uniform()) / coul_xs
                                                : geom::kInfinity<real_t>();

    // ---- hadElastic, a fourth discrete competitor - and the first HADRONIC interaction this
    // stepper has ever drawn.
    //
    // `elastic_xs_per_volume` is `G4CrossSectionDataStore::ComputeCrossSection` for whichever
    // (cross section, model) pair `G4HadronElasticPhysics::ConstructProcess` gives this species
    // - see `hadronic/elastic_wiring.cuh` for the table and for the three rows of it that are
    // easy to guess wrong. It returns zero for a species with no such process (the leptons) and
    // for the antiproton, whose data set P2 refuses and whose high-energy model P5 did not
    // write; the antiproton's refusal is booked on the dying branch below rather than here,
    // because a cross section of zero is not an interaction that could not be applied.
    //
    // THE PARTIAL SUMS ARE KEPT, and that is the point of `MaterialXs` being a struct: the
    // target element is drawn from the CUMULATIVE array this call leaves behind, at this energy
    // and in this material, and `G4HadronicProcess::PostStepDoIt` relies on the same pairing.
    // A draw against a stale array picks an element by another energy's cross sections and
    // nothing complains.
    //
    // Conditional on the flag and on the species, so a proton run with elastic switched off and
    // every alpha, deuteron, triton and muon consume exactly the uniforms they consumed before.
    //
    // P25: FOR A REAL NUCLEUS THIS IS `ionElastic`, not hadElastic - `G4IonElasticPhysics`' own
    // process on GenericIon's manager, `elastic_channel(kGenericIon) == kIonDiffuse` - and it
    // needs the nuclide: `h.z`/`h.a` are the track's (Z, A), zero for every other species, which
    // ignores them. The one flag gates both, as `HadronicWiring::hadron_elastic` gates every
    // elastic channel. One thing about ties, measured as nothing and said rather than coded:
    // GenericIon's manager holds `ionInelastic` BEFORE `ionElastic` (species_processes.csv), so
    // an exact tie of the two lengths is the inelastic's in Geant4 and the elastic's below,
    // where hadElastic is ahead for every other species. Two lengths drawn from independent
    // uniforms are equal with probability zero; the selection order is not worth a branch in
    // the one kernel whose ptxas this project has fought hardest (V195, V202).
    hadronic::xs::MaterialXs<real_t> el_mxs{};
    // Not for a muon: it has neither process.
    const bool is_muon = (kt == ParticleType::kMuonMinus || kt == ParticleType::kMuonPlus);
    const real_t e_elastic =
        (had_int && had.hadron_elastic && !is_muon)
            ? em::hadronic_integral_energy<real_t>(hlt->elastic, had_shape, peak_row, mat, p.ekin,
                                                   p.mfp_elastic())
            : p.ekin;
    const real_t el_xs =
        had.hadron_elastic
            ? had::elastic_xs_per_volume<real_t>(had.elastic, mm, type, e_elastic, el_mxs, h.z,
                                                 h.a)
            : real_t(0);
    const real_t d_elastic = (el_xs > real_t(0)) ? -log(rng.uniform()) / el_xs
                                                 : geom::kInfinity<real_t>();

    // ---- `<species>Inelastic`, a FIFTH discrete competitor and the one P15 adds.
    //
    // THE PARTIAL SUMS ARE DELIBERATELY NOT KEPT HERE, which is the opposite of what the
    // elastic branch above does, and the reason is `G4HadronicProcess::PostStepDoIt`: for a
    // charged projectile it RECOMPUTES the cross section at the END of the step (the integral
    // approach) and `SampleZandA` then draws the element from THAT array. Keeping this one and
    // handing it to the interaction kernel would select a target by the pre-step energy's
    // cross sections for every species whose `fXSType` is not `fHadNoIntegral` - which is every
    // charged hadron here. `had::run_inelastic` builds its own, at the energy the step ended
    // with, and the rejection against the cross section drawn with is the stepper's own, below.
    //
    // Conditional on the flag and on the species, so a run with inelastic switched off and
    // every species QBBC gives no inelastic process - the muons, pi0 and the antiproton, whose
    // data set P2 refuses - consume exactly the uniforms they consumed before P15. That
    // matters twice over here: the proton's and the alpha's B1 doses are the numbers this
    // project is judged on, and the antiproton is the one charged hadron with neither an
    // elastic nor an inelastic process, so its stream must be untouched by both.
    // ONE CALL, AND NO `MaterialXs` IN THIS FRAME. `inelastic_length` computes the cross
    // section, keeps its partial sums on its OWN `__noinline__` frame and draws
    // `-log(u)/sigma`; the sums are discarded because `G4HadronicProcess::PostStepDoIt`
    // recomputes them at the END of the step anyway. Written out here with the array as a local
    // - which is how it was first - the proton and antiproton units died with
    // `ptxas ... 0xC0000005 (ACCESS_VIOLATION)` even with `inelastic_xs_per_volume` and
    // `choose_inelastic_model` both already `__noinline__`. See that function's header and
    // docs/RISK.md V55/V63.
    //
    // `h.z`/`h.a` are zero for everything but a real nuclide, which is what
    // `inelastic_projectile` wants: only the `kGenericIon` row reads them, and the
    // Glauber-Gribov nucl-nucl component needs the projectile's OWN (Z, A) rather than
    // G4GenericIon's placeholder.
    //
    // TWO FLAGS, ONE GATE. `ion_inelastic` switches the five species Geant4 names separately -
    // `had::is_ion_inelastic_species` - and off, a d/t/He3/alpha/ion draws NO uniform here,
    // which is exactly what `/process/inactivate alphaInelastic` does on the Geant4 side and
    // what the sweep's ion column needs held on BOTH sides at once. The proton is deliberately
    // not in that set: `protonInelastic` stays on and its hole is reported instead.
    real_t inel_xs = real_t(0);
    const bool inelastic_on =
        had.hadron_inelastic && (had.ion_inelastic || !had::is_ion_inelastic_species(kt));
    const real_t e_inelastic =
        (had_int && inelastic_on && !is_muon)
            ? em::hadronic_integral_energy<real_t>(hlt->inelastic, had_shape, peak_row, mat, p.ekin,
                                                   p.mfp_inelastic())
            : p.ekin;
    const real_t d_inelastic =
        inelastic_on
            ? had::inelastic_length<real_t>(had.inelastic, mm, type, e_inelastic, h.z, h.a, rng,
                                            inel_xs)
            : geom::kInfinity<real_t>();

    // ---- `muonNuclear`, for mu- and mu+ only (P19).
    //
    // `G4MuonNuclearProcess` with `G4KokoulinMuonNuclearXS` and `G4MuonVDNuclearModel`, one
    // process object registered on both muons. A compile-time branch in effect: `type` is
    // `run_step_hadron`'s template parameter, so `is_muon` folds to false in the other eleven
    // instantiations and they draw nothing and carry nothing here - which is the property
    // P8d measured for `step_neutral`'s neutron-only branches and the reason the muon's
    // process is written here rather than routed through `inelastic_channel`, whose data sets
    // and model list are the hadrons'.
    //
    // DRAWN ON EVERY MUON STEP, because the cross section is never zero: the Kokoulin table
    // clamps below its 1 GeV node (docs/RISK.md V178), so a 50 MeV muon has the 1 GeV muon's
    // cross section - 7.7e-8 /mm in water, a 13 km mean free path. It is Geant4's number and it
    // moves every muon's random stream by one uniform a step; what it almost never does in a
    // phantom is fire.
    real_t munuc_xs = real_t(0);
    const real_t d_munuc =
        (is_muon && had.muon_nuclear)
            ? had::emextra_length<real_t>(had.emextra, had::EmExtraProcess::kMuonNuclear, mat,
                                          mm, p.ekin, rng, munuc_xs)
            : geom::kInfinity<real_t>();

    // ---- `muBrems` and `muPairProd`, for mu- and mu+ only (P46, docs/RISK.md V346-V347).
    //
    // G4EmBuilder::ConstructCharged registers one G4MuBremsstrahlung and one G4MuPairProduction
    // on both muons (QBBC reaches 100 TeV, so `isHEP`). Both are discrete in every B1 material -
    // the sub-cut losses are 4e-10 MeV/mm and 0 - and until P46 neither was drawn: at 10 GeV in
    // water Geant4's tape puts 0.13% of the trapezoid's dose in their showers. The cuts are the
    // processes' SECONDARY particles': the photon's for the brem, the POSITRON's for the pair.
    // The rate is the process's lambda table since P52 - one vector for both muons, linear between
    // its nodes, a zero at its first (`em/hadron_lambda.cuh`) - at the energy the process keeps (fEmIncreasing in every
    // material: a new one only after 20% of it is lost). Each length is drawn
    // only where its cross section is non-zero - above 100 MeV and 850 MeV - so a muon below
    // those consumes the uniforms it did before.
    //
    // P53: hBrems and hPairProd of pi+-, K+-, p and pbar are the same two processes with another model behind them, so the
    // lines serve both; `radiates` folds, and in an ion's or a hyperon's kernel nothing is left of them.
    const int rad_row = em::radiative_row(kt);
    const bool radiates = rad_row >= 0;
    const int rad_at = radiates ? rad_row : 0;
    real_t mubrem_xs = real_t(0), mupair_xs = real_t(0);
    if (radiates && em_int) {
      const auto kept = [&](real_t& e_kept) {
        return em::integral_energy(em::XsShape::kIncreasing, real_t(0), em::LepTwoPeaks<real_t>{}, p.ekin, real_t(0), e_kept);
      };
      mubrem_xs = hlt->lam(hlt->rad_brem[rad_at][mat], kept(p.mfp_brem()));
      mupair_xs = hlt->lam(hlt->rad_pair[rad_at][mat], kept(p.mfp_pair()));
    } else if (radiates) {
      em::mu_radiative_xs<real_t>(mm, type, p.ekin, mm.cut_gamma, mm.cut_positron, mubrem_xs,
                                  mupair_xs);
    }
    const real_t d_mubrem = (mubrem_xs > real_t(0)) ? -log(rng.uniform()) / mubrem_xs
                                                    : geom::kInfinity<real_t>();
    const real_t d_mupair = (mupair_xs > real_t(0)) ? -log(rng.uniform()) / mupair_xs
                                                    : geom::kInfinity<real_t>();

    // Continuous-loss limit, G4VEnergyLossProcess::AlongStepGetPhysicalInteractionLength with
    // the mu/hadron step function (0.2, 0.1 mm).
    const real_t finR = em::kHadronFinalRange<real_t>();
    const real_t dRoR = em::kHadronDRoverRange<real_t>();
    const real_t max_step =
        (range > finR) ? range * dRoR + finR * (real_t(1) - dRoR) * (real_t(2) - finR / range)
                       : range;

    // ---- MULTIPLE SCATTERING: URBAN FOR THE IONS, WENTZELVI FOR EVERYTHING ELSE HERE.
    //
    // `uses_wentzel_msc` in core/particle.cuh carries the table and its provenance
    // (`G4EmBuilder::ConstructLightHadrons` calls SetEmModel on the light hadrons' and the
    // muons' `G4hMultipleScattering`; nothing calls it on the ions', and
    // `G4hMultipleScattering::InitialiseProcess` then defaults to `new G4UrbanMscModel()`).
    // Until P14b that predicate named a SUBSTITUTION - every ion was run through WentzelVI
    // because this file's Urban had only the electron's stepping half - and now it is a
    // dispatch.
    //
    // THE BRANCH COSTS NOTHING AT RUN TIME and that is why it is written as one. `type` is
    // `kType`, a template parameter of `run_step_hadron`, so `uses_wentzel_msc(type)` is a
    // compile-time constant in each of the thirteen instantiations: the proton kernel contains
    // no Urban code and the alpha kernel contains no WentzelVI code. Writing it as a run-time
    // branch instead would put both models' registers and both models' inlined tables into
    // every kernel, which docs/RISK.md V55 says is the thing that kills ptxas in this file.
    //
    // AND `kUrbanIonMscWired` IS TRUE SINCE P8e, so this really is Urban for the five species
    // Geant4 gives an Urban model and WentzelVI for the eight it does not. It was false for one
    // package because ptxas would not compile the branch in a translation unit holding eighteen
    // kernels: docs/RISK.md V63 is the wall and V65 is the split that removed it.
    const bool urban_msc = kUrbanIonMscWired && !uses_wentzel_msc(kt);

    // What every process but multiple scattering allows: G4VMultipleScattering's physStepLimit, and the
    // `currentMinimalStep` its model is asked with - all the lengths drawn above, not the loss's limit alone (V1066).
    real_t t_other = fmin(max_step, fmin(d_delta, d_decay));
    t_other = fmin(fmin(t_other, fmin(d_coul, d_elastic)), fmin(d_inelastic, range));
    // Behind `is_muon` and not merely an `fmin` with 1e30, because a hadron crossing a
    // near-vacuum can have a range past 1e30 mm and an unconditional `fmin` would then clip its
    // step; for the eleven other species the line does not exist after `is_muon` folds.
    if (is_muon) { t_other = fmin(t_other, d_munuc); }
    if (radiates) { t_other = fmin(t_other, fmin(d_mubrem, d_mupair)); }

    const real_t safety = geom::compute_safety(s.geometry, p.volume, p.pos);
    rep.safety = safety;

    // WentzelVI's state, live only on the !urban_msc side.
    constexpr real_t kCosThetaLim = real_t(-1);  // G4EmParameters::MscThetaLimit() = pi
    em::WentzelMscState<real_t> st{};
    em::WentzelElementXs<real_t> els{};
    // Urban's, and deliberately two scalars and nothing else: everything the model needs is
    // computed inside the three `urban_hadron_*` functions above. Read their shared header
    // before moving any of it back here - the kernel body is where it cannot go.
    real_t urban_lambda0 = real_t(0);
    em::MscStep<real_t> urban_state{};

    real_t t_msc = geom::kInfinity<real_t>();
    if (urban_msc) {
      const auto lim = urban_hadron_limit(mm, pd, p.ekin, range, safety, fmin(max_step, range),  // not t_other: V1125
                                          s.processes.multiple_scattering, rng, p.msc_tlimit);
      urban_lambda0 = lim.lambda0;
      t_msc = lim.t_msc;
    } else {
      // No table here either, but for a different reason: WentzelVI's transport cross section
      // is closed-form, so lambda comes straight from wv_transport_xs. That call also fills
      // the per-element single-scattering tables the sampler needs to pick which atom a
      // discrete scatter happened on, which is why it is made even where only lambda is wanted.
      st.range = range;
      st.pre_kin_energy = p.ekin;
      st.eff_kin_energy = p.ekin;
      st.single_scattering_mode = false;
      // The material's angle. Until V1056 this was the first element's, and where that is hydrogen - water, tissue,
      // bone - `SetupTarget` stops a proton at 90 degrees: below 7 MeV every element was then cut there.
      st.cos_tet_max_nuc = em::wentzel_cos_tet_max_nuc(pd, p.ekin, mm.inv_a23, kCosThetaLim);
      // Two different cross sections, and taking one for the other switches multiple scattering
      // off without saying so. wv_transport_xs called with cos_theta = 1 *returns* the transport
      // cross section above that angle, which is identically zero; what it is called for here is
      // its out-parameter xtsec, the total single-scattering rate, and the per-element table the
      // sampler picks an atom from. lambda_eff is the transport mean free path over the whole angular
      // range and comes from the model's table, which is made with a cut of zero (V1056).
      //
      // The first version of this took the return value. lambda_eff was then 1e30, every step
      // fell into single-scattering mode with a zero rate, and wv_sample_scattering returned the
      // incoming direction unchanged: a proton beam that never scattered at all, with no error
      // and no warning anywhere.
      em::wv_transport_xs(mm, pd, type, p.ekin, cut, kCosThetaLim, real_t(1),
                          st.cos_tet_max_nuc, els, st.xtsec);
      if (s.processes.multiple_scattering) {
        if (s.wv_lepton == nullptr) { em::wentzel_table_missing(); }
        st.lambda_eff = s.wv_lepton->hadron.lambda_at(type, mat, p.ekin);
        t_msc = em::wv_step_limit(mm, pd, type, p.ekin, range, st.lambda_eff,
                                  st.cos_tet_max_nuc, kCosThetaLim, safety, s.range_cut,
                                  t_other, em::kHadronFacRange<real_t>());
      }
    }

    // The true path length this step would take if geometry did not interrupt it.
    const real_t t_step = fmin(t_other, t_msc);

    // The conversion between the true and the geometric length. What it needs at the mean energy of the step comes
    // from `wentzel_hadron_mean` or `urban_hadron_geom_path`, both out of line, and `st` and `els` are read in the
    // WentzelVI branch alone: in an Urban kernel their 264 bytes are then dead. A second inlined expansion of
    // `energy_from_range_for` in every ion kernel is what killed ptxas once.
    auto at_mean = [&](em::WentzelMscState<real_t>& w, real_t t) {
      wentzel_hadron_mean(s, mm, h, type, mat, range, t, w);
    };
    real_t z_step = t_step;
    if (urban_msc) {
      if (s.processes.multiple_scattering) {
        z_step = urban_hadron_geom_path(s, mm, h, mat, urban_lambda0, range, t_step, p.ekin,
                                        urban_state);
      }
    } else if (s.processes.multiple_scattering) {
      z_step = em::wv_geom_path(st, t_step, at_mean);
    }

    const bool hits_boundary = (d_boundary < z_step);
    const real_t geom_step = hits_boundary ? d_boundary : z_step;

    real_t step_len = geom_step;
    if (s.processes.multiple_scattering) {
      if (urban_msc) {
        step_len = em::urban_true_path(geom_step, t_step, urban_state);
      } else {
        auto recompute = [&](real_t cos_min, real_t& xt) {
          return em::wv_transport_xs(mm, pd, type, st.eff_kin_energy, cut, kCosThetaLim,
                                     cos_min, st.cos_tet_max_nuc, els, xt);
        };
        // "Protection against wrong t->g->t conversion", G4VMultipleScattering::AlongStepDoIt.
        step_len = fmin(em::wv_true_path(st, geom_step, at_mean, recompute), t_other);
      }
    }
    // See the note in step_lepton: the true path, which is what the energy loss below is
    // computed against and what G4Step::GetStepLength reports.
    rep.true_length = step_len;

    // A discrete process fires only if it was the limiting true length and geometry did not
    // cut in first. Decay is tested FIRST and strictly, so a tie goes to the delta ray - which
    // is arbitrary, exactly as Geant4's is: `G4SteppingManager::DefinePhysicalStepLength` keeps
    // the smallest with a strict `<`, so the winner of a tie is whichever process the process
    // manager holds first, which is the order the physics list registered them in. A tie between
    // two continuous distributions has probability zero; what it must not do is fire both.
    const bool decays = !hits_boundary && (d_decay <= t_step) && (d_decay < d_delta);
    const bool emits_delta = !hits_boundary && !decays && (d_delta <= t_step);
    // P46: the muon's two radiative processes, after muIoni and before CoulombScat - the
    // manager's order for mu+- (`species_processes.csv`: msc, muIoni, muBrems, muPairProd,
    // CoulombScat, muonNuclear, Decay); a hadron's hBrems and hPairProd stand in the same place.
    const bool emits_mu_brem = radiates && !hits_boundary && !decays && !emits_delta
                               && (mubrem_xs > real_t(0)) && (d_mubrem <= t_step);
    const bool emits_mu_pair = radiates && !hits_boundary && !decays && !emits_delta
                               && !emits_mu_brem && (mupair_xs > real_t(0))
                               && (d_mupair <= t_step);
    const bool mu_radiates = emits_mu_brem || emits_mu_pair;
    // Coulomb scattering last, as in step_lepton: `G4EmBuilder::ConstructLightHadrons`
    // registers msc, hIoni, hBrems, hPairProd and then G4CoulombScattering, and G4DecayPhysics
    // runs before G4EmStandardPhysics in QBBC's constructor list - so Decay is ahead of every EM
    // process on the manager and CoulombScat is behind all of them. See the note on ties above.
    const bool coulomb_scatters =
        !hits_boundary && !decays && !emits_delta && !mu_radiates && (d_coul <= t_step);
    // And hadElastic after both, because `G4HadronElasticPhysicsXS` is registered after
    // `G4EmStandardPhysics` and `G4DecayPhysics` in QBBC's constructor list - so it is last on
    // the process manager and loses every tie. `ref/oracle/species_processes.csv` has the order
    // the constructed QBBC actually holds.
    const bool scatters_elastic = !hits_boundary && !decays && !emits_delta
                                  && !coulomb_scatters && (d_elastic <= t_step);
    // And `<species>Inelastic` LAST of all, because it is last on the process manager.
    // `ref/oracle/species_processes.csv` has the order a constructed QBBC holds and the
    // inelastic process is the final row of every species that has one - proton:
    // `Transportation, msc, hIoni, hBrems, hPairProd, CoulombScat, hadElastic,
    // protonInelastic`; alpha: `Transportation, msc, ionIoni, hadElastic, alphaInelastic`. So
    // it loses every tie, which is the same rule the four above follow and for the same
    // reason: `G4SteppingManager::DefinePhysicalStepLength` keeps the smallest with a strict
    // `<`, so a tie goes to whichever process the manager holds first.
    const bool interacts_inelastic = !hits_boundary && !decays && !emits_delta
                                     && !coulomb_scatters && !scatters_elastic
                                     && (d_inelastic <= t_step);
    // `muonNuclear` after everything else here (P19). The manager's dump puts it BEFORE `Decay`
    // for the muons (`G4EmExtraPhysics` registers ahead of `G4DecayPhysics`' manager entry),
    // which would make it win a tie with the decay; `decays` is tested first above for every
    // species and reordering that test is not worth a measure-zero event, so a tie with a
    // decay goes to the decay here. `munuc_xs > 0` for the reason `step_lepton` gives for its
    // `enuc_xs`: a length of 1e30 is not a process.
    const bool interacts_muon_nuclear = is_muon && !hits_boundary && !decays && !emits_delta
                                        && !mu_radiates && !coulomb_scatters && !scatters_elastic
                                        && !interacts_inelastic && (munuc_xs > real_t(0))
                                        && (d_munuc <= t_step);

    // Read back out as G4StepPoint::GetProcessDefinedStep would report it. See the same block
    // in step_lepton.
    if (hits_boundary) {
      rep.status = StepStatus::fGeomBoundary;
      rep.process = ProcessId::fTransportation;
    } else if (decays) {
      rep.status = StepStatus::fPostStepDoItProc;
      rep.process = ProcessId::fDecay;
    } else if (emits_delta) {
      rep.status = StepStatus::fPostStepDoItProc;
      rep.process = ProcessId::fIonisation;
    } else if (emits_mu_brem) {
      rep.status = StepStatus::fPostStepDoItProc;
      rep.process = ProcessId::fBremsstrahlung;
    } else if (emits_mu_pair) {
      rep.status = StepStatus::fPostStepDoItProc;
      rep.process = ProcessId::fPairProdByCharged;
    } else if (coulomb_scatters) {
      rep.status = StepStatus::fPostStepDoItProc;
      rep.process = ProcessId::fCoulombScattering;
    } else if (scatters_elastic) {
      rep.status = StepStatus::fPostStepDoItProc;
      rep.process = ProcessId::fHadronElastic;
    } else if (interacts_inelastic) {
      rep.status = StepStatus::fPostStepDoItProc;
      rep.process = ProcessId::fHadronInelastic;
    } else if (interacts_muon_nuclear) {
      rep.status = StepStatus::fPostStepDoItProc;
      rep.process = ProcessId::fMuonNuclear;
    } else {
      rep.status = StepStatus::fAlongStepDoItProc;
      rep.process = ProcessId::fIonisation;
    }

    // ---- continuous loss, verbatim from G4VEnergyLossProcess::AlongStepDoIt.
    //
    // Not the pure range inversion step_lepton uses. Geant4 takes dE/dx times the length and
    // only inverts the range when that product exceeds linLossLimit (0.01) of the energy,
    // and the difference is not academic:
    //
    //   * A range inversion needs a *tabulated* range on both sides. In a material with no
    //     stopping power - the vacuum a beam is launched through - the range is effectively
    //     infinite, the inverse lookup saturates at the top of the table, and the "energy went
    //     up, so the track must have stopped" guard below then kills the proton before it
    //     reaches the phantom. That is exactly what the first run of this stepper did: 2000
    //     protons, 100 MeV each, zero deposited.
    //   * For the short steps a boundary produces, dE/dx times length is also the more
    //     accurate of the two: it does not difference two large nearly-equal ranges.
    const real_t e_before = p.ekin;
    real_t e_after = real_t(0);
    real_t loss;
    // `G4EmParameters::LinearLossLimit` is 0.01 - and `G4ionIonisation`'s constructor calls
    // `SetLinearLossLimit(0.02)`, which overrides it for every species that process is
    // registered for. So the alpha, He3 and a generic ion invert the range table at twice the
    // fractional loss the proton does, and this was a flat 0.01 for all of them until the ion
    // needed the distinction. It changes which of the two expressions computes a step's loss,
    // not the loss - both are `G4VEnergyLossProcess::AlongStepDoIt`'s, and the long branch is
    // the accurate one - so it moves a stepped alpha's numbers slightly and cannot move a
    // total.
    const real_t kLinLossLimit =
        uses_ion_ionisation(kt) ? real_t(0.02) : real_t(0.01);
    if (step_len >= range || e_before <= em::kHadronTrackingCut<real_t>()) {
      loss = e_before;
    } else {
      loss = step_len * s.hadron_range->dedx_for(mm, h, mat, e_before);
      if (loss > e_before * kLinLossLimit) {
        loss = e_before
               - s.hadron_range->energy_from_range_for(
                     mm, h, mat, fmax(range - step_len, real_t(0)), e_before);
      }
      // Not held above 0, for Geant4 does not until the energy is set: where 11.1.1's range table of a negative hadron runs backwards
      // (problem 2531, V1057; G4GPU_LOSS_TABLES=11.1.1) the inversion gives more energy than the track has, and it leaves with that (V1077).
      loss = fmin(loss, e_before);

      // ---- P26: "Corrections, which cannot be tabulated" - `currentModel->CorrectionsAlongStep`
      // under `if(isIon)`, where `AlongStepDoIt` calls it: on the mean loss, before the
      // fluctuations. `isIon` is `G4EmTableUtil::CheckIon`'s - He3 and every real nucleus, not the
      // alpha, deuteron or triton - and the correction acts only on a step that loses 5% or more
      // (`em::ion_corrections_along_step`).
      if (h.is_real_ion() || em::uses_dynamic_effective_charge(type)) {
        loss = em::ion_corrections_along_step<real_t>(mm, h, e_before, loss);
        loss = fmin(fmax(loss, real_t(0)), e_before);
      }

      // ---- energy-loss fluctuations.
      //
      // The mean the stopping power gives is replaced by a sample around it. This is what
      // gives the Bragg peak its distal width: two protons that lose the mean at every step
      // stop at the same depth, and Geant4's do not. G4VEnergyLossProcess samples this on
      // every step of every charged particle unless the physics list asks for
      // fDummyFluctuation, so it is unconditional here too.
      //
      // *Which* model is a per-species decision and not a constant: G4EmBuilder registers
      // G4ionIonisation for alpha and He3 and G4hIonisation for everything else here, and the
      // two ask G4EmStandUtil::ModelOfFluctuations for different models. See
      // uses_ion_fluctuations in core/particle.cuh, which carries the whole table and the
      // reason it is a table. An alpha has never used the Urban model in a stock physics
      // list and a proton has never used the ion one; the two have the same mean, so choosing
      // wrongly costs nothing in a total dose and everything in a straggling width - which is
      // why this was wrong here for as long as it was.
      //
      // tcut is min(production cut, tmax), which is the same argument AlongStepDoIt passes.
      if (loss < e_before) {
        const real_t tmax = em::hadron_max_secondary_energy(pd, e_before);
        const real_t tcut = fmin(cut, tmax);
        if (ionisation_fluctuates_as_ion(kt, e_before)) {
          // THE EFFECTIVE CHARGE SQUARED, and which species get one is `isIon`.
          //
          // `G4IonFluctuations` only ever sees an effective charge through
          // `SetParticleAndCharge`, which `G4VEnergyLossProcess::PostStepGetPhysicalInteraction
          // Length` calls under `if(isIon)` with the `q2` it just read from
          // `currentModel->ChargeSquareRatio(track)`. `G4EmTableUtil::CheckIon` leaves `isIon`
          // false for deuteron, triton, alpha+ and alpha by name, so an ALPHA keeps the bare 4
          // (`G4IonFluctuations::InitialiseMe` sets `effChargeSquare = charge*charge`) - and
          // He3 and every real nucleus do not, because neither is on that exclusion list.
          //
          // The comment this replaces said "a generic ion will need the real ratio here"; it
          // was also He3's, which was not transported when it was written.
          const real_t q2 =
              (h.is_real_ion() || em::uses_dynamic_effective_charge(kt))
                  ? em::hadron_charge_sq_ratio<real_t>(mm, h, e_before)
                  : pd.charge * pd.charge;
          loss = em::sample_ion_fluctuation(mm, pd, e_before, tcut, tmax, step_len, loss, q2,
                                            rng);
        } else {
          loss = em::sample_fluctuation(mm, pd, e_before, tcut, tmax, step_len, loss,
                                        pd.charge * pd.charge, rng);
        }
        loss = fmin(loss, e_before);
      }
      e_after = e_before - loss;
      loss = fmax(loss, real_t(0));  // `finalT = preStepKinEnergy - eloss`, and only then `eloss = std::max(eloss, 0.0)`
    }

    // ---- nuclear stopping, G4NuclearStopping::AlongStepDoIt.
    //
    // Applied to the energy *after* ionisation, evaluated at the mean of the pre- and post-step
    // energies, capped at the pre-step energy, and deposited locally. The guard is the model's
    // own and lives inside nuclear_stopping_dedx: above z1^2 MeV per nucleon it returns zero,
    // which is why a 100 MeV proton pays nothing for this call but a stopping one does.
    //
    // AND ONLY WHEN THE PHYSICS LIST REGISTERS THE PROCESS, WHICH QBBC DOES NOT.
    //
    // This was unconditional. `ref/oracle/species_processes.csv` lists every process on every
    // species' process manager in the constructed QBBC and there is no `nuclearStopping` row
    // for any of them: `G4EmParameters::maxNIELEnergy` initialises to 0.0, so
    // G4EmStandardPhysics never constructs the process to hand out. See
    // uses_nuclear_stopping in core/particle.cuh - which is now `false` for everything, and is
    // still a predicate because `/process/em/setMaxNIEL` turns it on and the source's
    // four-species split is then the right answer.
    if (uses_nuclear_stopping(kt) && e_after > real_t(0) && step_len > real_t(0)) {
      const real_t t_mean = real_t(0.5) * (e_before + e_after);
      const real_t nl = fmin(step_len * em::nuclear_stopping_dedx(mm, type, t_mean), e_before);
      if (nl > real_t(0)) {
        e_after = fmax(e_after - nl, real_t(0));
        loss = e_before - e_after;
        // G4Step::GetNonIonizingEnergyDeposit. Part of edep, not additional to it.
        rep.non_ionizing = nl;
      }
    }

    if (s.geometry.volumes[p.volume].score_index >= 0) { edep = loss; }
    p.ekin = e_after;

    p.pos = p.pos + geom_step * p.dir;
    if (hits_boundary) {
      p.pos = p.pos + geom::kPushDistance<real_t>() * p.dir;
      p.volume = geom::resolve_after_step(s.geometry, next_volume, p.pos);
      // fMinimal refreshes its step limit at a boundary and nowhere else - not even on the
      // first step of a track, which is what makes this three states rather than two. See
      // em::kMscAtBoundary. The field stays dead for a WentzelVI species, whose step limit
      // carries nothing between steps.
      if (urban_msc) { p.msc_tlimit = em::kMscAtBoundary<real_t>(); }
      // P52: the integral approach's energies survive a boundary into the same material and no
      // other - Geant4 compares the couple (EM) or the material (hadronic), not the volume.
      if (hlt != nullptr
          && (p.volume == geom::kOutsideWorld
              || geom::material_at(s.geometry, p.volume, p.pos) != mat)) {
        p.forget_mfp_energies(!urban_msc);
      }
    }
    // ---- the scattering itself, G4VMultipleScattering::AlongStepDoIt.
    //
    // `G4EmParameters::MuHadLateralDisplacement` is false, and for Urban - the ions - that is no displacement at all. For
    // WentzelVI it is only the random part of one: `SampleScattering` still walks the step in halves, turned by the first
    // one's angle and by every single scatter, and returns where that ends against the straight line (V1066). Until then
    // this function threw it away, and a proton's lateral spread came from its angles between whole steps alone.
    if (s.processes.multiple_scattering) {
      if (urban_msc) {
        // G4VMultipleScattering::AlongStepDoIt's own guard: a step that ran out the whole
        // range is not scattered, and neither is one below geomMin. The rest of the guards are
        // inside urban_sample_scattering, where Geant4 has them.
        if (step_len < range && step_len > em::kGeomMin<real_t>()) {
          p.dir = urban_hadron_scatter(s, mm, h, mat, urban_lambda0, p.dir, step_len,
                                       geom_step, range, e_before, rng);
        }
      } else if (step_len < range && step_len > em::kGeomMin<real_t>()) {  // the same guard
        const auto sc = em::wv_sample_scattering(mm, pd, type, st, els, cut, kCosThetaLim, p.dir,
                                                 em::kHadronLateralDisplacement<real_t>(), rng);
        p.dir = sc.dir;
        msc_displace(s, p, sc.displacement);
      }
    }
    traj.add(pos_before, p.pos, type, p.event, p.rng_key);  // after the displacement, as in step_lepton

    // P52: G4VEnergyLossProcess::PostStepDoIt's first two acts - forget the cached value, then keep
    // the interaction with probability lambda(E_post)/preStepLambda.
    bool delta_accepted = true;
    if (emits_delta && em_int) {
      p.mfp_ioni() = real_t(0);
      delta_accepted =
          p.ekin > real_t(0)
          && em::integral_accept(
              delta_xs, hlt->ioni_post(mm, h, ioni_row, mat, p.ekin, ekin_pre_step), rng);
    }
    if (emits_delta && p.ekin > real_t(0) && delta_accepted) {
      // A real ion reaches here only with `h.spin_known` (its rate is zero otherwise).
      const auto d = h.is_real_ion() ? em::sample_ion_delta<real_t>(h, p.ekin, cut, p.dir, rng)
                                     : em::sample_hadron_delta<real_t>(type, p.ekin, cut, p.dir,
                                                                       rng);
      if (d.produced) {
        em.pos = p.pos;
        em.volume = p.volume;
        em.event = p.event;
        em.push(ParticleType::kElectron, d.delta_dir, d.delta_ekin, p.event);
        p.ekin = d.primary_ekin;
        p.dir = d.primary_dir;
      }
    }

    // ---- P46: `muBrems` / `muPairProd` PostStepDoIt on the post-step state, as the delta ray
    // above: the element from the model's G4EmElementSelector (one uniform where the
    // material has more than one element), then the model's
    // SampleSecondaries. Every secondary is pushed - G4VEnergyLossProcess applies no cut to them
    // (ApplyCuts is false), and a pair's electron or positron may be below the cut - in
    // Geant4's push order, the brem's photon, the pair's electron then positron.
    if (emits_mu_brem) { p.mfp_brem() = real_t(0); }
    if (emits_mu_pair) { p.mfp_pair() = real_t(0); }
    if (mu_radiates && p.ekin > real_t(0)
        && (!em_int
            || em::integral_accept(emits_mu_pair ? mupair_xs : mubrem_xs,
                                   hlt->lam(emits_mu_pair ? hlt->rad_pair[rad_at][mat] : hlt->rad_brem[rad_at][mat],
                                            p.ekin),
                                   rng))) {
      const em::MuRadFinalState<real_t> fs = em::mu_radiative_sample<real_t>(
          s.hadron_range->pair_sampling[rad_at], mm, emits_mu_pair, p.ekin, pd.mass, mm.cut_gamma,
          mm.cut_positron, p.dir, rng,
          emits_mu_pair ? element_selectors(s).rad_pair[rad_at][mat] : element_selectors(s).rad_brem[rad_at][mat],
          rad_row > 0, pd.spin);
      if (fs.n > 0) {
        em.pos = p.pos;
        em.volume = p.volume;
        em.event = p.event;
        for (int k = 0; k < fs.n; ++k) {
          em.push(fs.sec_type[k], fs.sec_dir[k], fs.sec_ekin[k], p.event);
        }
        p.ekin = fs.primary_ekin;
        p.dir = fs.primary_dir;
      }
    }

    // ---- G4CoulombScattering::PostStepDoIt, on the POST-step state. See coulomb_apply.
    if (coulomb_scatters && p.ekin > real_t(0)) {
      if (em_int) { p.mfp_coulomb() = real_t(0); }
      coulomb_apply(s, p, type, mat, coul_xs, rng, em, edep, rep,
                    em_int ? hlt->coul_post(em::hadron_coul_row(kt), mat, p.ekin) : real_t(-1));
    }

    // ---- G4HadronElasticProcess::PostStepDoIt, on the POST-step state.
    //
    // After the continuous loss and the scattering, for the reason the decay branch gives: the
    // order is every AlongStepDoIt, then the one PostStepDoIt that won, so the elastic scatter
    // sees the energy and direction the step left the hadron with. The cross section it is
    // rejected against is the one the interaction length was drawn with - `el_xs`, at the energy
    // `hadronic_integral_energy` chose - and `elastic_apply` recomputes it at this energy for the
    // integral approach, which for a pion or a proton is a real rejection (`fHadTwoPeaks`).
    if (scatters_elastic && had_int) { p.mfp_elastic() = real_t(0); }
    if (interacts_inelastic && had_int) { p.mfp_inelastic() = real_t(-1); }
    if (scatters_elastic && p.ekin > real_t(0)) {
      // P25: the nuclide for `ionElastic`, as above. The recoil below is pushed with
      // `push_nucleus`, so an ion's elastic recoil off hydrogen is a PROTON track and off
      // C, N, O, Ar, Ca or P a GenericIon one - `G4HadronElastic::ApplyYourself`'s species
      // switch (theProton, theDeuteron, triton, He3, theAlpha, else GetIon(Z, A, 0)).
      const auto er = had::elastic_apply<real_t>(had.elastic, mm, type, p.ekin, p.dir,
                                                 s.range_cut, el_xs, el_mxs, rng, h.z, h.a);
      if (er.interacted) {
        p.dir = er.dir;
        p.ekin = er.energy;
        // Both deposits, with the same value: `G4HadronElasticProcess::PostStepDoIt` proposes
        // the sub-threshold recoil as LOCAL and as NON-IONIZING (note 5 of
        // elastic/elastic_process.cuh), which is what makes elastic scattering contribute to
        // NIEL and not to dose in a scorer that separates them.
        if (er.edep > real_t(0)) {
          if (s.geometry.volumes[p.volume].score_index >= 0) { edep += er.edep; }
          rep.non_ionizing += er.edep;
        }
        if (er.emit_recoil) {
          em.pos = p.pos;
          em.volume = p.volume;
          em.event = p.event;
          // TRANSPORTED, as of P8c. Hydrogen recoils as a proton and the five light nuclei as
          // themselves; everything heavier is `kGenericIon` carrying its own (Z, A), which is
          // what `push_nucleus` is for and what `TrackState::ion_za` holds. This used to read
          // "which has no kernel, so BufferEmitter::push counts it by name with its kinetic
          // energy" - a 200 MeV proton in water lost its oxygen recoils to that ledger, and
          // `build_all.bat`'s depth-dose gate failed on the 515 MeV of them in 6000 protons.
          em.push_nucleus(er.recoil_z, er.recoil_a, er.recoil_dir, er.recoil_ekin, p.event);
        }
        if (er.dropped_secondaries > 0) {
          had::book_refusal<real_t>(had.books, had::HadronicRefusal::kElasticDropped,
                                    er.recoil_ekin);
        }
      }
      if (!er.primary_survives) {
        // `efinal == 0` with no at-rest process: G4HadronElasticProcess proposes fStopAndKill.
        // Fall through to the dying branch, which deposits what is left and asks the at-rest
        // question - the same path a track that ran out of range takes.
        p.ekin = real_t(0);
      }
    }

    // ---- `<species>Inelastic`: the step ENDS HERE and the final state is somebody else's.
    //
    // The stepper has done the whole step - the continuous loss, the multiple scattering, the
    // move to the interaction point, whatever the along-step part emitted - and what is left is
    // the model call, which cannot live in this kernel (docs/RISK.md V188). So the track and
    // the step it just took go into the queue and this function returns without the track: the
    // queue entry IS the track, `run_step_hadron` neither appends it nor calls the hook, and
    // `run_interaction` does both.
    //
    // THE HOOK IS NOT CALLED HERE, and that is deliberate rather than an omission. A stepping
    // action reads `GetNumberOfSecondariesInCurrentStep()`, and calling the hook before the
    // model has run would report zero for every inelastic step in the run. One step, one hook
    // call, with the right count on it - which is what makes the queue entry carry eleven
    // pre-step scalars it would otherwise not need.
    // P52 (docs/RISK.md V1040): ONLY AN ACCEPTED INTERACTION IS QUEUED. PostStepDoIt's first act is
    // the integral approach's rejection, and it is here; a rejected candidate has limited the step
    // and nothing else, and the track goes on below like one whose elastic scatter was rejected.
    if (interacts_inelastic && p.ekin > real_t(0)
        && had::inelastic_accept<real_t>(had.inelastic, mm, type, p.ekin, h.z, h.a, inel_xs, rng)) {
      // ---- `G4EnergyRangeManager::GetHadronicInteraction`, HERE AND NOT IN THE INTERACTION
      // KERNEL, and that is a deliberate reordering of two independent draws.
      //
      // Geant4's order inside `PostStepDoIt` is: the integral-approach rejection, then
      // `SampleZandA`, then the model choice. The port's is: the rejection and the model choice
      // (here, at the end of the step), then the target draw (in the interaction kernel, on its
      // own RNG purpose). The reason is that the model decides WHICH KERNEL runs the entry -
      // ptxas cannot compile four of them into one (`InteractionBucket`'s own comment) - so the
      // bucket has to be known at enqueue.
      //
      // WHAT IT COSTS IS NOTHING, and the reason is Philox's shape rather than an argument
      // about small effects. Each step opens a fresh counter-based stream on
      // `(rng_key, step, purpose)`, so a uniform drawn at the END of a step cannot move any
      // draw earlier in it and cannot reach the next step at all.
      //
      // The model choice itself is `choose_inelastic_model`, which needs the energy, the baryon
      // number and one uniform - no cross-section table and no model code, which is what lets
      // it live in a stepping kernel at all.
      physics::hadronic::ModelChoice mstat = physics::hadronic::ModelChoice::kOk;
      const had::InelasticModel model = had::choose_inelastic_model<real_t>(
          type, p.ekin, had::baryon_number_of(type, h.a), rng, mstat);
      const bool ok =
          (model != had::InelasticModel::kNone)
          && had::enqueue_interaction<real_t>(
                 had.queue, p, had::InteractionKind::kInelastic, type, rep, edep, ekin_pre_step,
                 pos_before, dir_pre_step, volume_pre_step,
                 (p.volume >= 0) ? s.geometry.volumes[p.volume].score_index : -1,
                 static_cast<unsigned int>(em.child_count), em.last_secondary, rep.status,
                 /*xs_at_step_start: rejected above*/ real_t(0), had::bucket_of_model(model), model);
      if (!ok) {
        // TWO DIFFERENT FAILURES AND THEY GET DIFFERENT NAMES, which is what a ledger is for.
        // No model in range is `G4EnergyRangeManager` finding nothing, or more than two
        // competing, or two nested - Geant4's `had005` FatalException, and a tripwire on the
        // transcribed windows. A full queue is a capacity, and `interaction_queue.cuh`'s header
        // has the proof that it cannot happen at the default one. Booking BOTH for either, as
        // this did first, would trip the capacity tripwire on a windows bug.
        //
        // TWO CALLS AND NOT ONE CALL WITH A SELECTED ARGUMENT, and that is ptxas's doing rather
        // than style. Written as `book_refusal(books, kNone ? kNoInelasticModel :
        // kInelasticQueueFull, ekin)` - the same semantics - the GenericIon kernel's ptxas dies
        // with 0xC0000005 (ACCESS_VIOLATION) at -O3, -O2 and -O1 alike and compiles only at -O0,
        // while this `if`/`else` compiles at the default -O3 with a 3,952-byte frame. Isolated
        // commit by commit with that one kernel on its own: docs/RISK.md V195. `step_neutral`'s
        // copy of the same booking keeps the ternary because its unit compiles with it, and
        // making the two agree would move a unit that works for the sake of symmetry.
        if (model == had::InelasticModel::kNone) {
          had::book_refusal<real_t>(had.books, had::HadronicRefusal::kNoInelasticModel, p.ekin);
        } else {
          had::book_refusal<real_t>(had.books, had::HadronicRefusal::kInelasticQueueFull,
                                    p.ekin);
        }
        // And the SIZE counter either way: the interaction happened and no final state came of
        // it. The track is killed with its kinetic energy deposited locally - the conservative
        // disposal, and NOT what Geant4 does with it.
        had::book_refusal<real_t>(had.books, had::HadronicRefusal::kChargedHadronInelastic,
                                  p.ekin);
        rep.status = StepStatus::fStopAndKill;
        if (p.volume >= 0 && s.geometry.volumes[p.volume].score_index >= 0) { edep += p.ekin; }
        // AND THE TRACK'S ENERGY IS ZEROED, which the dying branch below does not have to do
        // and this branch does. A track that runs out of range dies with a few tens of keV
        // left, so leaving `p.ekin` standing is below every tolerance; a 400 MeV kaon killed
        // here leaves 400 MeV standing, and `tests/test_step_hadron.cu`'s per-track energy
        // balance reads it as 397.6 MeV unaccounted for - which is exactly what it did the
        // first time this branch fired. The energy went to the volume; the track has none.
        p.ekin = real_t(0);
        return false;
      }
      if (queued != nullptr) { *queued = true; }
      return false;
    }

    // ---- `muonNuclear`: the step ends here too, into P19's queue (see `step_lepton`'s
    // lepto-nuclear block, which this is the muon's copy of). The muon comes back ALIVE from
    // `G4MuonVDNuclearModel` - unchanged below 563.5 MeV, scattered above - so the interaction
    // kernel writes it back into the pool; a stopped mu- is not this branch's business, its
    // at-rest capture is queued from the dying branch below as P15 wired it.
    if (interacts_muon_nuclear && p.ekin > real_t(0)) {
      const int mslot = (p.volume >= 0) ? s.geometry.volumes[p.volume].score_index : -1;
      if (had.emx_queue.items != nullptr
          && had::enqueue_interaction<real_t>(
                 had.emx_queue, p, had::InteractionKind::kInelastic, type, rep, edep,
                 ekin_pre_step, pos_before, dir_pre_step, volume_pre_step, mslot,
                 static_cast<unsigned int>(em.child_count), had::emitter_last_secondary(em),
                 rep.status, munuc_xs, had::InteractionBucket::kLeptoNuclear,
                 had::InelasticModel::kNone)) {
        if (had.emx_stats != nullptr) { atomicAdd(&had.emx_stats[had::kEmxQueued], 1ull); }
        if (queued != nullptr) { *queued = true; }
        return false;
      }
      // The tripwire and the conservative disposal, as for every other refused interaction in
      // this function; see the queue-full branch of the inelastic block above for why the
      // energy is zeroed as well as deposited.
      had::book_refusal<real_t>(had.books, had::HadronicRefusal::kInelasticQueueFull, p.ekin);
      had::book_refusal<real_t>(had.books, had::HadronicRefusal::kLeptoNuclear, p.ekin);
      rep.status = StepStatus::fStopAndKill;
      if (mslot >= 0) { edep += p.ekin; }
      p.ekin = real_t(0);
      return false;
    }

    // ---- the decay itself, G4Decay::DecayIt on the POST-step state.
    //
    // After the continuous loss and after the scattering, because that is the order Geant4
    // runs them in - AlongStepDoIt for every process, then the one PostStepDoIt that won - so
    // the decay sees the energy and direction the step left the particle with. It deposits
    // nothing: `energyDeposit` in DecayIt is zero on the in-flight branch, and the parent's
    // whole four-momentum goes into the products.
    if (decays) {
      const real_t dir3[3] = {p.dir.x, p.dir.y, p.dir.z};
      decay::DecayProducts<real_t> products;
      decay::sample_decay<real_t>(pdg_code(type), pd.mass, p.ekin, dir3, false, rng, products);
      em.pos = p.pos;
      em.volume = p.volume;
      em.event = p.event;
      if (products.status == decay::DecayStatus::kOK) {
        had::emit_decay_products<real_t>(products, em, had.books);
      } else if (products.status != decay::DecayStatus::kStable) {
        // G4Decay's DECAY101 path: the parent is killed with no secondaries and a zero deposit.
        // kStable is NOT that path and is not a refusal - it is DecayIt returning an untouched
        // particle change, a no-op rather than an error, and P4's DecayStatus says so. It is
        // also unreachable from here, because `decays_in_flight` asked the same question before
        // the length was drawn. Every other status means P4 refused the channel, which cannot
        // happen for the species this stepper transports - so it is counted rather than trusted.
        had::book_refusal<real_t>(had.books, had::HadronicRefusal::kDecayChannel, p.ekin);
      }
      // The step report was already written in the read-back block above -
      // `(fPostStepDoItProc, fDecay)` - and it is NOT rewritten here. This branch used to set
      // `fStopAndKill`, which is wrong twice over. `core/step_report.cuh` reserves
      // `fStopAndKill` for the tracking-cut death and pairs it with `fBelowTrackingCut`, and
      // the port's own at-rest decay below reports `(fStopAndKill, fDecay)` because
      // G4StepStatus has no `fAtRestDoItProc` equivalent here - so an in-flight decay marked
      // `fStopAndKill` was indistinguishable from an at-rest one, and a stepping action
      // counting stopped pions would have counted every pion that decayed in flight as well.
      // `step_lepton`'s in-flight annihilation - the same shape of process, a PostStepDoIt that
      // consumes its primary - leaves `fPostStepDoItProc` standing for exactly this reason.
      return false;
    }

    if (p.ekin >= em::kHadronTrackingCut<real_t>() && p.volume != geom::kOutsideWorld) {
      return true;
    }
  }

  // Dying: whatever is left is deposited here.
  //
  // WHICH DEATH THIS IS matters, because only one of the two has an at-rest process. A track
  // that crossed the world boundary is gone with its energy; a track that ran out of range
  // STOPPED, and a stopped unstable particle is what `G4Decay`'s at-rest branch and P12's
  // stopping processes compete for. The port's stop is at `kHadronTrackingCut` (the 10 um
  // residual-range floor that stood beside it went with P45 for a nucleus and P44 for every
  // species), so the residual kinetic energy is
  // deposited - which is also `G4Decay::DecayIt`'s own `energyDeposit` on the at-rest branch
  // (the parent is at rest by definition, so it is normally zero).
  const bool stopped_in_world = (p.volume >= 0) && (p.volume != geom::kOutsideWorld);
  if (p.volume != geom::kOutsideWorld) { rep.status = StepStatus::fStopAndKill; }  // one that left alive did not stop (V1067)
  if (rep.process == ProcessId::fNotDefined) { rep.process = ProcessId::fBelowTrackingCut; }
  if (p.volume >= 0 && s.geometry.volumes[p.volume].score_index >= 0) { edep += p.ekin; }

  // `!h.is_real_ion()` for the reason the in-flight draw gives: a stopped nuclide's decay is
  // G4RadioactiveDecay's and QBBC registers none.
  if (stopped_in_world && had.decay && !h.is_real_ion()
      && had::decay_at_rest_allowed(type, had.stage)) {
    // The at-rest branch does NOT boost: the products are built in the parent's rest frame and
    // stay there. See P4's `sample_decay`, whose `at_rest` argument is exactly this.
    const real_t dir3[3] = {p.dir.x, p.dir.y, p.dir.z};
    decay::DecayProducts<real_t> products;
    // The products are born when it decays, not when it stopped: AtRestGetPhysicalInteractionLength gives the lengths left
    // times the mean life, 2.2 us for a mu+. A new draw for the lengths left has the same law (V1075).
    em.parent_time += decay::at_rest_interaction_length<real_t>(pdg_code(type), -log(rng.uniform()));
    decay::sample_decay<real_t>(pdg_code(type), pd.mass, p.ekin, dir3, true, rng, products);
    em.pos = p.pos;
    em.volume = p.volume;
    em.event = p.event;
    if (products.status == decay::DecayStatus::kOK) {
      had::emit_decay_products<real_t>(products, em, had.books);
      rep.process = ProcessId::fDecay;
    } else if (products.status != decay::DecayStatus::kStable) {
      had::book_refusal<real_t>(had.books, had::HadronicRefusal::kDecayChannel, p.ekin);
    }
  } else if (stopped_in_world && had.stage == had::HadronicStage::kFinal) {
    // No decay at rest, in the FINAL stage: a stopping process pre-empted it.
    // `G4HadronStoppingProcess::AtRestGetPhysicalInteractionLength` returns 0.0
    // (G4HadronStoppingProcess.cc:115), which is a pre-emption and not a race - no sample of
    // `-log(rand)*tau` beats zero - so a stopped negative hadron is CAPTURED, always.
    //
    // THE STAGE CONDITION IS NOT DECORATION. In stage 1 the three at-rest captures are
    // inactivated on the Geant4 side, so a stopped pi-, K- or mu- decays there and here -
    // `decay_at_rest_allowed` took that branch - and a stopped ANTIPROTON does nothing on
    // either side, because it is stable (so `G4Decay::IsApplicable` is false for it) and its
    // only at-rest process is the one that was switched off.
    //
    // WIRED SINCE P15, and this is where the three counters stopped being the answer. It used
    // to book `kStoppedNegativeHadron`, `kStoppedMuonMinus` or `kStoppedAntiProton` with the
    // whole rest mass - 139.6 MeV for a pi-, 1876 for a pbar - because P12's chain had no
    // caller. It has one now: the capture is queued exactly as an in-flight interaction is, and
    // the same interaction kernel runs `stopping::at_rest`. The three counters remain for the
    // run that has `hadron_at_rest` switched off, which is the only configuration that can
    // still reach them.
    const had::HadronicRefusal r = had::stopped_refusal(type);
    const bool has_arm = had::has_at_rest_arm(type);
    if (had.hadron_at_rest && has_arm && had.queue.items != nullptr) {
      // THE RESIDUAL KINETIC ENERGY IS NOT DEPOSITED TWICE. The dying branch above has already
      // added `p.ekin` to `edep`, which is the port's own stop-at-the-tracking-cut convention
      // and is also `G4Decay::DecayIt`'s `energyDeposit` on the at-rest branch. The queue entry
      // carries that `edep` and the capture's own local deposit is added to it, not in place
      // of it - so the track's last few tens of keV are scored once, here, and the capture
      // scores only what `AtRestResult::local_deposit_MeV` says.
      // The at-rest bucket needs no uniform at all: `G4StoppingPhysics::ConstructProcess` gives
      // a species one nuclear model by NAME, and `at_rest_bucket` is that table.
      const bool ok = had::enqueue_interaction<real_t>(
          had.queue, p, had::InteractionKind::kAtRest, type, rep, edep, ekin_pre_step,
          pos_before, dir_pre_step, volume_pre_step,
          (p.volume >= 0) ? s.geometry.volumes[p.volume].score_index : -1,
          static_cast<unsigned int>(em.child_count), em.last_secondary,
          StepStatus::fStopAndKill, real_t(0), had::at_rest_bucket(type),
          had::InelasticModel::kNone);
      if (!ok) {
        had::book_refusal<real_t>(had.books, had::HadronicRefusal::kInelasticQueueFull, p.ekin);
        if (r != had::HadronicRefusal::kNumHadronicRefusals) {
          had::book_refusal<real_t>(had.books, r,
                                    had::stopped_refusal_energy<real_t>(type, p.ekin));
        }
      } else if (queued != nullptr) {
        *queued = true;
      }
    } else if (r != had::HadronicRefusal::kNumHadronicRefusals) {
      // `hadron_at_rest` off, or a species `has_at_rest_arm` does not cover. A hole worth the
      // whole rest mass, booked by name as it has been since P8.
      had::book_refusal<real_t>(had.books, r,
                                had::stopped_refusal_energy<real_t>(type, p.ekin));
    }
  }
  return false;
}

/// G4Decay::AtRestDoIt of a neutral track: the products are born when it decays, the lengths left times the mean life later
/// (AtRestGetPhysicalInteractionLength; docs/RISK.md V1076). False, and nothing done, where the species does not decay at rest.
template <typename real_t, typename Rng, typename Emitter>
__host__ __device__ inline bool decay_at_rest_step(ParticleType type, const Vec3<real_t>& dir, const had::HadronicWiring<real_t>& had,
                                                   Rng& rng, Emitter& em, StepReport<real_t>& rep) {
  if (!had.decay || !had::decay_at_rest_allowed(type, had.stage)) { return false; }
  const real_t dir3[3] = {dir.x, dir.y, dir.z};
  decay::DecayProducts<real_t> products;
  em.parent_time += decay::at_rest_interaction_length<real_t>(pdg_code(type), -log(rng.uniform()));
  decay::sample_decay<real_t>(pdg_code(type), particle_def<real_t>(type).mass, real_t(0), dir3, true, rng, products);
  if (products.status == decay::DecayStatus::kOK) {
    had::emit_decay_products<real_t>(products, em, had.books);
    rep.process = ProcessId::fDecay;
  } else if (products.status != decay::DecayStatus::kStable) {
    had::book_refusal<real_t>(had.books, had::HadronicRefusal::kDecayChannel, real_t(0));
  }
  return true;
}

/// Advances one neutral hadron - a neutron or a pi0 - by a single step.
///
/// A third of the length of step_hadron, and the two thirds that are missing are missing for a
/// reason rather than for want of writing them. A neutral particle has no ionisation process,
/// so there is no continuous loss, no range table, no step function over the residual range,
/// no delta rays and no fluctuation; and `G4hMultipleScattering` is registered by charge, so
/// there is no multiple scattering and therefore no true-to-geometric path conversion. What is
/// left is what a G4Transportation-only track does: go straight until either geometry or one
/// discrete process stops it.
///
/// THE ONE DISCRETE PROCESS, and why it is one rather than three. `ref/oracle/hadronic_params.
/// csv` says `EnableNeutronGeneralProcess = 1`, and `ref/oracle/neutron_processes.csv` - dumped
/// from the real QBBC - shows the neutron carrying `Transportation`, `Decay` and
/// `NeutronGeneralProc` and nothing else. Elastic, inelastic and capture are sub-processes
/// inside that one process, competing through a single summed interaction length with the
/// winner chosen afterwards from cumulative partials. See physics/hadronic/neutron_general_xs.
/// cuh, which holds the grid, the contract and the socket P8 fills.
///
/// THE TIME CUT COMES FIRST, and it is not the tracking cut it is usually described as.
/// `G4NeutronGeneralProcess::PostStepGetPhysicalInteractionLength` opens with
///
///     if(track.GetGlobalTime() >= fTimeLimit) { fLambda = 0.0; return 0.0; }
///
/// - a zero interaction length, tested before the cross section is even looked up, so it beats
/// geometry and every other limit. `PostStepDoIt` then does
///
///     if(0.0 == fLambda) { theTotalResult->Initialize(track);
///                          theTotalResult->ProposeTrackStatus(fStopAndKill); return ...; }
///
/// and `Initialize` runs `InitializeLocalEnergyDeposit()`, which sets `theLocalEnergyDeposit`
/// and `theNonIonizingEnergyDeposit` to zero. **So the neutron's kinetic energy is not
/// deposited. It is discarded.** `G4NeutronKiller::PostStepDoIt` does the identical two lines
/// for the branch where the general process is off. That is worth stating flatly because the
/// natural assumption is the opposite - every other way a track dies in this stepper deposits
/// what is left where it stood - and depositing it would put energy into a phantom that Geant4
/// puts nowhere. The process exists "to kill particles to save CPU" (G4NeutronKiller.cc's own
/// description); it is a budget, not physics, and it does not conserve energy. The engine books
/// the discarded energy per event so that a run can say how much it lost this way rather than
/// leaving it to be discovered as a shortfall.
///
/// The energy half of the cut is inert: `kineticEnergyLimit` is 0.0 and the test is
/// `GetKineticEnergy() < kinEnergyThreshold`. See kNeutronEnergyLimit.
///
/// THE STAGE DECIDES HOW MANY DISCRETE PROCESSES THERE ARE, and for the neutron that is not a
/// subset relation (P8d). `had::HadronicStage`'s own comment has the source; the consequence
/// here is two different competitions:
///
///   kStage1   `hadElastic` and `nCapture` are separate processes on the neutron's manager -
///             which is what Geant4 builds when `EnableNeutronGeneralProcess` is false - so each
///             evaluates its OWN data store per step and draws its OWN interaction length, and
///             the smallest of the two (and of the decay length, and of the boundary) wins.
///             `neutronInelastic` is inactivated on the reference side and absent here.
///   kFinal    one interaction length from `G4NeutronGeneralProcess`'s combined table, then the
///             sub-process from the cumulative partials on the same grid. `inelastic` is
///             selectable and refused by name.
///
/// The two are not the same arithmetic applied twice: the general process's table is a 401-node
/// linear interpolation of the summed cross section at ITS node energies, and the per-process
/// path evaluates each G4PARTICLEXS data set at the track's own energy. Both are what Geant4
/// reads in the configuration they belong to (docs/PORTED.md 4.3), so both are here.
///
/// @param xs the combined table, or null. Null is the state a run with no `G4PARTICLEXSDATA`
///        is in: the cross section is then zero, `s_int` is infinite, and the neutron streams to
///        the world boundary - which is what a Geant4 neutron does with `NeutronGeneralProc`
///        inactivated.
/// `__host__ __device__` SINCE P8d, for the reason P8b gave when it did the same to
/// `step_hadron`: a wiring this size needs a host/device comparison, and the only device-only
/// things in it were `had::book_refusal`'s atomics and `vis::TrajectoryBuffer::add`'s cursor,
/// both of which already have host arms. `tests/test_neutron_general.cu` runs the same source
/// on both sides and compares every field; without it the only check on the sub-process branch
/// would be a whole B1 run, where a wiring defect is a dose a few per cent out.
template <typename real_t, typename Rng, typename Emitter>
__host__ __device__ inline bool step_neutral(const Scene<real_t>& s, TrackState<real_t>& p,
                                    ParticleType type,
                                    const had::NeutronGeneralXs<real_t>* xs,
                                    const had::HadronicWiring<real_t>& had, Rng& rng,
                                    Emitter& em, real_t& edep, StepReport<real_t>& rep,
                                    vis::TrajectoryBuffer traj = vis::no_capture(),
                                    bool* queued = nullptr) {
  edep = real_t(0);
  rep = StepReport<real_t>{};
  const Vec3<real_t> pos_before = p.pos;
  // The pre-step state the queue entry carries for the step hook. See `step_hadron`'s, and the
  // note on `queued` there: a neutron whose general process names `inelastic` ends its step in
  // the queue and `run_interaction` calls the hook for it.
  const real_t ekin_pre = p.ekin;
  const Vec3<real_t> dir_pre = p.dir;
  const int volume_pre = p.volume;
  if (queued != nullptr) { *queued = false; }
  if (p.volume == geom::kOutsideWorld) { return false; }

  const int mat = geom::material_at(s.geometry, p.volume, p.pos);
  rep.material = mat;

  // ---- at rest. An elastic scattering that leaves a neutron less than the last bit of its total energy, some 6e-8 eV, leaves it
  // none: it stops, alive, and of its processes only G4Decay acts at rest - 880 s later, for the time cut below is the general
  // process's and that is not asked (V1076). One scattering in 90 on hydrogen at 5e-6 eV, one in 18,000 at 1e-3 eV.
  if (!(p.ekin > real_t(0))) {
    rep.status = StepStatus::fStopAndKill;
    rep.process = ProcessId::fBelowTrackingCut;
    em.pos = p.pos;
    em.volume = p.volume;
    em.event = p.event;
    decay_at_rest_step(type, p.dir, had, rng, em, rep);
    return false;
  }

  // ---- the neutron time cut. Before geometry, before the cross section, as above.
  //
  // Applied to the neutron only. G4NeutronKiller::IsApplicable is
  // `particle.GetParticleName() == "neutron"` and G4NeutronGeneralProcess exists only for the
  // neutron, so a pi0 has no time cut - it has a 8.5e-8 ns lifetime and decays long before any
  // clock matters, which is P4's business rather than this function's.
  if (type == ParticleType::kNeutron
      && p.global_time >= had::kNeutronTimeLimit<real_t>()) {
    rep.status = StepStatus::fStopAndKill;
    rep.process = ProcessId::fNeutronKiller;
    // No deposit. See the note above: this is the one death in this stepper that does not
    // hand its energy to the volume it happened in, and `edep` stays zero deliberately.
    return false;
  }

  // ---- geometry against the one discrete interaction length.
  int next_volume = geom::kOutsideWorld;
  const real_t d_boundary =
      geom::step_to_boundary(s.geometry, p.volume, p.pos, p.dir, next_volume);

  // ---- G4Decay in flight, competing with the hadronic processes and with geometry.
  //
  // DRAWN BEFORE THEM, which is both the process-manager order (Transportation, Decay,
  // hadElastic, neutronInelastic, nCapture, nKiller - see `ref/b1hadron/stage1_neutron.mac`'s
  // printed dump) and the order `step_hadron` uses for the same two processes. The port re-draws
  // every interaction length every step, so its stream differs from Geant4's by construction
  // either way; what this buys is that the two steppers agree with each other, which is what a
  // reader comparing them will assume.
  //
  // Both neutral hadrons have it and they are at opposite extremes. A free neutron's proper
  // lifetime is 880 s, so `beta*gamma*c*tau` is 2.6e11 mm at 100 MeV - the process is present
  // and inert, which is why the stage-1 macros leave Decay ACTIVE on the Geant4 side rather than
  // inactivating something that cannot fire. A pi0's is 8.5e-8 ns, so `c*tau` is 2.55e-5 mm and
  // `p/m * c*tau` at 100 MeV is about 3e-5 mm: it decays inside the first step, always, wherever
  // it was made. "pi0 decays at once" is that number and not a special case - the same
  // competition produces it.
  //
  // Conditional, for the reason `step_hadron` gives: a species that does not decay must draw
  // no uniform, or every existing result for it moves.
  const real_t d_decay =
      (had.decay && had::decays_in_flight(type))
          ? had::decay_in_flight_length<real_t>(type, particle_def<real_t>(type).mass, p.ekin,
                                                rng)
          : geom::kInfinity<real_t>();

  // Zero for a pi0, and for a neutron whose tables were never uploaded.
  //
  // ONE LOGARITHM OF THE ENERGY, taken here and handed to every lookup below, as
  // G4NeutronGeneralProcess takes one `fLogEnergy` per step and reads it from
  // ComputeGeneralLambda and GetProbability alike - and as every G4PARTICLEXS data set takes
  // `G4DynamicParticle::GetLogKineticEnergy()`. Only taken when there is a table to look up in:
  // `log` of a kinetic energy is defined for every track this function sees, but a transcendental
  // per step for a pi0 that has no table is a cost with no answer attached.
  const bool is_neutron = (type == ParticleType::kNeutron);
  const bool final_stage = (had.stage == had::HadronicStage::kFinal);
  // BOTH FLAGS, AND BOTH TABLES. `G4NeutronGeneralProcess` is ONE process holding three
  // sub-processes, so `/process/inactivate` takes all of them or none (docs/RISK.md V53) and
  // there is no Geant4 configuration in which the general process runs with its elastic
  // sub-process off. Requiring both flags says that rather than offering a configuration whose
  // reference does not exist. And both data sets, because the sub-process branch below
  // dereferences them - which is the state `Upload` refuses to let a table arrive without.
  const bool has_general_process =
      (xs != nullptr && is_neutron && final_stage && had.hadron_elastic && had.neutron_capture
       && had.neutron.elastic != nullptr && had.neutron.capture != nullptr);
  // In stage 1 the two sub-processes are separate processes with separate tables, so the gate is
  // per process rather than one gate for the pair - `/process/inactivate nCapture` really does
  // take capture off on its own there, which it cannot do in the final stage.
  const bool has_stage1_elastic = (is_neutron && !final_stage && had.hadron_elastic
                                   && had.neutron.elastic != nullptr);
  const bool has_stage1_capture = (is_neutron && !final_stage && had.neutron_capture
                                   && had.neutron.capture != nullptr);
  const real_t loge = (has_general_process || has_stage1_elastic || has_stage1_capture)
                          ? log(p.ekin)
                          : real_t(0);

  // The combined table's interaction length, in the final stage only.
  //
  // `sigma` IS `CurrentCrossSection(track)`: `fLambda` for the material the track is in NOW, at
  // its energy now - which on a step that ended on a boundary is the NEXT material's, the one
  // the step was not taken in.
  //
  // P22: AND BY DEFAULT THE LENGTH IS 11.1.1's, CARRIED. `G4NeutronGeneralProcess` keeps
  // `theNumberOfInteractionLengthLeft` across the track's steps and charges the previous step
  // at `sigma` - after the refresh, not before it (`had::NeutronGeneralOrder`, docs/RISK.md
  // V219) - so the count rides on the track (`p.ngp_left`, `p.ngp_prev_step`) and
  // `had::neutron_general_length` is the transcription. `kReordered` is the expression this line
  // was until P22, unchanged to the bit: a fresh `-log(u)/sigma` every step, which by the
  // memoryless property IS the order that charges a step at the length it was taken with.
  //
  // STAGE 1 KEEPS THE REDRAW BELOW, AND IT IS NOT A SHORTCUT. There the neutron's elastic and
  // capture are two `G4HadronicProcess`es, and `G4HadronicProcess::PostStepGetPhysicalInteraction
  // Length` (G4HadronicProcess.cc:268-311) charges `previousStepSize/currentInteractionLength`
  // with the PREVIOUS call's length and only then sets `currentInteractionLength = theMFP` - the
  // step at the length it was taken with, which the memoryless redraw reproduces exactly.
  const real_t sigma = has_general_process ? xs->total(mat, p.ekin, loge) : real_t(0);
  real_t s_int = geom::kInfinity<real_t>();
  if (has_general_process && had.neutron_order == had::NeutronGeneralOrder::kGeant4_11_1_1) {
    s_int = had::neutron_general_length<real_t>(p.ngp_left, p.ngp_prev_step, sigma, rng);
    // Infinite or NaN only at a zero cross section, where Geant4's own `physIntLength <
    // PhysicalStep` keeps neither; see `neutron_general_length`.
    if (!(s_int < geom::kInfinity<real_t>())) { s_int = geom::kInfinity<real_t>(); }
  } else if (sigma > real_t(0)) {
    s_int = -log(rng.uniform()) / sigma;
  }

  // ---- stage 1: two processes, two data stores, two interaction lengths.
  //
  // The partial sums each `ComputeCrossSection` leaves behind are what that process's own
  // `SampleZandA` reads, and they are computed at the PRE-step energy - which for a neutral
  // particle is also the post-step energy, since there is no continuous loss. So the `MaterialXs`
  // filled here is the one the final state uses, and nothing recomputes it: `fXSType` is
  // `fHadNoIntegral` for a neutron (`G4HadronicProcess::BuildPhysicsTable` guards the integral
  // approach with `charge != 0.0`), so its PostStepDoIt skips the recompute entirely.
  //
  // The order is the neutron's process-manager order with the general process off - hadElastic
  // before nCapture - because the order is the random stream.
  hadronic::xs::MaterialXs<real_t> mxs_el{}, mxs_cap{};
  const real_t sigma_el =
      has_stage1_elastic
          ? had::neutron_sub_xs_per_volume<real_t>(had.neutron.elastic, s.materials[mat],
                                                   p.ekin, loge, mxs_el)
          : real_t(0);
  const real_t s_el =
      (sigma_el > real_t(0)) ? -log(rng.uniform()) / sigma_el : geom::kInfinity<real_t>();
  const real_t sigma_cap =
      has_stage1_capture
          ? had::neutron_sub_xs_per_volume<real_t>(had.neutron.capture, s.materials[mat],
                                                   p.ekin, loge, mxs_cap)
          : real_t(0);
  const real_t s_cap =
      (sigma_cap > real_t(0)) ? -log(rng.uniform()) / sigma_cap : geom::kInfinity<real_t>();

  // The shortest of the discrete lengths, and which one it was. `G4SteppingManager` asks every
  // process for a length and keeps the smallest; with the general process there is one hadronic
  // length and in stage 1 there are two, so this is the one place that has to know the stage.
  //
  // STRICTLY LESS THAN, in the order hadElastic-then-nCapture, so a tie goes to the process the
  // neutron's manager holds first - which is what a `<` loop over the manager does.
  real_t s_hadronic = s_int;
  had::NeutronSubProcess sub = had::NeutronSubProcess::kElastic;
  bool sub_from_general = has_general_process;
  if (!final_stage) {
    s_hadronic = geom::kInfinity<real_t>();
    if (s_el < s_hadronic) {
      s_hadronic = s_el;
      sub = had::NeutronSubProcess::kElastic;
    }
    if (s_cap < s_hadronic) {
      s_hadronic = s_cap;
      sub = had::NeutronSubProcess::kCapture;
    }
  }

  if (d_decay < s_hadronic && d_decay < d_boundary) {
    // Decay wins. The step ends where it fired, the parent is killed with no deposit, and the
    // products carry the whole four-momentum.
    rep.true_length = d_decay;
    rep.status = StepStatus::fPostStepDoItProc;
    rep.process = ProcessId::fDecay;
    p.pos = p.pos + d_decay * p.dir;
    traj.add(pos_before, p.pos, type, p.event, p.rng_key);
    const real_t dir3[3] = {p.dir.x, p.dir.y, p.dir.z};
    decay::DecayProducts<real_t> products;
    decay::sample_decay<real_t>(pdg_code(type), particle_def<real_t>(type).mass, p.ekin, dir3,
                                false, rng, products);
    em.pos = p.pos;
    em.volume = p.volume;
    em.event = p.event;
    if (products.status == decay::DecayStatus::kOK) {
      had::emit_decay_products<real_t>(products, em, had.books);
    } else if (products.status != decay::DecayStatus::kStable) {
      had::book_refusal<real_t>(had.books, had::HadronicRefusal::kDecayChannel, p.ekin);
    }
    return false;
  }

  if (s_hadronic >= d_boundary) {
    // Streaming. One step, requeued unless it left the world - the same shape as step_gamma's
    // boundary branch, including the push past the surface.
    rep.true_length = d_boundary + geom::kPushDistance<real_t>();
    rep.status = StepStatus::fGeomBoundary;
    rep.process = ProcessId::fTransportation;
    p.pos = p.pos + (d_boundary + geom::kPushDistance<real_t>()) * p.dir;
    traj.add(pos_before, p.pos, type, p.event, p.rng_key);
    p.volume = geom::resolve_after_step(s.geometry, next_volume, p.pos);
    // P22: the count is NOT cleared here - transportation limited the step, so the general
    // process's PostStepDoIt never ran, and the count rides into the next volume to be charged
    // there. What the next step charges it with is this step's length:
    // `fPreviousStepSize = fStep->GetStepLength()` (G4SteppingManager::Stepping), which in this
    // transport includes the 1e-7 mm push the track really moved.
    p.ngp_prev_step = rep.true_length;
    return p.volume != geom::kOutsideWorld;
  }

  // ---- a sub-process fired. P8d; this branch reported `fNotDefined` until it did.
  //
  // The step ends at the interaction point first, because every final state below is written
  // there and because a track that does not survive has already moved.
  rep.true_length = s_hadronic;
  p.pos = p.pos + s_hadronic * p.dir;
  traj.add(pos_before, p.pos, type, p.event, p.rng_key);
  em.pos = p.pos;
  em.volume = p.volume;
  em.event = p.event;
  const bool scores = (s.geometry.volumes[p.volume].score_index >= 0);

  // In the final stage the sub-process comes from the general table's cumulative partials, and
  // it costs ONE uniform - `G4double q = G4UniformRand()` is the second statement of
  // `G4NeutronGeneralProcess::PostStepDoIt`. In stage 1 the competition already named it and no
  // uniform is drawn, which is what having two processes means.
  //
  // P22: AND ITS FIRST STATEMENT CLEARS THE COUNT - "In all cases clear number of interaction
  // lengths", `theNumberOfInteractionLengthLeft = -1.0` - before it picks the sub-process, so a
  // neutron that scatters elastically, or survives an inelastic interaction, draws its next
  // length afresh, and a queued one carries the cleared count into the interaction kernel. The
  // time cut's branch of that function returns before the clear and so does nothing here: the
  // track it kills has no next step.
  if (sub_from_general) {
    p.ngp_left = real_t(-1);
    sub = xs->select(mat, p.ekin, loge, rng.uniform());
  }

  if (sub == had::NeutronSubProcess::kInelastic) {
    // QUEUED SINCE P15. This branch used to be the port's largest named hole: the neutron was
    // killed with its kinetic energy deposited locally - the conservative disposal, and NOT
    // what Geant4 does with it - and README's "Not implemented" table put the size at 18% of
    // the interactions in water at 10 MeV, 39% in air, 25% in bone and 51% in lead.
    //
    // The final state comes from the same three models a proton's does and through the same
    // queue; what is different for the neutron is only where the interaction length came from
    // (`G4NeutronGeneralProcess`'s combined table) and that the sub-process was NAMED rather
    // than competed for. `HadFinalState`'s own partial sums are rebuilt in the interaction
    // kernel from `had.neutron.inelastic`, which is the third data set
    // `upload_neutron_tables` built and, until P15, threw away.
    rep.status = StepStatus::fPostStepDoItProc;
    rep.process = ProcessId::fHadronInelastic;
    if (had.queue.items != nullptr) {
      // The `xs_at_step_start` of ZERO IS NOT A PLACEHOLDER. `hadronic_xs_type` gives a neutral
      // projectile `fHadNoIntegral`, so `G4HadronicProcess::PostStepDoIt` takes no rejection
      // and never reads `theLastCrossSection` - which is also why the neutron's interaction
      // length can come from a COMBINED table while its target draw comes from a
      // per-sub-process one without the two having to agree.
      // The model, chosen here as `step_hadron` chooses it and for the same reason: it decides
      // which interaction kernel runs the entry. A neutron's list is the proton's - QBBC
      // registers the same three objects on both processes - so this is the Binary cascade
      // below 1.5 GeV, Bertini 1-6 and FTFP above 3, with one uniform across an overlap.
      physics::hadronic::ModelChoice mstat = physics::hadronic::ModelChoice::kOk;
      const had::InelasticModel model =
          had::choose_inelastic_model<real_t>(type, p.ekin, had::baryon_number_of(type, 0), rng,
                                              mstat);
      if (model != had::InelasticModel::kNone
          && had::enqueue_interaction<real_t>(
                 had.queue, p, had::InteractionKind::kInelastic, type, rep, edep, ekin_pre,
                 pos_before, dir_pre, volume_pre,
                 scores ? s.geometry.volumes[p.volume].score_index : -1,
                 static_cast<unsigned int>(em.child_count), em.last_secondary, rep.status,
                 real_t(0), had::bucket_of_model(model), model)) {
        if (queued != nullptr) { *queued = true; }
        return false;
      }
      // Two different failures, two different names - see the same block in `step_hadron`.
      had::book_refusal<real_t>(
          had.books,
          (model == had::InelasticModel::kNone) ? had::HadronicRefusal::kNoInelasticModel
                                                : had::HadronicRefusal::kInelasticQueueFull,
          p.ekin);
    }
    // No queue (a run built without the interaction pool), or the queue was full: the disposal
    // this branch has used since P8d, with its counter.
    had::book_refusal<real_t>(had.books, had::HadronicRefusal::kNeutronInelastic, p.ekin);
    rep.status = StepStatus::fStopAndKill;
    if (scores) { edep = p.ekin; }
    p.ekin = real_t(0);  // deposited; see the same line in step_hadron's queue-full branch
    return false;
  }

  if (sub == had::NeutronSubProcess::kElastic) {
    rep.status = StepStatus::fPostStepDoItProc;
    rep.process = ProcessId::fHadronElastic;
    // THE PARTIAL SUMS THIS READS ARE THE ELASTIC DATA STORE'S, AT THIS ENERGY. In stage 1 they
    // were filled above by the process that won; in the final stage nothing has filled them yet,
    // and `G4NeutronGeneralProcess::PostStepDoIt` fills them here - `fCurrentXSS->
    // ComputeCrossSection`, and ONLY for a material with more than one element, because
    // `SampleZandA`'s element loop is skipped otherwise and reads nothing.
    if (sub_from_general && s.materials[mat].n_elements > 1) {
      (void)had::neutron_sub_xs_per_volume<real_t>(had.neutron.elastic, s.materials[mat],
                                                   p.ekin, loge, mxs_el);
    }
    const auto er = had::neutron_elastic_apply<real_t>(*had.neutron.elastic, s.materials[mat],
                                                       p.ekin, loge, p.dir, s.range_cut,
                                                       mxs_el, rng);
    if (er.interacted) {
      p.dir = er.dir;
      p.ekin = er.energy;
      // Both deposits with the same value, as note 5 of elastic/elastic_process.cuh records:
      // a sub-threshold recoil is proposed as LOCAL and as NON-IONIZING, which is what makes
      // elastic scattering contribute to NIEL and not to dose in a scorer that separates them.
      if (er.edep > real_t(0)) {
        if (scores) { edep += er.edep; }
        rep.non_ionizing += er.edep;
      }
      if (er.emit_recoil) {
        // The recoil of a neutron elastic scatter is the same population P8c's kernel
        // transports: hydrogen as a proton, the five light nuclei as themselves, everything
        // heavier as `kGenericIon` carrying its own (Z, A).
        em.push_nucleus(er.recoil_z, er.recoil_a, er.recoil_dir, er.recoil_ekin, p.event);
      }
      if (er.dropped_secondaries > 0) {
        had::book_refusal<real_t>(had.books, had::HadronicRefusal::kElasticDropped,
                                  er.recoil_ekin);
      }
    }
    if (!er.primary_survives) {
      // `efinal == 0`: fStopButAlive, for the neutron has `G4Decay` on its at-rest vector. The next step is the branch at the top.
      p.ekin = real_t(0);
    }
    // `fPreviousStepSize` is set after every step, this one included; with the count cleared
    // above the next step draws and does not read it, which is Geant4's order as well.
    p.ngp_prev_step = rep.true_length;
    return true;
  }

  // ---- capture. G4NeutronRadCapture, through P3's photon-evaporation cascade.
  //
  // The neutron always dies: `SetStatusChange(stopAndKill)` is the second line of
  // `ApplyYourself`, and it dies even on the branch that emits nothing (an unbound capture -
  // H3 + n has Q = -1.60 MeV, which is the case in P7's oracle grid where it fires).
  rep.status = StepStatus::fStopAndKill;
  rep.process = ProcessId::fNeutronCapture;
  if (sub_from_general && s.materials[mat].n_elements > 1) {
    (void)had::neutron_sub_xs_per_volume<real_t>(had.neutron.capture, s.materials[mat], p.ekin,
                                                 loge, mxs_cap);
  }
  {
    const auto cr = had::neutron_capture_apply<real_t>(
        *had.neutron.capture, s.materials[mat], p.ekin, loge, p.dir, p.weight,
        had.level_data, mxs_cap, rng, em, p.event);
    if (cr.edep > real_t(0) && scores) { edep += cr.edep; }
    if (cr.overflow > 0) {
      had::book_refusal<real_t>(had.books, had::HadronicRefusal::kCaptureOverflow, p.ekin);
    }
    if (cr.unmapped > 0) {
      had::book_refusal<real_t>(had.books, had::HadronicRefusal::kCaptureSecondarySpecies,
                                p.ekin);
    }
    // `CaptureRefusal::kUnphysicalTarget` is 3 and `kIsomerIonMass` is 1; only the first and
    // the resample limit mean the answer is missing something. See the enum's own note.
    if (cr.refused_resample_limit
        || cr.capture_refusal
               == static_cast<int>(
                      physics::hadronic::capture::CaptureRefusal::kUnphysicalTarget)) {
      had::book_refusal<real_t>(had.books, had::HadronicRefusal::kCaptureRefused, p.ekin);
    }
  }
  p.ekin = real_t(0);
  return false;
}

/// P23a: one step of a NEUTRAL strange hadron - K0S, K0L, lambda, sigma0, xi0, anti-lambda,
/// anti-sigma0 or anti-xi0.
///
/// NOT `step_neutral`, and the reason is the neutron. `step_neutral` is built around
/// `G4NeutronGeneralProcess` - one summed interaction length, the sub-process named afterwards,
/// a count carried on the track, a time cut - and nothing of it applies here. These species
/// carry the plain process list `ref/oracle/species_processes.csv` reads off the constructed
/// QBBC: `Transportation, Decay, hadElastic, <name>Inelastic` (sigma0: `Transportation, Decay`;
/// anti_sigma0 the same plus `hFritiofCaptureAtRest`; the three neutral anti-hyperons with
/// inelastic carry the capture too). Each discrete process is a separate `G4VProcess` drawing
/// its own interaction length - so this is `step_hadron`'s competition without the charged half
/// (no ionisation, no msc, no delta ray: all three are registered by charge), and each length is
/// drawn afresh from the pre-step energy, which `decay_in_flight_length`'s header shows is
/// Geant4's distribution for every process that charges a step at the length it was taken with.
///
/// THE ORDER is the manager's - Decay, hadElastic, Inelastic - and a tie goes to the earlier,
/// as `G4SteppingManager::DefinePhysicalStepLength`'s strict `<` gives it. A neutral projectile
/// is `fHadNoIntegral` (`G4HadronicProcess::BuildPhysicsTable` guards the integral approach with
/// `charge != 0`), so `hadElastic`'s target is drawn from the PRE-step partial sums this call
/// computes, and the inelastic entry goes to the queue with no cross section to reject against.
///
/// THE TWO NOTES OF docs/RISK.md V226 THAT ARE THIS FUNCTION'S. A K0S or K0L inelastic
/// interaction spends one uniform on Bertini's `IsApplicable` before the model is chosen, at
/// every energy (`had::range_manager_draws_is_applicable`); and a K0/anti-K0 a model makes is
/// mixed where it is made - by the process (`run_inelastic`'s step 7, G4HadronicProcess.cc
/// 446-460) or by Bertini's `makeDynamicParticle` - so what arrives here is already a K0S or a
/// K0L. sigma0 and anti_sigma0 have lifetime 7.4e-11 ns: `in_flight_mean_free_path` returns
/// `DBL_MIN` or a length far below any geometry and they decay inside their first step, which
/// is the same competition and not a special case (V229).
///
/// AT REST - a neutral born with zero kinetic energy, or brought to rest by an elastic scatter
/// off hydrogen at 180 degrees - the at-rest question is `step_hadron`'s: `G4Decay` for the five
/// whose only at-rest process it is, and `G4HadronicAbsorptionFritiof` for anti_lambda,
/// anti_sigma0 and anti_xi0 (G4StoppingPhysics' explicit list, `has_at_rest_arm`), whose
/// `AtRestGetPhysicalInteractionLength` of 0 pre-empts the decay in the final stage.
template <typename real_t, typename Rng, typename Emitter>
__host__ __device__ inline bool step_neutral_strange(const Scene<real_t>& s, TrackState<real_t>& p,
                                                     ParticleType type,
                                                     const had::HadronicWiring<real_t>& had,
                                                     Rng& rng, Emitter& em, real_t& edep,
                                                     StepReport<real_t>& rep,
                                                     vis::TrajectoryBuffer traj = vis::no_capture(),
                                                     bool* queued = nullptr) {
  edep = real_t(0);
  rep = StepReport<real_t>{};
  const Vec3<real_t> pos_before = p.pos;
  const real_t ekin_pre = p.ekin;
  const Vec3<real_t> dir_pre = p.dir;
  const int volume_pre = p.volume;
  if (queued != nullptr) { *queued = false; }
  if (p.volume == geom::kOutsideWorld) { return false; }

  const int mat = geom::material_at(s.geometry, p.volume, p.pos);
  rep.material = mat;
  const data::Material<real_t>& mm = s.materials[mat];
  const real_t mass = particle_def<real_t>(type).mass;
  const int score_slot = (p.volume >= 0) ? s.geometry.volumes[p.volume].score_index : -1;
  em.pos = p.pos;
  em.volume = p.volume;
  em.event = p.event;

  if (p.ekin > real_t(0)) {
    int next_volume = geom::kOutsideWorld;
    const real_t d_boundary =
        geom::step_to_boundary(s.geometry, p.volume, p.pos, p.dir, next_volume);
    // The three discrete lengths, in the manager's order, each conditional on its process
    // existing for this species - a draw where Geant4 has no process moves the stream for no
    // physics, as `step_hadron`'s notes say for every one of its competitors.
    const real_t d_decay = (had.decay && had::decays_in_flight(type))
                               ? had::decay_in_flight_length<real_t>(type, mass, p.ekin, rng)
                               : geom::kInfinity<real_t>();
    hadronic::xs::MaterialXs<real_t> el_mxs{};
    const real_t el_xs =
        had.hadron_elastic
            ? had::elastic_xs_per_volume<real_t>(had.elastic, mm, type, p.ekin, el_mxs)
            : real_t(0);
    const real_t d_elastic =
        (el_xs > real_t(0)) ? -log(rng.uniform()) / el_xs : geom::kInfinity<real_t>();
    real_t inel_xs = real_t(0);
    const real_t d_inelastic =
        had.hadron_inelastic
            ? had::inelastic_length<real_t>(had.inelastic, mm, type, p.ekin, 0, 0, rng, inel_xs)
            : geom::kInfinity<real_t>();
    const bool elastic_first = (d_elastic <= d_inelastic);
    const real_t s_hadronic = elastic_first ? d_elastic : d_inelastic;

    if (d_decay <= s_hadronic && d_decay < d_boundary) {
      rep.true_length = d_decay;
      rep.status = StepStatus::fPostStepDoItProc;
      rep.process = ProcessId::fDecay;
      p.pos = p.pos + d_decay * p.dir;
      traj.add(pos_before, p.pos, type, p.event, p.rng_key);
      em.pos = p.pos;
      const real_t dir3[3] = {p.dir.x, p.dir.y, p.dir.z};
      decay::DecayProducts<real_t> products;
      decay::sample_decay<real_t>(pdg_code(type), mass, p.ekin, dir3, false, rng, products);
      if (products.status == decay::DecayStatus::kOK) {
        had::emit_decay_products<real_t>(products, em, had.books);
      } else if (products.status != decay::DecayStatus::kStable) {
        had::book_refusal<real_t>(had.books, had::HadronicRefusal::kDecayChannel, p.ekin);
      }
      return false;
    }

    if (s_hadronic >= d_boundary) {
      // Streaming, exactly as `step_neutral`'s boundary branch: one step, the push past the
      // surface, requeued unless it left the world.
      rep.true_length = d_boundary + geom::kPushDistance<real_t>();
      rep.status = StepStatus::fGeomBoundary;
      rep.process = ProcessId::fTransportation;
      p.pos = p.pos + (d_boundary + geom::kPushDistance<real_t>()) * p.dir;
      traj.add(pos_before, p.pos, type, p.event, p.rng_key);
      p.volume = geom::resolve_after_step(s.geometry, next_volume, p.pos);
      return p.volume != geom::kOutsideWorld;
    }

    rep.true_length = s_hadronic;
    rep.status = StepStatus::fPostStepDoItProc;
    p.pos = p.pos + s_hadronic * p.dir;
    traj.add(pos_before, p.pos, type, p.event, p.rng_key);
    em.pos = p.pos;

    if (elastic_first) {
      // `G4HadronElasticProcess::PostStepDoIt` with `G4HadronElastic` - the kaon's channel, see
      // `had::elastic_channel`. Everything after the interaction length is `step_hadron`'s
      // elastic block, which this mirrors line for line.
      rep.process = ProcessId::fHadronElastic;
      const auto er = had::elastic_apply<real_t>(had.elastic, mm, type, p.ekin, p.dir,
                                                 s.range_cut, el_xs, el_mxs, rng);
      if (er.interacted) {
        p.dir = er.dir;
        p.ekin = er.energy;
        if (er.edep > real_t(0)) {
          if (score_slot >= 0) { edep += er.edep; }
          rep.non_ionizing += er.edep;
        }
        if (er.emit_recoil) {
          em.push_nucleus(er.recoil_z, er.recoil_a, er.recoil_dir, er.recoil_ekin, p.event);
        }
        if (er.dropped_secondaries > 0) {
          had::book_refusal<real_t>(had.books, had::HadronicRefusal::kElasticDropped,
                                    er.recoil_ekin);
        }
      }
      // `efinal == 0`: every one of these has an at-rest process, so Geant4 proposes
      // fStopButAlive and the at-rest step follows. Here the track goes back to the pool with
      // zero kinetic energy and its next step is the at-rest branch below.
      if (!er.primary_survives) { p.ekin = real_t(0); }
      return true;
    }

    // `<name>Inelastic`: the step ends here and the final state is the interaction kernel's,
    // through the same queue `step_hadron` uses (see its block for why the model is chosen at
    // enqueue).
    rep.process = ProcessId::fHadronInelastic;
    if (had.queue.items != nullptr) {
      // V226's first note, and the draw is DISCARDED - it is the answer `IsApplicable` throws
      // away, not the K0/anti-K0 choice Bertini makes for itself later.
      if (had::range_manager_draws_is_applicable(type)) { (void)rng.uniform(); }
      physics::hadronic::ModelChoice mstat = physics::hadronic::ModelChoice::kOk;
      const had::InelasticModel model = had::choose_inelastic_model<real_t>(
          type, p.ekin, had::baryon_number_of(type, 0), rng, mstat);
      if (model != had::InelasticModel::kNone
          && had::enqueue_interaction<real_t>(
                 had.queue, p, had::InteractionKind::kInelastic, type, rep, edep, ekin_pre,
                 pos_before, dir_pre, volume_pre, score_slot,
                 static_cast<unsigned int>(em.child_count), em.last_secondary, rep.status,
                 real_t(0), had::bucket_of_model(model), model)) {
        if (queued != nullptr) { *queued = true; }
        return false;
      }
      if (model == had::InelasticModel::kNone) {
        had::book_refusal<real_t>(had.books, had::HadronicRefusal::kNoInelasticModel, p.ekin);
      } else {
        had::book_refusal<real_t>(had.books, had::HadronicRefusal::kInelasticQueueFull, p.ekin);
      }
    }
    // No queue, or it was full: `step_hadron`'s disposal and its SIZE counter, which names
    // every hadron but the neutron.
    had::book_refusal<real_t>(had.books, had::HadronicRefusal::kChargedHadronInelastic, p.ekin);
    rep.status = StepStatus::fStopAndKill;
    if (score_slot >= 0) { edep += p.ekin; }
    p.ekin = real_t(0);
    return false;
  }

  // ---- at rest. `step_hadron`'s dying branch, for a particle that has nothing to deposit.
  rep.true_length = real_t(0);
  rep.status = StepStatus::fStopAndKill;
  rep.process = ProcessId::fBelowTrackingCut;
  if (had.decay && had::decay_at_rest_allowed(type, had.stage)) {
    const real_t dir3[3] = {p.dir.x, p.dir.y, p.dir.z};
    decay::DecayProducts<real_t> products;
    em.parent_time += decay::at_rest_interaction_length<real_t>(pdg_code(type), -log(rng.uniform()));  // V1075
    decay::sample_decay<real_t>(pdg_code(type), mass, real_t(0), dir3, true, rng, products);
    if (products.status == decay::DecayStatus::kOK) {
      had::emit_decay_products<real_t>(products, em, had.books);
      rep.process = ProcessId::fDecay;
    } else if (products.status != decay::DecayStatus::kStable) {
      had::book_refusal<real_t>(had.books, had::HadronicRefusal::kDecayChannel, real_t(0));
    }
  } else if (had.stage == had::HadronicStage::kFinal) {
    // The Fritiof annihilation of a neutral anti-hyperon, queued as `step_hadron` queues a
    // stopped antiproton's.
    const had::HadronicRefusal r = had::stopped_refusal(type);
    if (had.hadron_at_rest && had::has_at_rest_arm(type) && had.queue.items != nullptr
        && had::enqueue_interaction<real_t>(
               had.queue, p, had::InteractionKind::kAtRest, type, rep, edep, ekin_pre,
               pos_before, dir_pre, volume_pre, score_slot,
               static_cast<unsigned int>(em.child_count), em.last_secondary,
               StepStatus::fStopAndKill, real_t(0), had::at_rest_bucket(type),
               had::InelasticModel::kNone)) {
      if (queued != nullptr) { *queued = true; }
    } else if (r != had::HadronicRefusal::kNumHadronicRefusals) {
      had::book_refusal<real_t>(had.books, r, had::stopped_refusal_energy<real_t>(type, p.ekin));
    }
  }
  return false;
}

}  // namespace g4gpu
