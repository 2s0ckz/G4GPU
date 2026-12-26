// The transport engine: uploads a flattened scene and runs events on it.
//
// This is src/host/b1_gpu_sched.cu's loop, generalised - any number of volumes, materials and
// scorers, and primaries from a Source description rather than a hard-coded beam. The
// scheduling is unchanged and deliberately so: tracks live in structure-of-arrays buffers, one
// per species for warp coherence, advanced one step per kernel launch, with the output buffer
// compacting implicitly as survivors and secondaries are appended.
//
// Scoring note. A scorer slot is chosen from the volume the track occupied at the *start* of
// the step, which is where every deposit in the stepper is attributed: a step ends either at
// an interaction (deposit first, no crossing) or at a boundary (crossing last, after the
// continuous loss has been attributed). Using the post-step volume would move the continuous
// loss of a boundary-terminated step into the next volume.
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#include "core/step_hook.cuh"
#include "core/stop.cuh"
#include "g4/G4Flatten.hh"
#include "host/hadronic_upload.cuh"
#include "host/level_upload.cuh"
#include "host/neutron_upload.cuh"
#include "host/element_selectors_upload.cuh"  // P52
#include "host/hadron_lambda_upload.cuh"  // P52
#include "host/nonfinite.cuh"  // P64
#include "host/lepton_lambda_upload.cuh"  // P44
#include "host/pe_upload.cuh"
#include "host/seats.hh"
// P15's interaction pool as the host sees it: declared types, sizes, a builder - and no model
// header. Until docs/RISK.md V233 this line included `interaction_apply.cuh`, the one header
// that pulls in Bertini, the Binary cascade, FTFP and the at-rest chain, and through it every
// translation unit of the engine read every model (V221). The kernel bodies are
// `host/transport_run_int_impl.cuh`, included by the seven `transport_run_int_*.cu` units only.
#include "physics/hadronic/interaction_pool.cuh"
#include "physics/source.cuh"
#include "physics/stepper.cuh"
#include "render/trajectory.cuh"

namespace g4gpu::host {

#define G4GPU_CUDA_CHECK(call)                                                             \
  do {                                                                                     \
    const cudaError_t err__ = (call);                                                      \
    if (err__ != cudaSuccess) {                                                            \
      char why__[512];                                                                     \
      std::snprintf(why__, sizeof why__, "CUDA error %s at %s:%d",                         \
                    cudaGetErrorString(err__), __FILE__, __LINE__);                        \
      std::printf("%s\n", why__);                                                         \
      ::g4gpu::exit_if_stopped(err__);                                                     \
      ::g4gpu::exit_after_cuda_error(1, why__);                                             \
    }                                                                                      \
  } while (0)

template <typename real_t>
struct DeviceTracks {
  TrackBuffer<real_t> view{};
  bool slab_backed_ = false;

  /// With `slab`, the arrays are carved from a shared allocation and this object owns none of
  /// them; free_all() then only clears the view. Without one it allocates as it always did,
  /// which is what b1_gpu_sched.cu still does.
  void alloc(int capacity, TrackSlab* slab = nullptr) {
    G4GPU_CUDA_CHECK(allocate_track_buffer(view, capacity, nullptr, slab));
    slab_backed_ = (slab != nullptr);
    if (slab_backed_) {
      // The two counters get their own allocations and never live in the slab.
      //
      // Kept that way on the strength of what it cost when they did not. The arena used to be
      // re-divided between the species mid-run, and a re-carve lays the arrays out from the
      // slab's offset zero again - so the counters, carved after the arrays, were written
      // straight over by track data on the next division while the pointers to them survived.
      // The count read back was garbage, the next launch sized itself from it, and the kernel
      // walked off the end of the buffer. Found by forcing an overflow on purpose; it could
      // not happen while the pool was generous, which was every run that did not go looking.
      //
      // There is no re-division any more - one pool, carved once per side - so the hazard is
      // gone with it. Two eight-byte allocations outside the slab is still the right answer
      // for a value whose whole job is to survive whatever happens to the arrays.
      G4GPU_CUDA_CHECK(cudaMalloc(&view.count, sizeof(int)));
      G4GPU_CUDA_CHECK(cudaMalloc(&view.overflow, sizeof(int)));
    }
    reset();
    G4GPU_CUDA_CHECK(cudaMemset(view.overflow, 0, sizeof(int)));
  }
  void reset() { G4GPU_CUDA_CHECK(cudaMemset(view.count, 0, sizeof(int))); }
  /// Clears the dropped-track counter. Called before each attempt at a batch, so that what is
  /// read afterwards belongs to that attempt and not to one that was already retried.
  void reset_overflow() { G4GPU_CUDA_CHECK(cudaMemset(view.overflow, 0, sizeof(int))); }
  /// Tracks in the buffer, never more than it can hold.
  ///
  /// The clamp is load-bearing. append() bumps the cursor with an unconditional atomicAdd
  /// and only then checks whether the slot exists, so after an overflow the raw cursor is
  /// larger than the capacity - it counts what was OFFERED. The drain loop sizes the next
  /// kernel launch from this, one thread per track, and each thread loads its own index, so
  /// an unclamped cursor would put threads to work reading past the end of every array in
  /// the buffer.
  ///
  /// That was unreachable while the species capacities were four times what B1 needed. The
  /// adaptive pool makes them tight, which makes this reachable, which is why it is here.
  /// The dropped tracks are still counted - see overflow() - so nothing is hidden by it.
  int count() const {
    int c = 0;
    G4GPU_CUDA_CHECK(cudaMemcpy(&c, view.count, sizeof(int), cudaMemcpyDeviceToHost));
    return (c > view.capacity) ? view.capacity : c;
  }
  int overflow() const {
    int c = 0;
    G4GPU_CUDA_CHECK(cudaMemcpy(&c, view.overflow, sizeof(int), cudaMemcpyDeviceToHost));
    return c;
  }
  void free_all() {
    if (slab_backed_) {
      // The arrays were carved from the engine's arena, which the engine frees in one
      // piece; the two counters are ours.
      cudaFree(view.count);
      cudaFree(view.overflow);
      view = TrackBuffer<real_t>{};
      return;
    }
    free_track_buffer(view);
  }
};

// ---------------------------------------------------------------- engine

struct RunStats {
  /// GPU time for the batch loop: primary upload, the stepping kernels, the score readback
  /// and the per-event sink callbacks. Measured with CUDA events, so it excludes everything
  /// the host did before the first kernel.
  double milliseconds = 0;
  /// Host wall clock for the whole event loop - the primaries generated one event at a time
  /// through the user's GeneratePrimaries, then the above. This is the number that compares
  /// against Geant4's, whose G4Timer brackets InitializeEventLoop to TerminateEventLoop and so
  /// also covers primary generation while excluding physics-table building. `milliseconds` is
  /// a strictly smaller number measuring a strictly smaller thing, and quoting it against
  /// Geant4's would be flattering rather than wrong.
  double event_loop_ms = 0;
  long long track_steps = 0;
  int max_iterations = 0;
  /// Times a stepping action asked for a track status this transport cannot do what Geant4
  /// would do with: fSuspend, fPostponeToNextEvent (nowhere to put a track aside - every track
  /// in flight is in a species buffer being stepped in lockstep) or fKillTrackAndSecondaries
  /// (whose secondaries are already in their buffers by the time a hook runs, so only the
  /// track itself dies).
  ///
  /// Those requests are honoured as far as they can be - the track is killed - and counted
  /// here, because a run that asked for something it did not get should say so rather than
  /// leave someone to find out from a dose that is quietly wrong.
  /// Tracks that were alive but not stepped this iteration, because the output buffer had no
  /// room for what they would have produced. They were carried forward untouched and stepped
  /// later, so nothing is lost - this is the cost of a tight pool, measured in deferred steps
  /// rather than in a wrong answer.
  long long throttled = 0;
  /// Events that lost a track and were transported again on a repair pass. Not an error - the
  /// answer is the one a run with room to spare would have given - but every one of them cost
  /// its shower being computed twice. If this is large, raise SetLiveTracksPerEvent.
  long long events_repaired = 0;
  /// Batches that ran out of buffer space and were re-run with a smaller batch. Not an error -
  /// every event is still transported, and the answer is the same one a correctly sized run
  /// would have produced - but it costs the work already done on the attempt that overflowed.
  /// If this is large, raise SetLiveTracksPerEvent so the first attempt fits.
  long long batch_retries = 0;
  long long unsupported_track_status = 0;
  /// Secondaries that did not fit the arena behind GetSecondaryInCurrentStep(), and so are
  /// missing from the lists a stepping action saw. GetNumberOfSecondariesInCurrentStep() stays
  /// exact regardless. Zero in every run of this project's pipeline; if it is not zero, raise
  /// the arena with SetSecondaryArenaCapacity.
  long long secondary_overflow = 0;
  /// Peak live tracks of each species, indexed by TrackSpeciesIndex.
  ///
  /// Five named fields before - peak_gamma through peak_alpha - which is the shape that has to
  /// be edited every time a species is added, in a struct whose whole job is to report on a
  /// run whose species set is not fixed. An array and species_of_index() name themselves.
  int peak_live[kNumTrackSpecies] = {};
  /// Energy carried out by particles this transport books rather than steps - the neutrinos - is
  /// `carried_away_total`, in MeV. The device has it per event (EmitterBooks::carried_away).
  /// How many were made of each flavour, and the total energy, so a run that made none says so
  /// rather than reporting a zero that could equally mean the accounting is off. Indexed by
  /// ParticleType.
  long long carried_by_species[static_cast<int>(ParticleType::kNumTypes)] = {};
  long long carried_away_n = 0;
  double carried_away_total = 0;
  /// Secondaries this port refuses to transport, counted at the point of emission and indexed
  /// by ParticleType so the report names each one. Hyperons, K0L/K0S, anti-nuclei, b/c hadrons.
  ///
  /// Non-zero is not an error in the sense that the run failed - it is an error in the sense
  /// that the answer is missing those particles' energy, and it says which particles. A primary
  /// of a refused species never gets this far: BeamOn ends the run instead.
  long long refused_by_species[static_cast<int>(ParticleType::kNumTypes)] = {};
  long long refused_total = 0;
  /// The kinetic energy of those refused secondaries, MeV, by species and in total. See
  /// EmitterBooks::refused_energy: a count is not a size, and an elastic recoil heavier than an
  /// alpha is refused for want of ion transport rather than for want of physics.
  double refused_energy_by_species[static_cast<int>(ParticleType::kNumTypes)] = {};
  double refused_energy_total = 0;
  /// Hadronic processes this transport reached and could not apply, by
  /// `had::HadronicRefusal`, with the energy each one cost. See physics/hadronic/wiring.cuh.
  long long had_refused_count[static_cast<int>(had::HadronicRefusal::kNumHadronicRefusals)] =
      {};
  double had_refused_energy[static_cast<int>(had::HadronicRefusal::kNumHadronicRefusals)] = {};
  long long had_refused_total = 0;
  /// P15: how many inelastic interactions and at-rest captures the run queued, how many chunk
  /// launches it took to run them, and the busiest single iteration.
  ///
  /// `max_queued_per_launch` IS THE NUMBER A SLOT COUNT IS CHOSEN AGAINST, and it is here so
  /// that choosing one is a measurement rather than a guess: a run whose busiest iteration
  /// queued 40 interactions gains nothing from 1,024 slots at 1.6 MB each, and one whose
  /// busiest queued 8,000 pays 200 chunk launches for 40.
  long long interactions = 0;
  long long interaction_chunks = 0;
  int max_queued_per_launch = 0;
  int interaction_slots = 0;
  std::size_t interaction_bytes = 0;
  /// P19: photo- and lepto-nuclear interactions the device drains ran, and how many photon
  /// interactions at or above 100 MeV had their photo-nuclear share turned into conversions by
  /// `G4GammaGeneralProcess` 11.1.1 (docs/RISK.md V207). Read back once at the end of the run.
  long long photo_nuclear = 0;
  long long lepto_nuclear = 0;
  long long photo_nuclear_to_conversion = 0;
  /// The deepest the photo-/lepto-nuclear queue got in any iteration, refused pushes included -
  /// what `Upload`'s capacity (a margin, not a proof: docs/RISK.md V210) is measured against.
  long long emx_max_queued = 0;
  /// Energy discarded by the neutron time cut, MeV, and how many neutrons it killed.
  ///
  /// Separate from `carried_away` because it is a different kind of loss and conflating them
  /// would hide both. A neutrino's energy leaves the event because it physically leaves; a
  /// neutron aged past 10 us has its energy DELETED, by a process whose stated purpose is to
  /// save CPU (`G4NeutronKiller.cc`: "The process to kill particles to save CPU"). Geant4 does
  /// the same thing and also does not conserve energy across it - see step_neutral - so
  /// reproducing it is right and reporting it is the only way anyone finds out.
  long long neutron_killed_n = 0;
  double neutron_killed_energy = 0;
  /// P22: the order `G4NeutronGeneralProcess` charged a boundary step in on this run (after
  /// `G4GPU_NEUTRON_GP_ORDER`), and whether it could act at all - the final stage, the combined
  /// table uploaded, and a neutron stepped in at least one iteration. See
  /// `TransportEngine::SetNeutronGeneralOrder`.
  had::NeutronGeneralOrder neutron_order = had::NeutronGeneralOrder::kGeant4_11_1_1;
  bool neutron_order_acted = false;
  long long abandoned = 0;         ///< tracks that got nowhere and were given up, and events never seeded because of them (docs/RISK.md V1033)
  double abandoned_energy = 0;     ///< their kinetic energy, MeV, which is in no dose
  double abandoned_available = 0;  ///< with their weights and what their masses can set free; more than 1e-5 of the beam's ends the run
  long long reactions_redone = 0;  ///< on the seats: made again because their products had found no place
  int overflow = 0;
};

/// `G4GPU_SCHED=seats`: the seat scheduler (host/seat_loop.hh) instead of the two-copy loop.
inline bool seats_selected() {
  const char* env = std::getenv("G4GPU_SCHED");
  return env != nullptr && std::strcmp(env, "seats") == 0;
}

/// A RUN'S PRIMARIES, ASKED FOR A WINDOW AT A TIME, so that a run of any length needs the host memory of one
/// window. `Take` gives `n` of them from `first` on, and fewer only when the run ends there; what it returns
/// holds until the next call. `first` never goes back below an earlier call's, but the same one may be asked for
/// again: a window that did not fit is taken once more, in smaller pieces.
template <typename real_t>
struct PrimaryFeed {
  virtual ~PrimaryFeed() = default;
  virtual const Primary<real_t>* Take(int first, int n, int* got) = 0;
};
/// All of them in one array of the caller's.
template <typename real_t>
struct PrimaryArray final : PrimaryFeed<real_t> {
  const Primary<real_t>* all;
  int size;
  PrimaryArray(const Primary<real_t>* p, int n) : all(p), size(p != nullptr ? n : 0) {}
  const Primary<real_t>* Take(int first, int n, int* got) override {
    *got = std::max(0, std::min(n, size - first));
    return all + first;
  }
};

/// A per-event callback, so that a G4UserEventAction and a G4UserSteppingAction can be
/// called the way Geant4 calls them.
///
/// The scores are already per event on the device - d_score_ is n_scorers by batch, indexed
/// by the event's slot in the batch - so this costs a host virtual call per event and no
/// extra device work. At 2.7 million events per second that is a few per cent of the run,
/// which is why it is only installed when a user action asks for it.
struct EventSink {
  virtual ~EventSink() = default;
  /// @p scores has one entry per scorer, in device_index order, for event @p event_id.
  virtual void Event(int event_id, const double* scores, int n_scorers) = 0;
};

template <typename real_t, typename StepHook>
struct SeatEngine;  // host/seat_table.cuh

/// The pools of a run with nuclear reactions, as they are now; 0 lanes where there is no pool.
struct FlatPoolsBuilt {
  int binary = 0, light_ion = 0, heavy = 0;  ///< lanes
  int slots = 0;                             ///< of the thread path
  long long tracks = 0;                      ///< places for tracks on one side
  std::size_t stack_to_come = 0;             ///< bytes that the interaction kernels' stack will take when the first of them runs
  std::size_t bytes = 0, planned = 0;        ///< what the flat pools take, and what they were planned to take
};

/// Owns the device-side scene and the track buffers, and runs events on them.
///
/// @tparam StepHook a device functor called once per step of every track - the general
///         step-level customisation point, and the only one that sees a real step rather than
///         an event aggregate. See core/step_hook.cuh, which is where the important part is:
///         a hook must REDUCE on the device, because anything that stores per step scales
///         with the amount of transport and so fails on exactly the runs worth doing.
///
///         The default is StepTap, which materialises steps into a capped buffer. That is the
///         right default only because it is the one hook that answers an arbitrary question
///         without being recompiled, and it is gated at runtime by a null pointer, so the
///         stock build pays one predicated load per step and nothing else. It is for
///         debugging and small runs. For production, instantiate this class on a StepTally
///         (or any other reducer) whose footprint is set by the question rather than by the
///         number of steps:
///
///             using QHook = StepTally<double, BinByEvent, QWeight>;
///             TransportEngine<double, QHook> engine;
///
///         and instantiate it in one .cu of your own, as tests/test_custom_hook.cu does. A
///         custom hook compiles its own kernels - they mangle on the hook type - so it pays
///         for them once, in its own translation unit, and never rebuilds g4gpu. The stock
///         hook's kernels are pre-built one family per object in out/transport_run.lib and
///         nothing downstream recompiles them.
template <typename real_t, typename StepHook = StepTap<real_t>>
class TransportEngine {
 public:
  /// Uploads @p scene. Materials were built with their production cuts already applied.
  ///
  /// @p batch_size 0 - the default - sizes the batch from the memory the device actually has
  /// free, which is what you want unless you have a reason not to. Pass a positive number to
  /// choose it yourself; it is honoured even if it does not fit, with a warning saying by how
  /// much, because a caller who asked for a specific batch usually has a reason and would
  /// rather see the allocation fail than be silently given a different run.
  ///
  /// Automatic sizing matters more than it used to. A track carries the G4Track block now, so
  /// a slot is 232 bytes rather than 88, and the batch that used to be the fixed default -
  /// 1048576 - needs 4.1 GB of track buffers where it once needed 1.6. That is more than an
  /// 8 GB card has free with a desktop running, which is not a hypothetical: it is how this
  /// was found.
  void Upload(const g4::FlatScene& scene, int batch_size = 0, int threads = 128);

  /// The uploaded scene as a table of seats that a host program feeds: tracks in, reactions and hits out
  /// (host/seats.hh). No BeamOn while the service lives. P49.
  std::shared_ptr<seats::Service> Serve(const seats::Config& config);

  /// The flat pools of the Binary cascade and the light ions, for the beam that comes: built where one of these primaries gains by them, given back
  /// where none does and @p run_events are many (docs/RISK.md V1126, V1215). Null: nobody knows the beam, and they are built. BeamOn asks it; every other way in
  /// must, before its first reaction.
  void PreparePools(const Primary<real_t>* primaries, int n, long long run_events = 0);
  /// What the last PreparePools left: a test reads it.
  FlatPoolsBuilt flat_pools_built();

  /// What Upload actually chose. Only meaningful after Upload.
  int ChosenBatch() const { return batch_; }

  /// Let a run finish even though particles were dropped for want of buffer space.
  ///
  /// Off by default, and it should stay off for anything whose answer matters: a dropped track
  /// is a particle that stopped being transported, so the dose comes out low and the run still
  /// looks like it worked. With this off, such a run ends instead of reporting.
  void AllowDroppedTracks(bool yes) { allow_dropped_ = yes; }
  bool DroppedTracksAllowed() const { return allow_dropped_; }

  /// Live track slots reserved per event, shared across all species. Default 4.
  ///
  /// This replaces five fixed per-species capacities that summed to 8.5 slots per event. They
  /// were guesses, and measurement showed them wrong in shape as well as size: B1 peaks at 1.00
  /// live gammas per event against 2 reserved, and 0.90 electrons against 4. A single pool
  /// divided by what is actually alive needs far less, because memory reserved for electrons is
  /// now available to gammas when the shower does not go that way.
  ///
  /// 4 is measured B1 peak (2.0) doubled. What this number bounds is CONCURRENCY - tracks alive
  /// at one instant, summed over the batch - not how many secondaries a step may create or how
  /// many tracks an event may produce. Raise it for a problem with higher multiplicity than a
  /// 6 MeV gamma beam; if it is too low the engine says so, loudly, because a dropped track is
  /// a dose that is too low rather than a slow run.
  ///
  /// Set before Upload.
  /// **A HADRON RUN WITH P15'S INELASTIC PROCESSES ON WANTS THIS RAISED, AND THE ARITHMETIC IS
  /// NOT ABOUT MEMORY.** The pool holds `batch * n` slots; a launch may step only as many
  /// tracks as `(capacity - live) / max_secondaries_per_step(species)`, and that reservation
  /// went from 4 to 48 for every hadronic species when the inelastic final states were wired,
  /// because one 4 GeV proton interaction in compact bone emits 29 secondaries (measured,
  /// `tests/test_inelastic_transport.cu`). At the default of 4 live tracks an event the spare
  /// budget is about 2 slots an event, which is one stepped hadron per 24 events - correct, and
  /// two dozen times the iterations.
  ///
  /// It is NOT raised automatically, and that is deliberate: the engine cannot know from the
  /// geometry whether the generator will produce a hadron, and raising it for a gamma run would
  /// cost that run pool memory it has no use for. `G4GPU_LIVE_PER_EVENT` overrides it for any
  /// program; `tools/b1_sweep.ps1` sets it for the proton and alpha beams and leaves the photon
  /// and electron ones alone.
  void SetLiveTracksPerEvent(double n) { live_per_event_ = (n < 1.0) ? 1.0 : n; }
  double GetLiveTracksPerEvent() const { return live_per_event_; }

  /// The share of FREE device memory the track buffers may occupy. Default 0.55.
  ///
  /// It governs both halves of the batch decision, deliberately: an automatic batch is the
  /// largest that fits inside this share, and a batch you set yourself is refused if it does
  /// not. One number, so raising it raises both - and so that "how much of the card may this
  /// run take" has a single answer rather than two that could disagree.
  ///
  /// It is a share of what is FREE rather than of what the card has, because a desktop is
  /// usually holding a gigabyte or two and that memory is not available whatever the card's
  /// specification says.
  ///
  /// Why not all of it: the track buffers are the biggest allocation but not the only one.
  /// The scene follows them - and a voxel phantom or a triangle mesh is not small - along with
  /// the per-event score array, the secondary arena, and whatever the driver keeps back.
  /// Leaving room means being wrong about the estimate costs throughput instead of a run.
  /// Raise it if you know what else is on the card; on a headless compute GPU 0.8 is
  /// reasonable, and on a desktop card driving monitors it is not.
  ///
  /// Set before Upload. Clamped to [0.05, 0.95] - 1.0 is not offered, because the allocations
  /// that follow the track buffers are not optional.
  void SetMemoryFraction(double f) {
    mem_fraction_ = (f < 0.05) ? 0.05 : ((f > 0.95) ? 0.95 : f);
  }
  double GetMemoryFraction() const { return mem_fraction_; }

  /// Runs @p n_events from primaries the host generated, filling `score_sum` and
  /// `score_sum_sq` with one entry per scorer.
  ///
  /// @p primaries points at n_events records; the engine uploads them a batch at a time.
  /// They come from G4VUserPrimaryGeneratorAction::GeneratePrimaries, called once per event,
  /// so a primary can be anything a user's code can compute. The device used to sample a
  /// Source description instead, which was faster and closed the set of possible primaries to
  /// whatever distributions the gun offered - a Gaussian beam spot could not be written.
  ///
  /// @p seed keys the per-track RNG, so a given seed reproduces a run's showers, and two different
  /// seeds are independent runs (docs/RISK.md V1122). Its low word is the first number of
  /// `/random/setSeeds`, its high word the second.
  /// A non-empty @p traj captures trajectory segments for the first `traj.max_event` events.
  /// A non-null @p sink is called once per event with that event's scores.
  /// @param stream_pos where in the seed's random stream this run's first primary sits. Zero
  ///        replays the start of the stream, which is what a freshly started process wants;
  ///        G4RunManager advances it by one per primary so that a second BeamOn in the same
  ///        process is an independent sample rather than a repeat of the first.
  RunStats BeamOn(int n_events, const Primary<real_t>* primaries, unsigned long long seed,
                  std::vector<double>& score_sum, std::vector<double>& score_sum_sq,
                  vis::TrajectoryBuffer traj = vis::TrajectoryBuffer{},
                  EventSink* sink = nullptr, long long stream_pos = 0) {
    PrimaryArray<real_t> all(primaries, n_events);
    return BeamOn(all.size, all, seed, score_sum, score_sum_sq, traj, sink, stream_pos);
  }
  /// The same from a feed, whose end is the run's: `n_events` is what to expect, and sizes the windows.
  RunStats BeamOn(int n_events, PrimaryFeed<real_t>& feed, unsigned long long seed,
                  std::vector<double>& score_sum, std::vector<double>& score_sum_sq,
                  vis::TrajectoryBuffer traj = vis::TrajectoryBuffer{},
                  EventSink* sink = nullptr, long long stream_pos = 0);

  void Free();

  const Scene<real_t>& scene() const { return scene_; }
  const geom::Geometry<real_t>& geometry() const { return geom_; }
  const std::vector<data::Material<real_t>>& materials() const { return h_mats_; }
  int batch() const { return batch_; }
  /// The photo- and lepto-nuclear tables on the device, as uploaded.
  const had::EmExtraTables<real_t>& GetEmExtraTables() const { return emextra_tables_.view; }

  /// Energy deposit per voxel cell after the last BeamOn, in MeV, indexed by cell. Empty when
  /// no scorer asked for per-voxel scoring. Accumulated over the whole run rather than per
  /// event: a per-event copy of a 512-cubed grid is 130 million doubles a batch.
  const std::vector<double>& voxel_scores() const { return h_voxel_score_; }

  /// Which processes to run. Must be set before Upload; all on is the validated default.
  void SetProcesses(const ProcessFlags& f) { processes_ = f; }
  const ProcessFlags& GetProcesses() const { return processes_; }

  /// Which Geant4 configuration this run is the like-for-like partner of, and which of P8's
  /// hadronic processes are active. See physics/hadronic/wiring.cuh.
  ///
  /// A RUN-TIME setting, so that both columns of the comparison table come out of one binary -
  /// docs/RISK.md V45 is what a second binary costs. Set before BeamOn; the wiring struct is
  /// built at each launch, so this can change between runs in one process.
  void SetHadronicStage(had::HadronicStage s) { had_stage_ = s; }
  had::HadronicStage GetHadronicStage() const { return had_stage_; }
  /// P22: how `G4NeutronGeneralProcess` charges a step that ended on a boundary - 11.1.1's order
  /// (the count carried on the neutron's track and charged at the NEXT material's
  /// mean free path) or the reordered one (each step at the length it was taken with: this
  /// port before P22, to the bit). See `had::NeutronGeneralOrder`; docs/RISK.md V219, V230.
  /// `Upload` sets it to what `G4GPU_NEUTRONS` says, the reordered one unless that is 11.1.1 (V977),
  /// so a call of this has to come after `Upload`.
  ///
  /// Beside the stage and for the stage's reasons: a run-time setting, read at each launch, and
  /// `G4GPU_NEUTRON_GP_ORDER=11.1.1` or `=reordered` overrides it per launch, because
  /// `examples/B1` is Geant4's own B1 and no UI command reaches a setter. It acts only in the
  /// final stage, the one stage with a general process.
  void SetNeutronGeneralOrder(had::NeutronGeneralOrder o) { neutron_order_ = o; }
  had::NeutronGeneralOrder GetNeutronGeneralOrder() const { return neutron_order_; }
  void SetHadronicProcesses(bool decay, bool elastic, bool capture) {
    had_decay_ = decay;
    had_elastic_ = elastic;
    had_capture_ = capture;
  }
  /// The two P15 adds, and they are two switches rather than one because Geant4 has two sets of
  /// UI names: `/process/inactivate protonInelastic` and its eight siblings, against
  /// `/process/inactivate hBertiniCaptureAtRest` and its two. A like-for-like column that
  /// switched both off with one flag could not be built against a Geant4 that switched one.
  ///
  /// `inelastic` off is the configuration every dose in this project was measured in before
  /// P15; `at_rest` off is `HadronicStage::kStage1`'s, where a stopped negative hadron decays
  /// on both sides instead.
  void SetHadronicInelastic(bool inelastic, bool at_rest) {
    had_inelastic_ = inelastic;
    had_at_rest_ = at_rest;
  }
  /// The five ion names on their own - see `had::HadronicWiring::ion_inelastic` for why the
  /// sweep needs them separable from `protonInelastic`.
  ///
  /// `G4GPU_ION_INELASTIC=0` in the environment overrides this at Upload, for the same reason
  /// `G4GPU_LIVE_PER_EVENT` overrides the pool size: `tools/b1_sweep.ps1` drives a stock
  /// exampleB1.exe through macros, and there is no UI command that reaches a setter.
  void SetIonInelastic(bool on) { had_ion_inelastic_ = on; }
  bool GetIonInelastic() const { return had_ion_inelastic_; }

  /// P19: `G4EmExtraPhysics`' processes - `photonNuclear`, `electronNuclear` with
  /// `positronNuclear`, and `muonNuclear` - three switches for Geant4's three sets of UI names.
  /// All on is QBBC. `G4GPU_PHOTON_NUCLEAR=0`, `G4GPU_ELECTRO_NUCLEAR=0` and
  /// `G4GPU_MUON_NUCLEAR=0` override them per launch, for the stock exampleB1 the sweep drives.
  void SetEmExtraProcesses(bool photon, bool electro, bool muon) {
    had_photon_nuclear_ = photon;
    had_electro_nuclear_ = electro;
    had_muon_nuclear_ = muon;
  }
  /// `/process/em/UseGeneralProcess`, which decides where `photonNuclear` can act at all: ON
  /// (QBBC, the default) confines it to 2 m_e - 100 MeV and hands its share above to conversion
  /// (docs/RISK.md V207); OFF makes it a competitor at every energy. `G4GPU_GAMMA_GENERAL_PROCESS
  /// =0` overrides it per launch.
  void SetGammaGeneralProcess(bool on) { gamma_general_on_ = on; }
  bool GetGammaGeneralProcess() const { return gamma_general_on_; }

  /// How many interactions may run AT ONCE, which is the number of workspace slots the run
  /// allocates. Set before Upload; 0 asks for the default.
  ///
  /// ONE SLOT IS 2,237,728 BYTES since P24 (2,020,152 before it, 1,604,928 before P9e's ion arm) -
  /// `had::InteractionSlot` plus one `ftf::entry::Workspace`, both pinned by static_assert (V237) -
  /// and the engine prints the total. A shortage costs launches and not interactions: the queue
  /// is drained in chunks of this many, so every queued interaction runs whatever this is set
  /// to. docs/RISK.md V188 is why the capacity works that way round, and V189 is the
  /// measurement the default came from.
  void SetInteractionSlots(int n) { interaction_slots_request_ = n; }
  int GetInteractionSlots() const { return n_interaction_slots_; }
  /// How many pending interactions the queue holds in one launch. Set before Upload; 0 asks for
  /// the default, which is the track pool and is a BOUND (see the member's own comment). A
  /// smaller one is legal and its overflow is `kInelasticQueueFull`, counted and printed.
  void SetInteractionQueueCapacity(int n) { queue_capacity_request_ = n; }

  /// Read PhotonEvaporation5.7 and upload it, so a capture cascade on the device has a level
  /// scheme to walk. Set before Upload. **ON by default since P8d**, which is what
  /// `SetNuclearLevelData`'s own comment promised: "this port will too, the day the neutron
  /// general process is wired".
  ///
  /// Geant4 does it unconditionally - `G4ExcitationHandler::SetParameters` calls
  /// `G4NuclearLevelData::UploadNuclearLevelData(Zmax+1)` at initialisation whether a neutron
  /// ever arrives or not - and the reason this was off was that the only consumer, the capture
  /// sub-process of the neutron general process, was unreachable. It is reachable now
  /// (`physics/hadronic/neutron_wiring.cuh`), and a neutron that captures with a null level
  /// table gets whatever `G4PhotonEvaporation::BreakUpChain` does with no levels rather than the
  /// cascade Geant4 produces - which is a wrong dose rather than a missing feature.
  ///
  /// THE COST IS REAL AND IS THE REASON THE SETTER SURVIVES: `read_all_level_data` opens 3110
  /// files and uploads 9.52 MB. Turning it off is the right thing for a gamma- or electron-only
  /// run that cannot make a neutron, and `Upload` prints what it cost when it is on.
  ///
  /// What it is NOT is a switch on the physics: the table is checked against the host copy
  /// level by level and the cascade on top of it by `tests/test_capture_device.cu`, which calls
  /// `host/upload_level_data` directly, so the path is exercised whatever this is set to.
  void SetNuclearLevelData(bool on) { load_level_data_ = on; }
  bool GetNuclearLevelData() const { return load_level_data_; }

  /// How many secondaries the arena behind GetSecondaryInCurrentStep() can hold in one kernel
  /// launch, across every track in flight. Not a per-step limit - a step may create as many
  /// secondaries as physics makes - and the default is sized against the batch. Set before
  /// Upload.
  void SetSecondaryArenaCapacity(int n) { sec_capacity_ = n; }

  /// The per-step hook, copied by value into every kernel launch. Set it before BeamOn; the
  /// copy the kernels get is taken at launch, so any device pointers inside it must already
  /// be allocated.
  void SetStepHook(const StepHook& h) { hook_ = h; }
  StepHook& GetStepHook() { return hook_; }
  const StepHook& GetStepHook() const { return hook_; }

 private:
  static std::vector<int> DistinctZ(const g4::FlatScene& scene) {
    std::vector<int> zs;
    for (int i = 0; i < scene.materials.count; ++i) {
      const auto& m = scene.materials.m[i];
      for (int e = 0; e < m.n_elements; ++e) {
        const int z = static_cast<int>(m.z[e] + 0.5);
        bool seen = false;
        for (int q : zs) {
          if (q == z) { seen = true; break; }
        }
        if (!seen) { zs.push_back(z); }
      }
    }
    std::sort(zs.begin(), zs.end());
    return zs;
  }

  int batch_ = 0, threads_ = 128, n_volumes_ = 0, n_materials_ = 0, n_scorers_ = 1;
  struct BeforePools { int batch = 0, slots = 0; long long places = 0; std::size_t kept_free = 0; };
  BeforePools pools_from_;  ///< what the engine had before the flat pools, and what was kept free for their stack and code
  bool pools_asked_ = false, pools_said_ = false, pools_refused_ = false;  ///< since Upload; that a beam has none was said; no room for them
  ProcessFlags processes_{};
  StepHook hook_{};
  int sec_capacity_ = 0;
  double mem_fraction_ = 0.55;
  double live_per_event_ = 4.0;
  bool allow_dropped_ = false;
  geom::Volume<real_t>* d_vols_ = nullptr;
  data::Material<real_t>* d_mats_ = nullptr;
  em::RangeTable<real_t>* d_rt_ = nullptr;
  geom::Solid<real_t>* d_pool_solids_ = nullptr;
  geom::Transform<real_t>* d_pool_xforms_ = nullptr;
  real_t* d_pool_aux_ = nullptr;
  short* d_voxels_ = nullptr;
  /// Per-cell class index and per-class layer, uploaded only when some voxel class was given
  /// a layer of its own. Null otherwise, which is what switches the navigator's per-point
  /// layer path off. See geom::VoxelStore.
  short* d_voxel_class_ = nullptr;
  int* d_class_layer_ = nullptr;
  unsigned char* d_class_absent_ = nullptr;
  real_t* d_tri_ = nullptr;
  real_t* d_bvh_ = nullptr;
  int* d_daughter_ = nullptr;  ///< geom::Geometry::daughter, and Geant4's slices after it
  geom::SliceHeader<real_t>* d_slice_header_ = nullptr;
  geom::SliceNode* d_slice_node_ = nullptr;
  int* d_slice_ = nullptr;
  int* d_slice_content_ = nullptr;
  double* d_score_ = nullptr;
  /// Device counter behind RunStats::unsupported_track_status.
  int* d_status_warn_ = nullptr;
  /// The one allocation every species buffer is carved out of. See TrackSlab.
  char* d_track_arena_ = nullptr;
  /// Event ids that lost a track, so a repair pass can transport just those events again
  /// instead of the whole batch. See the repair block in BeamOn.
  int* d_dropped_ = nullptr;
  int* d_dropped_count_ = nullptr;
  /// P64: the first track with a number that is not finite. See TrackBuffer::nonfinite.
  NonFiniteTrack* d_nonfinite_ = nullptr;
  int dropped_capacity_ = 0;
  /// Bytes in each half of the arena; the two halves ping-pong.
  size_t arena_half_ = 0;
  /// Live-track slots each half may hold, shared across the species. See
  /// SetLiveTracksPerEvent.
  long long pool_ = 0;
  /// The arena behind G4Step::GetSecondaryInCurrentStep. Reset once per kernel launch, so it
  /// only ever has to hold the secondaries made by one launch rather than by a whole run.
  SecondaryArena sec_{};
  /// Energy deposit per voxel cell, summed over the whole run, or null when no scorer asks
  /// for it. One entry per cell in the scene's voxel pool, so a scene with no voxel volume
  /// allocates nothing.
  /// One batch of primaries, uploaded per batch. See BeamOn.
  Primary<real_t>* d_primaries_ = nullptr;
  double* d_voxel_score_ = nullptr;
  int n_voxel_cells_ = 0;
  /// `G4VMscModel::xSectionTable` for the e+- WentzelVI model - the transport mean free path
  /// above `em::kMscEnergyLimit()`. Always built, because any run that makes a lepton can make
  /// one above 100 MeV: a 1 GeV photon beam's first pair does. See em/wentzel_msc.cuh.
  em::WentzelLeptonTable<real_t>* d_wv_ = nullptr;
  /// P44: eIoni's and eBrem's lambda tables for the e+- integral approach; null with
  /// `G4GPU_EM_INTEGRAL=0`. See host/lepton_lambda_upload.cuh.
  em::LeptonLambdaTables<real_t>* d_lepton_lambda_ = nullptr;
  /// P52: the muons', hadrons' and ions' tables. See host/hadron_lambda_upload.cuh.
  em::HadronLambdaTables<real_t>* d_hadron_lambda_ = nullptr;
  /// P52: which element of a compound. See host/element_selectors_upload.cuh.
  em::EmElementSelectors<real_t>* d_elements_ = nullptr;
  /// Built only when the scene can actually see a hadron - it is 256 bins x 2 species x
  /// every material, and a photon run has no use for it. Null in Scene when not built.
  em::HadronRangeTable<real_t>* d_hrt_ = nullptr;
  /// `hadElastic`'s device tables and the allocations behind them. See
  /// host/hadronic_upload.cuh; the view inside it is copied into every kernel launch as part
  /// of `had::HadronicWiring`.
  ElasticTableOwner<real_t> elastic_tables_{};
  /// PhotonEvaporation5.7 on the device, and the host copy it was uploaded from. Empty only if
  /// `SetNuclearLevelData(false)` was called before Upload; see that setter for why the default
  /// changed with P8d.
  LevelTableOwner level_tables_{};
  data::LevelTableStorage level_storage_{};
  bool load_level_data_ = true;
  /// The neutron's cross sections on the device: G4NeutronElasticXS and G4NeutronCaptureXS for
  /// `HadronicStage::kStage1`, and G4NeutronGeneralProcess's five combined tables for `kFinal`.
  /// `d_neutron_xs_` below points into this. See host/neutron_upload.cuh.
  NeutronTableOwner<real_t> neutron_tables_{};
  std::vector<data::Material<real_t>> h_mats_;
  std::vector<double> h_voxel_score_;
  geom::Geometry<real_t> geom_{};
  Scene<real_t> scene_{};
  /// Every track in flight, of every species, on each side of the ping-pong.
  ///
  /// There used to be five of these per side, one per species, and their capacities had to be
  /// guessed before the run - which is what tied the memory layout to the physics list and made
  /// "how many electrons might there be" a question somebody had to answer in advance. There is
  /// one number now: how many tracks may be alive. Whether they are gammas or alphas is the
  /// pool's business only in so far as each carries its own species.
  DeviceTracks<real_t> tracks_[2];

  /// ONE index list per side, bucketed by species. Rebuilt every iteration.
  ///
  /// Dispatch needs each species contiguous - a warp whose threads take different physics paths
  /// serialises through all of them - and this is what provides it. It used to be one ARRAY per
  /// species, each sized at the whole pool because any one species may in principle be all of
  /// it, and that made the memory cost of naming a species `4 * pool` bytes a side. With five
  /// species that was 40 bytes on top of a 236-byte slot, which was worth not thinking about.
  /// With sixteen it is 128, a 54% surcharge on the track arena and therefore a 35% smaller
  /// batch - paid by a gamma run that will never see a kaon.
  ///
  /// A counting sort removes the dependence entirely: one array of `pool_` ints, a histogram
  /// pass, a host-side prefix sum, and a scatter pass that writes each species into its own
  /// contiguous range. Four bytes a slot for any number of species. The cost is a second kernel
  /// launch per iteration - B1 drains in about 110 of them, at a few microseconds each, against
  /// a batch that takes some hundreds of milliseconds.
  int* idx_[2] = {};
  /// kNumTrackSpecies ints per side, used twice per iteration: as the histogram, read back to
  /// the host to build the offsets, then zeroed and reused as the scatter cursors. One
  /// allocation, and the offsets travel to the scatter kernel as a by-value argument rather
  /// than through a third buffer.
  int* idx_n_[2] = {};
  /// Tracks whose species no kernel steps. A tripwire rather than an accounting line: the
  /// emitter refuses such a species before it can be appended and BeamOn refuses it as a
  /// primary, so anything counted here got past both guards.
  int* d_unknown_ = nullptr;
  /// Energy carried out of each event by a booked-not-stepped species. batch_ doubles.
  double* d_carried_away_ = nullptr;
  /// Counts of booked-not-stepped secondaries by ParticleType, and refused ones. Both written
  /// at emission by BufferEmitter::push through EmitterBooks.
  int* d_carried_n_ = nullptr;
  int* d_refused_ = nullptr;
  double* d_refused_e_ = nullptr;
  /// P8's per-refusal ledgers: one count and one energy per `had::HadronicRefusal`.
  int* d_had_refused_n_ = nullptr;
  double* d_had_refused_e_ = nullptr;
  had::HadronicStage had_stage_ = had::HadronicStage::kStage1;
  /// The stage the last BeamOn actually ran - `had_stage_` unless `G4GPU_HADRONIC_STAGE` said
  /// otherwise. It is what the report prints.
  had::HadronicStage had_stage_used_ = had::HadronicStage::kStage1;
  /// P22: the neutron general process's order, as set (by `Upload` from `G4GPU_NEUTRONS`, V977) and as the last launch USED it after
  /// `G4GPU_NEUTRON_GP_ORDER`. The report prints the second, as it prints the stage.
  had::NeutronGeneralOrder neutron_order_ = had::NeutronGeneralOrder::kGeant4_11_1_1;
  had::NeutronGeneralOrder neutron_order_used_ = had::NeutronGeneralOrder::kGeant4_11_1_1;
  /// Iterations of this run with a neutron alive, so the report says the order on a run where
  /// it could have acted and is silent on one where no neutron was ever stepped.
  long long neutron_iterations_ = 0;
  /// Once per engine: an unrecognised `G4GPU_NEUTRON_GP_ORDER` is said once, not per launch.
  bool neutron_order_env_warned_ = false;
  bool had_decay_ = true;
  bool had_elastic_ = true;
  bool had_capture_ = true;
  /// Energy and count discarded by the neutron time cut. Two words, written by run_step_neutral.
  double* d_killed_energy_ = nullptr;
  int* d_killed_n_ = nullptr;
  /// The neutron's combined cross-section table, or null.
  ///
  /// NON-NULL SINCE P8d, in every run whose `G4PARTICLEXSDATA` resolves - it is
  /// `neutron_tables_.d_general`, not a separate allocation. `Upload`'s refusal is still there
  /// and is still what keeps a table from arriving without its final states; what changed is
  /// that the final states arrived, so the refusal now checks that the two per-process data
  /// sets and the level scheme came with the table instead of refusing the table outright.
  had::NeutronGeneralXs<real_t>* d_neutron_xs_ = nullptr;

  // ---- P15: the inelastic processes, the at-rest captures, and where they run.
  /// The five `G4ParticleInelasticXS` data sets and `G4BGGPionInelasticXS`. See
  /// `host/hadronic_upload.cuh`; the view inside it travels in `had::HadronicWiring`.
  InelasticTableOwner<real_t> inelastic_tables_{};
  bool had_inelastic_ = true;
  bool had_ion_inelastic_ = true;
  bool had_at_rest_ = true;
  /// The interaction queue: `queue_capacity_` entries of `had::PendingInteraction`, its cursor,
  /// and the view the steppers push through.
  ///
  /// SIZED AT THE POOL BY DEFAULT, and that is a bound rather than an estimate - one track
  /// queues at most one interaction per launch and a launch steps at most `pool_` tracks. The
  /// same argument `sec_.capacity` uses, and it costs 408 bytes an entry against a buffer slot's
  /// 254 (both 16 more since P22, the neutron's carried interaction length - docs/RISK.md V231),
  /// so a full-size queue is 1.6 times the track arena. `SetInteractionQueueCapacity`
  /// exists for a caller who wants it smaller and accepts `kInelasticQueueFull` refusals.
  had::PendingInteraction<real_t>* d_queue_ = nullptr;
  int* d_queue_cursor_ = nullptr;
  int queue_capacity_ = 0;
  int queue_capacity_request_ = 0;
  /// The counting sort that bins the queue by model, so each interaction kernel is launched
  /// over a contiguous range of its own entries. One index per queue slot and one counter per
  /// bucket - the same shape `idx_` and `idx_n_` have for the species dispatch, and used twice
  /// the same way: as the histogram, then as the bump cursors.
  int* d_qidx_ = nullptr;
  int* d_qcount_ = nullptr;
  /// Interactions whose species had a process and no model in range. Booked by name in the
  /// stepper (`kNoInelasticModel`); counted here so the report can say how many never reached
  /// a kernel at all.
  long long interactions_no_model_ = 0;
  /// The workspace pool the interaction kernel runs in: `n_interaction_slots_` slots of
  /// `had::InteractionSlot` plus FTFP's own pool of the same count, through its own contract.
  ///
  /// A STATED, PRINTED, MEASURED CAPACITY. One slot is 2,237,728 bytes (V237) and the queue is drained
  /// in chunks of this many, so a shortage costs launches and not interactions - docs/RISK.md
  /// V188 has the argument and V189 the throughput measurement behind the default.
  /// Since docs/RISK.md V233 the slots, the channel table, FTFP's pool and the Fermi break-up
  /// pool are built and freed through `had::build_interaction_pool`, and this is what it
  /// returned: the device view's address, the sizes, and what it allocated, opaque.
  had::InteractionPoolOwner<real_t> interaction_pool_{};
  int n_interaction_slots_ = 0;
  int interaction_slots_request_ = 0;
  std::size_t interaction_bytes_ = 0;
  /// Has the device stack been raised to what the interaction kernels need?
  ///
  /// FALSE UNTIL AN INTERACTION IS QUEUED (until P19, until a hadron was live - docs/RISK.md
  /// V210). `Upload` sets 16,384 - what the stepping kernels and the solid engine need - and
  /// `RaiseStackForInteractions` sets 86,016 on the first iteration that queued anything. A photon or electron run never calls it and keeps 28% of its
  /// throughput: measured on B1's 2,000,000-event gamma gate, 1.72e6 events/s at 16,384
  /// against 1.24e6 at 86,016, with the dose identical to every printed digit. docs/RISK.md
  /// V190 has the whole table.
  bool stack_raised_ = false;
  /// What `RaiseStackForInteractions` reserved, and the kernel whose frame decided it - kept so
  /// the report can check the driver never had to raise it further (docs/RISK.md V196).
  std::size_t stack_reserved_ = 0;
  const char* stack_kernel_ = "";
  /// The per-thread device stack for the STEPPING kernels, in bytes: 16,384, or
  /// `G4GPU_STACK_BYTES`.
  ///
  /// THIS ONE IS LOAD-BEARING IN A WAY THE INTERACTION KERNELS' RESERVATION IS NOT, and the
  /// difference is measured (V196). The solid engine's distance routine recurses, so ptxas
  /// cannot size a stepping kernel's stack - "Stack size for entry function ... cannot be
  /// statically determined" - and for such a kernel the driver raises nothing: a recursive probe
  /// launched under a 1,024-byte limit took an illegal memory access at a recursion depth of
  /// two. A kernel whose stack ptxas CAN size is different, and is `RaiseStackForInteractions`'s
  /// business.
  static std::size_t stepping_stack_bytes() {
    if (const char* env = std::getenv("G4GPU_STACK_BYTES")) {
      const long v = std::atol(env);
      if (v >= 1024) { return static_cast<std::size_t>(v); }
    }
    return 16384u;
  }
  /// Raises the device stack once, to what the five interaction kernels need, and refuses
  /// loudly if the device cannot. Called from `BeamOn` on the first iteration with a hadron in
  /// it. The number is READ OFF THE KERNELS - `cudaFuncGetAttributes(...).localSizeBytes` - and
  /// not written down here; see the function for why that is the right number and the only one
  /// that cannot go stale when a model's frame grows.
  void RaiseStackForInteractions();
  void flat_pools_in_(const char* beam, bool heavy);
  void flat_pools_out_(const char* beam, const char* why);
  void free_track_arena_();
  void make_track_arena_();
  void rebuild_interaction_slots_(int n);
  void say_no_pools_(int waiting);
  /// The stack a thread the interaction kernels need, read off them; `frame` takes the largest frame.
  std::size_t InteractionStackBytes(std::size_t* frame);
  /// Device bytes the raise will take, 0 once it is done.
  std::size_t StackRaiseBytes();
  void WireLaunch(had::HadronicWiring<real_t>& had_wiring, EmitterBooks& books, double* carried);
  void LendSeats(SeatEngine<real_t, StepHook>* e, double* score, double* carried, int stride);
  /// Device memory for the code of the stepping kernels, which CUDA loads one by one as a run first uses them.
  /// MEASURED, AND KEPT TRUE BY THE GATE: 122 MB on the Titan V on 2026-12-24. With G4GPU_CHECK_KERNEL_CODE=1
  /// Upload loads them all, which takes half a second, and ends the program with 3 when less than 16 MB of this
  /// are left; build_all.bat runs it so (docs/RISK.md V1006).
  static constexpr std::size_t kStepCodeBytes = std::size_t(160) << 20;
  void CheckStepCode();
  /// The flat cascades' code on top of it, 51 MB by their ELF headers. Kept when their pools are built, from the tracks.
  static constexpr std::size_t kFlatCodeBytes = std::size_t(64) << 20;

  /// How many interactions the run queued, and the largest number any one launch produced.
  /// The second is what a slot count is chosen against; see the report.
  long long interactions_queued_ = 0;
  long long interaction_chunks_ = 0;
  int max_queued_per_launch_ = 0;
  /// Stepping iterations this run, and how many of them had a hadron alive - each of those pays
  /// P15's read-back of its queue cursor, a device synchronisation. Printed since P19, because a
  /// photon run makes hadrons now and this is the number its clock moves with (docs/RISK.md
  /// V210).
  long long iterations_run_ = 0;
  long long hadron_iterations_ = 0;

  // ---- P19: G4EmExtraPhysics' four processes.
  /// P13's tables on the device and the per-material thresholds; see
  /// `host/hadronic_upload.cuh`'s `upload_emextra_tables`.
  EmExtraTableOwner<real_t> emextra_tables_{};
  bool had_photon_nuclear_ = true;
  bool had_electro_nuclear_ = true;
  bool had_muon_nuclear_ = true;
  bool gamma_general_on_ = true;
  /// What the last launch actually ran with, env overrides applied: photon, electro, muon,
  /// general process. The report prints the last.
  bool emx_config_used_[4] = {true, true, true, true};
  /// The photo- and lepto-nuclear queue - `had::HadronicWiring::emx_queue` - and its cursor.
  /// A BOUND, sized by the EM rows' throttle at Upload; see the allocation's comment.
  had::PendingInteraction<real_t>* d_emx_queue_ = nullptr;
  int* d_emx_cursor_ = nullptr;
  int emx_queue_capacity_ = 0;
  /// `had::kNumEmxStats` device counters, read back once per run.
  unsigned long long* d_emx_stats_ = nullptr;
  /// How many drain launches the run made - the report's condition, and its cost in launches.
  long long emx_drain_launches_ = 0;
  /// The two drain kernels' `localSizeBytes`, read at Upload (docs/RISK.md V210).
  std::size_t emx_frame_photo_ = 0;
  std::size_t emx_frame_lepto_ = 0;
  /// The widest event window a run has had since Upload, in bytes. It stood beside all that `later` in BeamOn keeps, so
  /// a later run may have as much without asking what of that has been taken by now.
  std::size_t window_kept_ = 0;
};


// The kernels this engine launches are __global__ templates. A __global__ template defined in
// a header gets a device stub emitted into every translation unit that instantiates it, so the
// kernels and these method bodies live in host/transport_run_impl.cuh and the instantiation
// for double is declared here and defined in transport_run.cu. Since P8e the twenty stock
// kernels are not in that file either - one translation unit per kernel family, archived into
// out/transport_run.lib - which is what this class's own declaration below does for the host
// code: it keeps the instantiation in exactly one object. Read the block under the kernels in
// transport_run_impl.cuh for how the kernels get the same treatment.
extern template class TransportEngine<double, StepTap<double>>;

}  // namespace g4gpu::host
