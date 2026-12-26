// The scheduler's interface: how work enters the transport engine, who may do it, and how it
// comes back. Plain C++17, no CUDA and no Geant4 type, so a host program, a test and the hybrid's
// Geant4 side all include it.
//
// THE MODEL, in one paragraph (docs/RISK.md V1000; the design is the lead's design_scheduler_v2).
// Every live track sits in one fixed table of SEATS. A step may only be launched with seats already
// granted for the most children it can publish, so the table cannot overflow whatever the beam,
// the material or the shower does; when it is more than half full the lowest energies go first, and
// if it still jams one track at a time - the CAPTAIN - is followed to its end on a small reserve.
// Nothing here is sized from a measured number of tracks an event: a caller is told "no room now"
// and asked to come back, and a run is slowed by a shower, never ended by one.
//
// ---------------------------------------------------------------- THE CONTRACT
//
// C1. NO ROOM IS AN ANSWER, NOT AN ERROR. `submit`, `open_event` and `take_branch` never block and
//     never exit for want of memory: they do what fits and say how much that was. What was not
//     taken is still the caller's, unchanged.
//
// C2. NO HOST THREAD SLEEPS WHILE A REACTION IT COULD RUN IS WAITING. A thread that was told "no
//     room now", or that waits for its event, calls `wait` and does what it returns: take a
//     request, drain hits, or try again. A thread that sleeps in a loop of its own instead can hang
//     the run (337 of 1,200 model runs did): the table may be full of tracks whose reactions only
//     that thread would run.
//     ONE CASE IS NOT LEFT TO THE CALLER TO REMEMBER. Tracks of an event that the device cannot step
//     (`kHostTrack`) can be taken by that event's thread and by no other, and a table full of them has
//     room for nothing: P61's driver hung there, waiting for room alone. So EVERY `wait` by the
//     thread that opened an event, and every `wait` that names one, reports `kWork` for that event's
//     host tracks, asked for or not. After `kWork`, `take` what was asked for and `take_branch` for the
//     own event; one of the two has something.
//
// C3. THE SIDE IS FIXED BEFORE THE FIRST RANDOM NUMBER. A request returned by `take` belongs to the
//     host for good and one the device has started is never offered. The two sides do not give the
//     same reaction, and a slow or large one is not a random one, so passing it on when it turns
//     out badly would thin out exactly those (up to 12 sigma when it was done). `give` therefore
//     has no "I could not do it, somebody else please": see `Outcome::kFailed`.
//
// C4. TAKING A REQUEST RESERVES THE ROOM FOR ITS ANSWER. So `give` never says "no room", and
//     consumers may come and go: `detach` is legal at any moment the consumer holds nothing.
//
// C5. AN EVENT IS COMPLETE WHEN ITS LIVE COUNT IS ZERO, and the engine keeps the count. It is one
//     for `open_event` (a hold, let go by `no_more_tracks`), plus one for each track submitted, and
//     moves by the net change of every launch, reaction and branch before any child of it can run.
//     So an event is never reported complete early, and moving a track changes nothing.
//
// C6. HITS ARE DRAINED BY WHOEVER WAITS. With `Scoring::kHits` a step launch is limited by the free
//     hit space too, so hits left undrained stop the run's steps, and `wait` reports `kHits`
//     before anything else.
//
// C7. NOTHING IS DROPPED SILENTLY. Everything submitted is, at the end, transported, returned
//     or refused under a name, and `Ledger::closes` says whether the sums agree. The three limits
//     that remain end the run with a `Stop` naming the track, never with a truncated answer.
//
// MEMORY. Every array passed in is the caller's and is read or written only during the call.
// Nothing returned points into the engine. The engine's own memory is fixed at start and does not
// grow with the number of events, tracks or steps.
//
// THREADS. Every method of `Service` may be called from any thread at any time, except `finish` (one
// thread, once). The service is made by its engine (host/transport_run.cuh), not here. A `Consumer`
// id is used by one thread at a time. An event's own thread is not special: any thread may drain its
// hits or wait for it.
//
// STABLE. After the first commit this header is only added to (new enumerators before the
// `kNum...`, new fields at the end with a default, new virtuals with a default body), so a
// file written against it keeps compiling. `kInterfaceVersion` counts the additions.
// Version 5 adds Config::run and nothing else: a caller that draws a new seed for each run changes nothing. An event
// number of 2^32 or more now stops the run by name, because the random numbers go by the event's number.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "core/fatal.hh"

namespace g4gpu::seats {

inline constexpr int kInterfaceVersion = 5;

// ---------------------------------------------------------------- what travels

/// An open event: an index in [0, Config::open_events), reused after `close_event`. The caller's own
/// event number is `open_event`'s argument and comes back in `EventDone`.
using EventSlot = int;
inline constexpr EventSlot kNoEvent = -1;

/// Why the device gives a track to the host (`Track::to_host`, and counted in the ledger).
enum class HostReason : int {
  kNone = 0,
  kVolume,      ///< it stands in a volume the device leaves alone (`Config::host_volumes`)
  kEnergy,      ///< its species is the host's above some energy (`Config::host_above`)
  kNavigator,   ///< the device's navigator gave up: a solid it lacks, or too many steps of no length
  kNumHostReasons
};
inline constexpr int kNumHostReasons = static_cast<int>(HostReason::kNumHostReasons);

/// One particle between steps: what a caller submits, what a reaction makes, what a branch carries.
/// MeV, mm, ns and Geant4's PDG codes (10LZZZAAAI for an ion).
struct Track {
  std::int32_t pdg = 0;
  /// The nuclide of an ion, and zero for anything else. `excitation` in MeV: a species or level the
  /// engine cannot step is refused under its name by `submit`, never stepped as something near it.
  std::int32_t z = 0, a = 0;
  double excitation = 0;
  double ekin = 0;
  double pos[3] = {0, 0, 0};
  double dir[3] = {0, 0, 1};
  double polarization[3] = {0, 0, 0};
  double global_time = 0, local_time = 0, proper_time = 0;
  double track_length = 0;
  double weight = 1;
  /// Where the track began (G4Track::GetVertex*); a track without them began where it is.
  bool has_vertex = false;
  double vertex_pos[3] = {0, 0, 0};
  double vertex_dir[3] = {0, 0, 1};
  double vertex_ekin = 0;
  std::int32_t creator_process = 0;
  /// The generator's key and the steps already taken: the pair names every random number the track
  /// will ever draw, so what it does does not depend on where or when it is stepped. A NEW track
  /// (a primary, a product) leaves `key` 0 and the engine derives it: from the run's seed and
  /// `serial` for a primary, from the parent's key, step and child index for a product. A track
  /// that is only passing through keeps both.
  std::uint64_t key = 0;
  std::uint64_t parent_key = 0;
  std::uint32_t step = 0;
  /// For a new track in a `BranchResult`: its index among the children of its parent's step. In a
  /// `Request`'s projectile: how many children the step that filed it has made already, so that the
  /// products are numbered after them.
  std::uint32_t child = 0;
  /// A primary's place in the run, unique in the run: the caller numbers them.
  std::uint64_t serial = 0;
  /// The caller's own mark (the index of its record of the track it handed over). The engine keeps its LOW
  /// 32 BITS, unread, and everything it makes of the track, in any generation, carries the same mark
  /// with `kBornInEngine` set in `flags`; so does every product of a reaction a consumer served, whether
  /// the consumer set them or not. A track given back with a branch keeps what the caller wrote.
  /// `parent_user` is not used.
  std::uint64_t user = 0, parent_user = 0;
  /// Index of the volume in the standalone engine's flat scene, or -1 for "find it from the position".
  std::int32_t volume = -1;
  /// The hybrid's geometry names a touchable by one 64-bit path number (0: unknown, find it from `pos`)
  /// and keeps 8 bytes of navigation state between steps: the daughter just left, whether the track is
  /// leaving, the zero-step count. The scheduler carries both unread; the navigator owns their bits.
  std::uint64_t volume_path = 0;
  std::uint64_t nav_state = 0;
  /// The process state that must cross with a track taken between two of its steps (multiple
  /// scattering's frozen step limits, the neutron general process's interaction length, whether
  /// the next step starts on a boundary). A new track leaves `has_state` false.
  bool has_state = false;
  double msc_tlimit = 0, msc_tlimitmin = 0;
  double neutron_lengths_left = -1, previous_step = 0;
  std::uint32_t flags = 0;
  /// The energies (MeV) at which up to four of the track's processes last computed their cross section, in
  /// the engine's process order for its species. Geant4's integral approach
  /// (G4VEnergyLossProcess, G4HadronicProcess) samples the next step with that value and not with the
  /// present one, so it is part of the track's history and CANNOT BE RECOMPUTED: a charged hadron,
  /// ion or muon that crosses in mid-flight takes them along. Not positive: none yet.
  double process_energy[4] = {-1, -1, -1, -1};
  /// Set by the engine on a track it gives to the host as `kHostTrack`; ignored on the way in.
  HostReason to_host = HostReason::kNone;
};

/// The bit of `Track::flags` that says the engine (or a server for it) made this track, set at birth and
/// kept: with it a track handed over and its descendants can be told apart by their mark.
inline constexpr std::uint32_t kBornInEngine = 1u << 4;

/// The queues, one for each kind of work. A request sits in exactly one.
enum class Work : int {
  kBinary = 0,
  kLightIon,
  kBertini,
  kFtfp,
  kAtRest,
  kPhotoNuclear,
  kLeptoNuclear,
  /// A track the device will not step on: it entered a volume left to the host, or its species or
  /// energy has no kernel there. Taken as a branch of one (`take_branch`), not as a request.
  kHostTrack,
  kNumWork
};
inline constexpr int kNumWork = static_cast<int>(Work::kNumWork);
inline const char* name_of(Work w) {
  static const char* const kName[kNumWork] = {"Binary",   "light-ion",      "Bertini",
                                              "FTFP",     "at-rest",        "photo-nuclear",
                                              "lepto-nuclear", "host track"};
  return kName[static_cast<int>(w)];
}
inline constexpr std::uint32_t bit(Work w) { return 1u << static_cast<int>(w); }
inline constexpr std::uint32_t kAllReactions =
    bit(Work::kBinary) | bit(Work::kLightIon) | bit(Work::kBertini) | bit(Work::kFtfp)
    | bit(Work::kAtRest) | bit(Work::kPhotoNuclear) | bit(Work::kLeptoNuclear);

/// Who may serve a queue. `kShared` splits by measured speed and load, so two runs agree
/// statistically; the other two do not depend on timing at all and are the modes a comparison of
/// the two sides is made with.
enum class Side : int { kShared = 0, kDeviceOnly, kHostOnly };

/// One reaction waiting to be run. The step that led to it is finished and its own deposit booked.
struct Request {
  std::uint64_t id = 0;       ///< hand it back in `Products`
  Work work = Work::kNumWork;
  EventSlot event = kNoEvent;
  std::uint64_t event_user = 0;
  Track projectile;           ///< at the interaction point; `ekin` is 0 for a capture at rest
  std::int32_t process = 0;   ///< the engine's ProcessId of the chosen process
  std::int32_t material = -1; ///< index in the engine's material table
  /// The target nucleus if the step already drew it, else 0 and the server draws it.
  std::int32_t target_z = 0, target_a = 0;
  /// The cross section per volume (1/mm) the step was limited with, for a server whose process
  /// tests it again at the end-of-step energy (G4HadronicProcess's integral approach), or 0.
  double sigma_at_step_start = 0;
  /// True when the table is jammed and this one request is what will free it: serve it first.
  bool urgent = false;
  /// Kinetic energy (MeV) at the START of the step that filed it, before the continuous loss: what the
  /// engine's own server reads beside `projectile.ekin`.
  double ekin_pre = 0;
};

/// How a request ended.
enum class Outcome : int {
  kReacted = 0,   ///< the projectile is replaced by `n` products and, if `survives`, itself
  kNoReaction,    ///< the process declined (the integral approach's rejection); nothing changed
  /// The server cannot run it and no other may (C3). The run ends with `Stop::kReactionFailed` naming
  /// the reaction. `Config::refuse_failed_reactions` books it instead and drops it: see there.
  kFailed
};

/// The answer to one request. `products` is the caller's array; `event` of each is ignored (they are
/// the request's), and a product whose `key` is 0 is given the key of its index.
struct Products {
  std::uint64_t id = 0;
  Outcome outcome = Outcome::kReacted;
  bool survives = false;
  Track projectile;            ///< the survivor, read only when `survives`
  const Track* products = nullptr;
  int n = 0;                   ///< any number up to `kMaxProducts`; beyond it is a named stop
  double local_deposit = 0;    ///< MeV left at the interaction point, scored by the engine
  double non_ionizing = 0;
  const char* why = nullptr;   ///< for `kFailed`: the reason to print
};
inline constexpr int kMaxProducts = 65536;

/// A deposit, one per step that left energy in a scored volume.
struct Hit {
  EventSlot event = kNoEvent;
  std::int32_t volume = -1;    ///< the standalone scene's index
  std::uint64_t volume_path = 0;  ///< the touchable, as `Track::volume_path`: where the step began
  std::int64_t cell = -1;      ///< the voxel cell of a voxel volume, else -1
  std::int32_t pdg = 0;
  double edep = 0, non_ionizing = 0;
  double pos_pre[3] = {0, 0, 0}, pos_post[3] = {0, 0, 0};
  double length = 0, ekin_pre = 0, global_time = 0, weight = 1;
  std::uint64_t track_user = 0;
};

/// A branch: a few tracks of one event taken out of the table with everything that will come of them,
/// to be followed to their end by the caller - to clear a jam, or to finish an event's last tracks.
struct Branch {
  std::uint64_t id = 0;
  EventSlot event = kNoEvent;
  std::uint64_t event_user = 0;
  int n = 0;                   ///< tracks written to the caller's array
  /// True: the device has no step for these tracks where they are (`Work::kHostTrack`); returned unstepped
  /// they would only come back. False: ordinary tracks, which may be returned at any point.
  bool host_only = false;
};

/// What came of a branch, whenever it is known: the event's count holds for a branch until its last
/// result, so the answer may come after any time and after other events have come and gone.
///
/// `back` is any tracks at all: those taken, unfinished and with their state (`Track::has_state`), and new
/// ones made on the way. THERE MAY BE MORE OF THEM THAN WERE TAKEN - a track stepped by Geant4 through a
/// volume the device leaves alone hands back itself and every secondary it made there. A new one leaves
/// `key` 0 and sets `parent_key`, `step` (the parent's step it was born in) and `child` (its place among that
/// step's children), from which its key is derived. None at all is the answer of a branch that
/// ended on the host.
struct BranchResult {
  std::uint64_t id = 0;
  const Track* back = nullptr;
  int n_back = 0;
  const Hit* hits = nullptr;
  int n_hits = 0;
  /// False: more of this branch follows in another call with the same `id`.
  bool last = true;
};

/// Why a track left the engine without ending in it.
enum class Left : int { kWorldBoundary = 0, kHostVolume, kNumLeft };

struct EventDone {
  EventSlot event = kNoEvent;
  std::uint64_t event_user = 0;
  double carried_away = 0;     ///< MeV in neutrinos, which are booked and not stepped
};

// ---------------------------------------------------------------- answers

enum class Answer : int {
  kOk = 0,
  kNoRoomNow,     ///< come back; `wait` says when
  kNothing,       ///< no work of the kinds asked for
  kRefused,       ///< this can never be done; the reason is the call's `why`
  kFinished,      ///< `finish` was called, or the run has stopped (`stop_reason`)
};

/// What `wait` may return. Hits first, then work, then room, then the event: the order in which a
/// caller should act on them, because each is what the later ones may be waiting for. When the run has stopped it is
/// kFinished whatever else is there: nothing is handed out or taken in after a stop.
enum class Ready : int { kHits = 0, kWork, kRoom, kEvent, kFinished, kTimeout };

/// The stops that remain, each with the track that caused it (`StopReport`). A run ends with one of
/// these or completes; it is never cut short with a dose printed.
enum class Stop : int {
  kNone = 0,
  /// More unfinished siblings along one ancestry than the reserve has seats.
  kReserveExceeded,
  /// One reaction with more than `kMaxProducts` products.
  kTooManyProducts,
  /// One step with more children than the redo launch can be granted.
  kStepTooWide,
  /// A server returned `Outcome::kFailed`, or detached while holding a request.
  kReactionFailed,
  /// The device or an invariant of the table failed (seats free + occupied != total).
  kInternal,
  /// Answers of the consumers waiting for the table hold more tracks, or branches gave more hits, than
  /// the service's fixed share of host memory. No answer is ever refused with "no room" (C4), so a
  /// caller that floods it is stopped by name instead of filling the machine.
  kHostFull,
  kNumStop
};

struct StopReport {
  Stop stop = Stop::kNone;
  Track track;                 ///< the track to blame, when there is one
  std::uint64_t event_user = 0;
  char text[256] = {0};
  bool card_dead = false;      ///< nothing may be launched or freed any more, and the process must end by `std::_Exit` (seats::Fatal)
};

// ---------------------------------------------------------------- the run's books

/// Printed at the end of a run and returned by `finish`. Counts, not estimates.
struct Ledger {
  std::uint64_t events_opened = 0, events_closed = 0;
  // EVERY TRACK IS COUNTED IN ONCE AND OUT ONCE.
  //   in:  `submitted` or `born`. A secondary the engine cannot step, and a neutrino it only books,
  //        ARE born - the physics made them - and go straight out again under their own line.
  //   out: `ended`, `left`, `branched`, `carried`, `refused_at_birth`, `abandoned`, or a queue's `failed`.
  // A track that only changes state is in neither. A PROJECTILE THAT SURVIVES its reaction is the same
  // track going on: not born, not ended; only its products are born. A `kNoReaction` answer is
  // counted in its queue's `by_host` (or `by_device`) and `no_reaction` and touches no track line. A
  // projectile that does not survive is `ended`. A track refused by `submit` never came in and is
  // outside the sum, in `refused_at_submit`.
  std::uint64_t submitted = 0;          ///< tracks taken by `submit`
  std::uint64_t born = 0;               ///< children of steps, products, tracks back from a branch
  std::uint64_t ended = 0;              ///< tracks that ended in the table, those that left the world among them
  std::uint64_t left[static_cast<int>(Left::kNumLeft)] = {};
  std::uint64_t branched = 0;           ///< tracks handed out in branches
  std::uint64_t carried = 0;            ///< neutrinos: energy booked as leaving, never stepped
  std::uint64_t refused_at_birth = 0;   ///< born of a species or level the engine cannot step
  std::uint64_t refused_at_submit = 0;  ///< never taken: the caller kept them
  double refused_at_birth_mev = 0;
  /// Tracks that went on and on without losing energy or getting anywhere, ended where they were (docs/RISK.md V1032).
  std::uint64_t abandoned = 0;
  double abandoned_mev = 0;             ///< their kinetic energy, which is in no score
  std::uint64_t to_host[kNumHostReasons] = {};  ///< of `branched`, those the device had no step for, by reason
  std::uint64_t steps = 0;
  std::uint64_t launches = 0, narrow_launches = 0;  ///< narrow: limited by free seats
  std::uint64_t wide_steps = 0;         ///< steps redone because they made more children than granted
  std::uint64_t captains = 0, captain_steps = 0;
  std::uint64_t seats = 0, reserve = 0, peak_seats = 0, peak_reserve = 0;
  std::uint64_t no_room_answers = 0;
  struct Queue {
    std::uint64_t filed = 0, by_device = 0, by_host = 0, no_reaction = 0, failed = 0;
    std::uint64_t products = 0;
    std::uint64_t redone = 0;           ///< device reactions run again with more room
    std::uint64_t deepest = 0;
    double failed_mev = 0;              ///< kinetic energy of the failed ones' projectiles
    double device_seconds = 0, host_seconds = 0, waited_seconds = 0;
  } queue[kNumWork];

  /// C7: every track is accounted for once.
  bool closes() const {
    std::uint64_t out = ended + branched + carried + refused_at_birth + abandoned;
    for (std::uint64_t n : left) { out += n; }
    bool ok = events_opened == events_closed;
    for (const Queue& q : queue) {
      out += q.failed;
      ok = ok && (q.filed == q.by_device + q.by_host);
    }
    return ok && submitted + born == out;
  }
};

// ---------------------------------------------------------------- set-up

enum class Scoring : int {
  kSums = 0,   ///< one sum per scorer and event, read with `scores`
  kHits        ///< every deposit, read with `drain_hits`
};

/// One sum of an event: `row` is its place in what `Service::scores` gives.
struct RowSum {
  std::uint64_t row = 0;
  double mev = 0;
};

struct Config {
  /// Events that may be open at once: one row of scores and one live count each. The hybrid sets it to
  /// its worker threads; the standalone engine to what its score memory allows.
  int open_events = 0;
  Scoring scoring = Scoring::kSums;
  /// `scores` gives a second number for each scorer, after all the first ones: the non-ionizing part of its
  /// deposit (G4Step::GetNonIonizingEnergyDeposit). Takes twice the score rows, so half the open events.
  bool sum_non_ionizing = false;
  /// Over 0: the sums of the open events are kept in a table by event and row with about so many places on the card, for a caller
  /// with too many rows to give every open event all of them (the voxels of a phantom). `score_rows` hands them out. Its
  /// memory comes out of the seats'. An engine built without the tree geometry refuses it.
  std::uint64_t event_table = 0;
  /// Device bytes for the seats, 0 for "what the card has free, less what the run needs besides".
  /// `seat_fraction` scales the result and exists for tests: a run at 0.01 must give the same doses.
  std::size_t seat_bytes = 0;
  double seat_fraction = 1.0;
  Side side[kNumWork] = {};
  /// Steps from which a track is looked at now and then, whether it still gets anywhere (`Loop::end_stuck_tracks`). Per track, never
  /// per run: a history ends when it ends.
  std::uint32_t stuck_steps = 10000;
  /// Goes on without a reaction its server failed (`Outcome::kFailed`), losing it with its energy.
  /// THAT IS A DROP CHOSEN BY HOW THE REACTION TURNED OUT, which biases what is left, so it is off, no
  /// test or proof of this project may turn it on, and `ledger_text` says at the end of every run that
  /// had it on how many were lost and how much energy went with them, zero included.
  bool refuse_failed_reactions = false;
  std::uint64_t seed = 0;
  /// A caller with a geometry of its own: its name for each volume of the engine's scene (`Track::volume_path`),
  /// and which of them the device leaves alone, not 0: a track that gets into one becomes a `kHostTrack`.
  /// Either may be null. Read while the service is made and not kept.
  const std::uint64_t* volume_paths = nullptr;
  const unsigned char* host_volumes = nullptr;
  int n_volumes = 0;
  /// Species that are the host's above a kinetic energy: at birth, so that no step is taken here with a process
  /// missing. As above, read while the service is made.
  struct HostAbove {
    std::int32_t pdg = 0;
    double ekin = 0;
  };
  const HostAbove* host_above = nullptr;
  int n_host_above = 0;
  /// The run's number (G4Run::GetRunID). A caller that keeps its seed and counts its events from 0 in every run would
  /// otherwise see the same showers again; one that draws a new seed for each run may leave it.
  std::uint32_t run = 0;
};

/// The ledger as text, for the end of a run. Zero lines are left out, except the one `config` asked for
/// by letting failed reactions be dropped.
inline std::string ledger_text(const Ledger& l, const Config& config) {
  std::string out;
  char line[512];
  const auto put = [&](const char* format, auto... a) {
    std::snprintf(line, sizeof line, format, a...);
    out += line;
  };
  const auto u = [](std::uint64_t n) { return static_cast<unsigned long long>(n); };
  put("ledger: %s\n", l.closes() ? "closes" : "*** DOES NOT CLOSE ***");
  put("  events %llu opened, %llu closed\n", u(l.events_opened), u(l.events_closed));
  put("  tracks in: %llu submitted + %llu born\n", u(l.submitted), u(l.born));
  put("  tracks out: %llu ended (or left the world), %llu at the world's edge, %llu left for the host, "
      "%llu in branches, %llu neutrinos booked, %llu refused at birth (%.6g MeV)\n",
      u(l.ended), u(l.left[0]), u(l.left[1]), u(l.branched), u(l.carried),
      u(l.refused_at_birth), l.refused_at_birth_mev);
  const auto h = [&](HostReason r) { return u(l.to_host[static_cast<int>(r)]); };
  if (h(HostReason::kVolume) + h(HostReason::kEnergy) + h(HostReason::kNavigator) > 0) {
    put("  given to the host: %llu in its volumes, %llu above the energy its species may have here, %llu by the "
        "navigator\n", h(HostReason::kVolume), h(HostReason::kEnergy), h(HostReason::kNavigator));
  }
  if (l.abandoned > 0) {
    put("  *** %llu tracks ABANDONED, %.6g MeV that no dose has: they went on without losing energy or getting anywhere (docs/RISK.md V1032)\n",
        u(l.abandoned), l.abandoned_mev);
  }
  if (l.refused_at_submit > 0) {
    put("  %llu tracks refused by submit and left with the caller\n",
        u(l.refused_at_submit));
  }
  put("  %llu steps in %llu launches (%llu narrowed by free seats), %llu wide steps "
      "redone, %llu captains with %llu steps\n",
      u(l.steps), u(l.launches), u(l.narrow_launches), u(l.wide_steps), u(l.captains),
      u(l.captain_steps));
  put("  seats: %llu of %llu used at most, reserve %llu of %llu\n",
      u(l.peak_seats), u(l.seats), u(l.peak_reserve), u(l.reserve));
  std::uint64_t failed = 0;
  double failed_mev = 0;
  for (int w = 0; w < kNumWork; ++w) {
    const Ledger::Queue& q = l.queue[w];
    failed += q.failed;
    failed_mev += q.failed_mev;
    if (q.filed == 0) { continue; }
    put("  %-13s %llu filed = %llu device + %llu host; %llu no reaction, "
        "%llu products, %llu redone, deepest %llu\n",
        name_of(static_cast<Work>(w)), u(q.filed), u(q.by_device), u(q.by_host), u(q.no_reaction), u(q.products),
        u(q.redone), u(q.deepest));
  }
  if (config.refuse_failed_reactions || failed > 0) {
    put("  *** REACTIONS DROPPED BECAUSE THEIR SERVER FAILED: %llu, with %.6g MeV of "
        "projectiles. A drop chosen by the outcome biases the rest. ***\n",
        u(failed), failed_mev);
  }
  return out;
}

/// Which of the waiting requests a consumer prefers UNTIL BOTH SIDES HAVE BEEN MEASURED. From then on the
/// shared kinds trade places by the device's time for one over a thread's, the dearest for the device
/// first (`rank_kinds`, host/seat_rules.hh); a kind that is not shared is never measured on both sides, so a
/// comparison run keeps this order throughout.
struct Order {
  Work first_to_last[kNumWork] = {Work::kLightIon, Work::kBertini, Work::kFtfp, Work::kAtRest,
                                  Work::kPhotoNuclear, Work::kLeptoNuclear, Work::kBinary,
                                  Work::kHostTrack};
};

/// What a consumer is waiting for; anything not asked for is not reported, but for the host tracks of the
/// thread's own events (C2).
///
/// WHAT IS REPORTED CAN BE HAD: after `kWork` a `take` of `work` or a `take_branch` of `event` finds
/// something, unless another consumer was quicker. So with an `event` named, `kHostTrack` is reported for a
/// track of THAT event only, because only that event's thread would take it; reporting another
/// event's would have the caller ask, be told `kNothing`, and spin. With `event` kNoEvent any event's
/// host track is reported. Reactions are never narrowed by `event`: any thread may run any of them,
/// and must (C2).
struct WaitFor {
  std::uint32_t work = 0;      ///< a mask of `bit(Work)`
  /// Room for a submission to `event`; with `event` kNoEvent, a free
  /// slot for `open_event`.
  bool room = false;
  EventSlot event = kNoEvent;  ///< this event's completion (and, with `kHits`, its hits)
  double seconds = 0.1;        ///< never longer than this
  /// With `event` kNoEvent: any event's completion and any event's hits, for a thread that looks after all
  /// of them. Otherwise kNoEvent asks for no event at all, and none is reported.
  bool any_event = false;
};

using Consumer = int;

// ---------------------------------------------------------------- the service

class Service {
 public:
  virtual ~Service() = default;

  // ---- events and tracks

  /// Opens an event with a hold on it. `kNoRoomNow` when `open_events` are open.
  /// `event_user` is the event's number in the run: with the run's seed it names the event's random numbers, whatever slot
  /// it gets. Below 2^32; a larger one stops the run by name.
  virtual Answer open_event(std::uint64_t event_user, EventSlot* out) = 0;

  /// Takes the first `*taken` of `n` tracks, in order. `kOk` when all of them, `kNoRoomNow` when fewer
  /// (possibly none), `kRefused` when `t[*taken]` can never be taken: `*why` names the reason and
  /// the caller goes on with the next one or keeps that track itself. Blocks for nothing but a
  /// short copy.
  virtual Answer submit(EventSlot event, const Track* t, int n, int* taken,
                        const char** why) = 0;

  /// The event will receive no more submissions: its hold is let go. Its tracks still in the table
  /// go on; `Ready::kEvent` follows when the last of them has ended.
  virtual void no_more_tracks(EventSlot event) = 0;

  /// The next completed event, any (`event == kNoEvent`) or the one named. `kNothing` if there is none.
  virtual Answer event_done(EventSlot event, EventDone* out) = 0;

  /// One sum per scorer of a COMPLETED event, in the scene's scorer order (two with `sum_non_ionizing`). MeV.
  virtual Answer scores(EventSlot event, double* out, int n) = 0;
  /// The same sums, those that are not 0 alone and in no order. With `Config::event_table` this is the call to use: `scores` then
  /// answers `kRefused` where the event has a sum in a row that `n` does not reach.
  virtual Answer score_rows(EventSlot event, std::vector<RowSum>* out) = 0;

  /// Moves up to `max` hits of `event` (`kNoEvent`: of any) to `out`. A completed event may be closed
  /// only when this has said `kNothing` for it.
  virtual Answer drain_hits(EventSlot event, Hit* out, int max, int* got) = 0;

  /// Gives the slot back. The event must be completed and, with `kHits`, drained.
  virtual void close_event(EventSlot event) = 0;

  // ---- the second consumer

  /// A thread that will take requests of the kinds in `work`. The engine divides the shared queues by
  /// how many are attached and how fast they have been, so attach threads that really serve.
  virtual Consumer attach(std::uint32_t work, const Order& order) = 0;
  /// Holding nothing. A consumer that detaches holding a request stops the run by name (C3).
  virtual void detach(Consumer c) = 0;

  /// Takes up to `max` requests, fixing their side for good. Never blocks. An `urgent` request comes
  /// first whatever the order. Ask for few: what one consumer holds no other can start.
  virtual Answer take(Consumer c, Request* out, int max, int* got) = 0;

  /// Returns one answer. Never "no room" (C4). Several answers may be returned in any order.
  virtual Answer give(Consumer c, const Products& p) = 0;

  // ---- branches

  /// Takes tracks out of the table, up to `max`, all of one event: `event`, or with kNoEvent one of the
  /// engine's choice. With `last_only` false they are tracks the device will not step (`kHostTrack`) and
  /// nothing else. With `last_only` true and an `event` named they may also be ordinary ones, and then
  /// they are ALL that is left of the event, no more than `max`: a few long-lived tracks that a processor
  /// ends sooner. `kNothing` when there are none NOW; the request to look is kept, and `wait` with
  /// kHostTrack and the event reports `kWork` once there are. What was asked for so and is not fetched
  /// goes on in the table after a while. The event's count keeps holding for them until `give_branch`.
  virtual Answer take_branch(Consumer c, EventSlot event, bool last_only, Track* out, int max,
                             Branch* b) = 0;
  /// Returns a branch, or with `last` false a part of it: up to `kMaxProducts` tracks in one call, any
  /// number of calls. NEVER "no room", however full the table is: the tracks are in the host's memory
  /// either way, they are seated as seats come free and before anything new is admitted, and a caller
  /// made to hold on to them could be holding the ones that would free the seats (a test run hung so).
  /// The event cannot complete before the part marked `last` has been given and its tracks have ended.
  virtual Answer give_branch(Consumer c, const BranchResult& r) = 0;

  // ---- waiting

  /// Returns as soon as something asked for is ready, in `Ready`'s order, without spinning. This is the
  /// only call that sleeps.
  virtual Ready wait(Consumer c, const WaitFor& what) = 0;

  // ---- the run

  /// The caller knows how many events the run has (0: it does not). Only speed depends on it: at the
  /// end the engine stops holding work back for events that will not come.
  virtual void announce_events(std::uint64_t total) = 0;

  /// Ends the run: every event must be closed. Fills the ledger. After it every call says `kFinished`.
  virtual Answer finish(Ledger* out) = 0;

  /// The reason, once any call has said `kFinished` before `finish`.
  virtual StopReport stop_reason() const = 0;
};

}  // namespace g4gpu::seats
