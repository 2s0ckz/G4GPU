// The scheduler's decisions, as plain functions of counts: how many steps, admissions, products and
// reactions one BEAT may start. No CUDA, no Geant4, no state: host/seat_loop.hh calls them once a beat
// and tests/test_seats.cu runs them on trees of tracks (docs/RISK.md V1001).
//
// The one thing they share: NOTHING IS STARTED WITHOUT ROOM FOR THE MOST IT CAN PUBLISH. Room is seats,
// queue places and hit places, all counted by one thread before the launch, so no kernel can overflow
// anything and none needs to handle it.
#pragma once
#include <algorithm>
#include <cstdint>

#include "host/seats.hh"

namespace g4gpu::seats {

/// The table that takes an event's deposits in place of the score rows (P63's `EmitterBooks::by_event`), or null; null as well while the
/// books have no such field. The host side of the seats adds, reads and empties the rows themselves and knows no table yet, so a
/// deposit of its own would be lost in them without a word: the seats refuse the two together (SeatEngine::refused).
template <typename Books>
auto event_table_of(const Books& b, int) -> decltype(static_cast<const void*>(b.by_event)) {
  return b.by_event;
}
template <typename Books>
const void* event_table_of(const Books&, long) {
  return nullptr;
}

/// The generator's key of a primary: from all 64 bits of its serial. The hybrid's serials are
/// (event << 24) | track, so their low 32 bits hold 8 bits of the event number and no more: a key made of
/// those alone repeats every shower after 256 events, and the error printed is then far too small. The high half is
/// mixed by murmur3's fmix32, which is one to one and leaves 0 at 0: serials below 2^32 keep their old keys.
/// 32 bits remain, so of N primaries about N^2 / 2^33 pairs share a key.
inline std::uint32_t primary_key(std::uint32_t seed, std::uint64_t serial) {
  std::uint32_t h = static_cast<std::uint32_t>(serial >> 32);
  h ^= h >> 16;
  h *= 0x85ebca6bu;
  h ^= h >> 13;
  h *= 0xc2b2ae35u;
  h ^= h >> 16;
  return seed ^ static_cast<std::uint32_t>(serial) ^ h;
}

using ll = long long;

/// The stepping kernels' dispatch index, `kNumTrackSpecies` in core/track_buffer.cuh; the engine asserts
/// that they agree. Named here because this header includes nothing of the engine's.
inline constexpr int kStepSpecies = 20;
/// Energy bands: the binary exponent of the kinetic energy from 1 keV up, the sort's own bins.
inline constexpr int kEnergyBands = 32;

/// THE TEST'S SWITCHES. Every rule the argument for "it always finishes" rests on can be taken away by a
/// test, which must then fail. All true everywhere else.
struct Rules {
  bool captain = true;             ///< one track may use the reserve when nothing else fits
  bool captain_own_buffer = true;  ///< its reaction has its own queue place and product buffer
  bool lowest_energy_first = true;    ///< above half full
  bool count_held_to_last_portion = true;  ///< a reaction seated in parts counts until the last
  bool queue_room = true;          ///< a step that may file a reaction needs a free queue place
  bool hit_room = true;            ///< a step that may score needs a free hit place
  bool adds_room = true;           ///< and room for its deposits, where the sums are a table by event
  bool hits_before_done = true;    ///< an event is not complete while its hits are on the device
  bool recall_on_detach = true;    ///< requests nobody is left to take go back to the device
  bool wait_names_the_event = true;  ///< a wait on an event reports only its own host tracks
  bool branch_holds_event = true;  ///< an event's count holds for a branch until its last part
  bool wait_tells_the_owner = true;  ///< of its events' host tracks, whatever it waits for
  bool host_bounded = true;        ///< answers waiting for the table have a limit, and a stop past it
  bool captain_wanted_moves = true;  ///< a beat that asks for a captain is followed by the one that elects it
  bool nobody_to_elect_sleeps = true;  ///< but not when the last look found no track that could be one
  bool early_sums = true;          ///< the sums of an event are fetched whenever nothing of it is left on the card
  bool early_only_without_tracks = true;  ///< and only a branch that brings none back ends such an event at once
  bool early_ends_with_a_return = true;   ///< tracks that come back make what was fetched a part of the sums
  bool early_sums_add = true;             ///< to which the rest is added
  bool stop_comes_first = true;    ///< `wait` reports a stop before work nobody may take any more
  bool first_round_is_not_a_price = true;  ///< what the first round of a kind costs is the driver's loading too
};

struct Tuning {
  /// Seats granted to a step of each species: the most children it can publish without being redone.
  int grant[kStepSpecies] = {};
  /// Steps one launch may hold.
  ll launch_cap = 1 << 20;
  /// New primaries are let in while fewer tracks than this are ready to step.
  ll ready_target = 1 << 20;
  ll admit_first = 20000;          ///< then at most doubled each beat
  ll working_set = 1ll << 40;      ///< see `comfortable`
  /// A launch below this was narrowed badly enough to look for a captain.
  ll thin = 1024;
  /// Requests posted ahead for each thread that serves them.
  int posted_per_consumer = 2;
  /// Beats a filed reaction may wait for company before the device starts it (docs/RISK.md V294).
  int react_age = 256;
  /// More tracks than one device reaction can publish: `had::kInteractionSecondaryCap` is 856, and the
  /// projectile. A reaction starts only with this much room left in the staging buffer.
  static constexpr int kDeviceProducts = 1024;  ///< host/interaction_pool_build.cuh holds it against the models' cap
  int max_device_products = kDeviceProducts;
  /// Beats between two looks at the tracks with very many steps. A look is one launch over the table.
  long long watch_beats = 4096;
  Tuning() {
    for (int& g : grant) { g = 3; }
  }
};

/// How the card's free memory is divided before the seats are made: the reactions' needs first, the tracks take the rest.
struct MemoryPlan {
  int slots = 0;          ///< interaction slots counted on
  std::size_t stack = 0;  ///< kept for the raise of the device stack
  std::size_t rest = 0;   ///< for the tracks and what grows with them
  bool no_room = false;   ///< a nuclear reaction would find no memory: the raise is not kept, so that a beam that makes none runs
};
/// `raise`: what the raise will take, which is 0 where the device's stack limit already covers the kernels. That is no lack of room:
/// read as one, it announced on an empty Titan V that no reaction was possible, before 34,955 of them (docs/RISK.md V1022).
/// `beside_usual`, `beside_least`: all else a reaction needs beside the tracks, with that many slots.
inline MemoryPlan plan_memory(std::size_t free, std::size_t raise, int usual, std::size_t beside_usual, int least,
                              std::size_t beside_least) {
  constexpr std::size_t kTracks = std::size_t(256) << 20;  // a million seats; with less than that, fewer slots come first
  const auto left = [&](std::size_t beside) { return free > beside ? free - beside : std::size_t(0); };
  MemoryPlan p;
  const bool few = left(raise + beside_usual) < kTracks;
  const std::size_t beside = few ? beside_least : beside_usual;
  p.slots = few ? least : usual;
  p.no_room = left(raise + beside) < kTracks;
  p.stack = p.no_room ? 0 : raise;
  p.rest = left(p.stack + beside);
  return p;
}

/// How many tracks the two-copy loop keeps in flight (docs/RISK.md V1023). It steps a track only where the pool has room for the most
/// secondaries the step can make, `places` of them; every other live track is counted, sorted and copied to the next buffer untouched. So with
/// more in flight than can all step, the rest is only carried along: a million neutrons were, 8.7 times for each step they made.
/// `places` is the mean over the primaries, so that one hadron among many photons does not set the limit for all; `held` reactions
/// waiting for their drain keep their room, of which they get half at most. Where at least half of a batch can step at once (photons, electrons)
/// nothing is limited.
inline int tracks_in_flight(ll capacity, int batch, double places, ll held) {
  const double kept = std::min(static_cast<double>(held) * places, static_cast<double>(capacity) / 2);
  const double all_step = (static_cast<double>(capacity) - kept) / (places + 1);
  if (all_step >= batch / 2) { return batch; }
  return std::max(static_cast<int>(all_step), std::min(batch, 1024));
}

/// What a scan of the ordinary seats found.
struct WideItem {
  int seat = -1;
  int species = 0;
  int band = 0;
  int need = 0;  ///< the children its last attempt counted
};
inline constexpr int kWideList = 256;
struct Census {
  ll ready[kStepSpecies][kEnergyBands];  ///< waiting to step, without the captain's and the wide ones
  ll free = 0;                           ///< ordinary seats with nothing in them
  ll used = 0;
  int n_wide = 0;                        ///< of `wide_total`, those listed; the rest come next beat
  ll wide_total = 0;
  WideItem wide[kWideList];
  void clear() {
    for (auto& s : ready) { std::fill(s, s + kEnergyBands, 0); }
    free = used = wide_total = 0;
    n_wide = 0;
  }
  ll total_ready() const {
    ll n = 0;
    for (const auto& s : ready) {
      for (ll v : s) { n += v; }
    }
    return n;
  }
};

/// Room besides seats that a step may use one place of. `uses[k]` is a mask of species. kRoomAdds counts STEPS whose deposits
/// surely find a place (host/event_scores.cuh): all launches of a beat are in flight together, so they share one count. The table
/// keeps the captain's step out of it, and answers a census with room for one step at least, so nobody ever waits for it.
enum RoomKind : int { kRoomReactions = 0, kRoomEmExtra, kRoomHostTracks, kRoomHits, kRoomAdds, kNumRooms };
struct StepRoom {
  ll free[kNumRooms] = {};
  std::uint32_t uses[kNumRooms] = {};
  /// The lowest energy band of a species in which it can use the room at all: below its threshold a photon
  /// files no reaction, and most of a shower is below it.
  int from_band[kNumRooms][kStepSpecies] = {};
  bool takes(int k, int species, int band) const {
    return ((uses[k] >> species) & 1u) != 0 && band >= from_band[k][species];
  }
};

/// The population the plan works towards: half the table, or `working_set` where the table is larger. A track
/// more in the table is a track more that every beat passes over, and past a few full launches it buys nothing.
inline ll comfortable(ll seats_total, const Tuning& t) { return std::min(seats_total / 2, t.working_set); }

struct StepPlan {
  ll take[kStepSpecies][kEnergyBands];
  ll n = 0;            ///< steps
  ll grants = 0;       ///< seats granted to them
  bool all = true;     ///< everything ready steps, so the order inside a species is free
  bool low_first = false;
  bool short_of_seats = false;  ///< something was left because no seats were free for it
};

/// WHICH TRACKS STEP. All of them if they fit. Otherwise the highest energies first while the table is
/// less than half full - they have the longest way to go and more to give the card - and THE LOWEST FIRST
/// above that: a low-energy track ends within a few steps and few children, so working from
/// below empties the table, where working from above fills it (the model reached one step a beat).
inline StepPlan plan_steps(const Census& c, ll seats_free, ll seats_total, const StepRoom& room,
                           const Tuning& t, const Rules& rules) {
  StepPlan p;
  for (auto& s : p.take) { std::fill(s, s + kEnergyBands, 0); }
  p.low_first = rules.lowest_energy_first && c.used > comfortable(seats_total, t);
  ll left[kNumRooms];
  for (int k = 0; k < kNumRooms; ++k) { left[k] = room.free[k]; }
  ll cap = t.launch_cap;
  for (int i = 0; i < kEnergyBands; ++i) {
    const int b = p.low_first ? i : kEnergyBands - 1 - i;
    for (int sp = 0; sp < kStepSpecies; ++sp) {
      const ll want = c.ready[sp][b];
      if (want <= 0) { continue; }
      const ll g = t.grant[sp];
      const ll by_seats = (g > 0) ? seats_free / g : want;
      ll n = std::min(want, cap);
      if (by_seats < n) {
        n = by_seats;
        p.short_of_seats = true;
      }
      for (int k = 0; k < kNumRooms; ++k) {
        if (room.takes(k, sp, b)) { n = std::min(n, left[k]); }
      }
      n = std::max<ll>(n, 0);
      if (n < want) { p.all = false; }
      for (int k = 0; k < kNumRooms; ++k) {
        if (room.takes(k, sp, b)) { left[k] -= n; }
      }
      p.take[sp][b] = n;
      p.n += n;
      p.grants += n * g;
      seats_free -= n * g;
      cap -= n;
    }
  }
  return p;
}

/// HOW MANY PRODUCTS ARE SEATED. All that wait, but not into the last eighth of the table while steps can
/// still go: a table filled to the brim with products leaves the steps nothing and runs at the
/// captain's pace. When no step can go, whatever fits.
inline ll plan_seating(ll waiting, ll seats_free, ll seats_total, bool steps_possible) {
  const ll keep = steps_possible ? seats_total / 8 : 0;
  return std::max<ll>(0, std::min(waiting, seats_free - keep));
}

/// HOW MANY PRIMARIES ENTER: while little is ready and the table is less than half full. The number starts
/// small and at most doubles, and nothing else: no estimate of tracks an event is kept, because
/// one giant shower would then hold back every event after it.
inline ll plan_admission(ll waiting, ll ready, const Census& c, ll seats_free, ll seats_total,
                         ll last_admitted, const Tuning& t) {
  const ll full = comfortable(seats_total, t);
  if (waiting <= 0 || ready >= t.ready_target || c.used >= full) { return 0; }
  const ll ramp = std::max(t.admit_first, 2 * last_admitted);
  return std::max<ll>(0, std::min({waiting, ramp, full - c.used, seats_free,
                                   t.ready_target - ready}));
}

/// Seconds of a device round = `fixed` + `each` n, fitted to the rounds so far with the old ones fading: one
/// round's time says nothing about which part is fixed, two of different size do (P61's, hybrid/src/board.cc).
struct RoundCost {
  double fixed = 0, each = 0;
  ll largest = 0;
  void add(ll n, double seconds) {
    if (n <= 0) { return; }
    largest = std::max(largest, n);
    const double x = static_cast<double>(n);
    w_ = 0.95 * w_ + 1;
    x_ = 0.95 * x_ + x;
    y_ = 0.95 * y_ + seconds;
    xx_ = 0.95 * xx_ + x * x;
    xy_ = 0.95 * xy_ + x * seconds;
    // Rounds of one size only: all of it is the round's, which is what a card does while there are threads to
    // spare. Taken as the cost of each instead, one narrow probe would keep the card out for good.
    each = 0;
    fixed = y_ / w_;
    const double det = w_ * xx_ - x_ * x_;
    if (det > 1e-3 * w_ * xx_) {
      each = std::max(0.0, (w_ * xy_ - x_ * y_) / det);
      fixed = (y_ - each * x_) / w_;
      if (fixed < 0) {
        each = y_ / x_;
        fixed = 0;
      }
    }
  }
  /// Seconds of one reaction in a round as large as the largest so far.
  double of_one() const { return largest > 0 ? each + fixed / static_cast<double>(largest) : 0; }

 private:
  double w_ = 0, x_ = 0, y_ = 0, xx_ = 0, xy_ = 0;
};

/// One queue as `split_reactions` sees it.
struct QueueState {
  ll waiting = 0;          ///< in the device's queue
  ll posted = 0;           ///< set out for the threads and not taken yet: theirs, but still to be done
  int servers = 0;         ///< threads that serve the kind
  ll first = 0;            ///< requests they are given before the device may try the kind
  bool shared = false;     ///< Side::kShared and served: the only ones split
  bool retry = false;      ///< long since the device's last round: worth a hundredth of the time to look again
  double host_one = 0;     ///< seconds of one on a thread, 0 while unknown
  RoundCost cost;
  ll width = 1;            ///< entries the device would like in one round
};

/// The device's order among shared queues before anything is measured; `rank_kinds` then makes its own.
inline constexpr int kNumReactions = kNumWork - 1;  ///< all but the host's tracks
inline constexpr Work kDeviceOrder[kNumReactions] = {
    Work::kBinary, Work::kLightIon, Work::kPhotoNuclear, Work::kLeptoNuclear,
    Work::kAtRest, Work::kBertini,  Work::kFtfp};

/// WHO DOES WHAT BEST. The threads prefer the kind with the largest device time per thread time, the device
/// the smallest: `ratio[k]`, averages over the kind's reactions of this run, 0 while either is
/// unmeasured. A fixed order cannot be right: Binary costs the card 21 to 170 us a reaction with the
/// beam (P61, docs/RISK.md V921). Only the measured kinds trade places, among the places they hold,
/// and two of them only when they differ by a quarter, so that the order does not flip every round.
/// A kind's average decides and nothing about the reaction itself (C3).
inline void rank_kinds(Work* order, int n, const double* ratio, bool dearest_first) {
  int at[kNumWork], m = 0;
  for (int i = 0; i < n; ++i) {
    if (order[i] != Work::kNumWork && ratio[static_cast<int>(order[i])] > 0) { at[m++] = i; }
  }
  for (int pass = 0; pass < m; ++pass) {
    for (int i = 0; i + 1 < m; ++i) {
      Work& a = order[at[i]];
      Work& b = order[at[i + 1]];
      const double ra = ratio[static_cast<int>(a)], rb = ratio[static_cast<int>(b)];
      if (dearest_first ? rb > 1.25 * ra : ra > 1.25 * rb) { std::swap(a, b); }
    }
  }
}

/// THE SPLIT OF THE SHARED QUEUES: `share[k]` reactions of kind k for the device now, such that both sides
/// finish what waits at the same time. The threads need R = the sum over the kinds they serve of N h / p (h
/// one reaction on a thread, p the threads); the device's rounds add up to D. Moving one reaction
/// over takes h / p from R and adds d to D, so, in the device's order, g = (R - D - a) / (h / p + d) with a
/// the round's fixed cost. A kind only the threads may run counts in R, so a queue full of Bertini
/// sends the Binary to the device. (P61 found this form; docs/RISK.md V1003.)
///
/// NOTHING, when the most the device could save is under a tenth of the wait, (h / p) / (h / p + d) < 0.1. A
/// round cannot be called back, so it can end after the threads have run dry, and P61 measured what that
/// costs where the device is forty times slower than ten threads: 13%, to save 2.
/// NO ROUND ON A GUESS: the first is a probe, a later one at most four times the largest so far.
/// WHILE TRACKS WAIT TO STEP a round is opened only if it is worth its fixed cost or fills the width.
/// `ahead[k]`: how many requests must be set out for the threads before the rounds start, since the loop can
/// hand out none while one runs: what they can do in one and a half times the rounds' length, over
/// all kinds and in proportion to what waits. Without it ten threads beside a fast device ran dry
/// in every round, and together took as long as the threads alone (tests/test_seats.cu).
inline constexpr ll kProbe = 4, kGrow = 4;
inline void split_reactions(const QueueState* q, const Work* device_order, bool stepping_waits, ll* share,
                            ll* ahead) {
  double host = 0, device = 0;
  bool enough = false;
  for (int k = 0; k < kNumWork; ++k) {
    share[k] = 0;
    const double n = static_cast<double>(q[k].waiting + q[k].posted);
    if (q[k].servers > 0) { host += n * q[k].host_one / q[k].servers; }
  }
  for (int i = 0; i < kNumReactions; ++i) {
    const int k = static_cast<int>(device_order[i]);
    const QueueState& s = q[k];
    if (!s.shared || s.servers <= 0 || s.waiting <= 0) { continue; }
    const bool probe = s.cost.largest == 0;
    const ll most = std::min({s.waiting, probe ? kProbe : kGrow * s.cost.largest, s.width});
    if (probe || s.host_one <= 0) {
      // Unmeasured on one side: learn, a little at a time, after the threads have what they start on.
      share[k] = std::max<ll>(0, std::min(most, s.waiting - std::max<ll>(0, s.first - s.posted)));
      continue;
    }
    if (enough) { continue; }
    const double h = s.host_one / s.servers, d = s.cost.each, a = s.cost.fixed;
    if (h < 0.1 * (h + d)) {
      if (s.retry) { share[k] = std::min({s.waiting, s.cost.largest, s.width}); }
      continue;
    }
    const double g = (host - device - a) / (h + d);
    const ll n = (g >= static_cast<double>(most)) ? most : static_cast<ll>(std::max(g, 0.0));
    // Rounds of one size say nothing about the price of ONE reaction: it is 0 then, so the rule for waiting tracks refused every larger round
    // and the size stayed what the probe had been. A round that at least doubles the largest is worth its fixed cost once: at most ten a kind.
    const bool learns = n >= 2 * s.cost.largest;
    if (n <= 0 || (stepping_waits && !learns && static_cast<double>(n) * d < a && n < s.width)) { continue; }
    share[k] = n;
    host -= static_cast<double>(n) * h;
    device += a + static_cast<double>(n) * d;
    // More of this kind would still be right and the round is full: the next round is this kind's again, and
    // the kinds the device does worse are the threads' meanwhile.
    enough = n < s.waiting && static_cast<double>(n) < g - 1;
  }
  for (int k = 0; k < kNumWork; ++k) {
    const ll rest = q[k].waiting - share[k] + q[k].posted;
    ahead[k] = (host > 0 && rest > 0)
                   ? static_cast<ll>(std::min(1.0, 1.5 * device / host) * static_cast<double>(rest)) + 1
                   : 0;
  }
}

/// Whether a captain is looked for: when something could not go for want of seats and what did go was
/// thin. A wide launch that was merely cut needs no help.
inline bool wants_captain(const StepPlan& p, ll ready, bool wide_refused, const Tuning& t) {
  if (wide_refused && p.n < t.thin) { return true; }
  return ready > 0 && p.short_of_seats && p.n < std::min(ready, t.thin);
}

}  // namespace g4gpu::seats
