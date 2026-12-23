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

namespace g4gpu::seats {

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
  bool hits_before_done = true;    ///< an event is not complete while its hits are on the device
  bool recall_on_detach = true;    ///< requests nobody is left to take go back to the device
  bool wait_names_the_event = true;  ///< a wait on an event reports only its own host tracks
  bool branch_holds_event = true;  ///< an event's count holds for a branch until its last part
  bool wait_tells_the_owner = true;  ///< of its events' host tracks, whatever it waits for
};

struct Tuning {
  /// Seats granted to a step of each species: the most children it can publish without being redone.
  int grant[kStepSpecies] = {};
  /// Steps one launch may hold.
  ll launch_cap = 1 << 20;
  /// New primaries are let in while fewer tracks than this are ready to step.
  ll ready_target = 1 << 20;
  ll admit_first = 20000;          ///< then at most doubled each beat
  /// A launch below this was narrowed badly enough to look for a captain.
  ll thin = 1024;
  /// Requests posted ahead for each thread that serves them.
  int posted_per_consumer = 2;
  /// Beats a filed reaction may wait for company before the device starts it (docs/RISK.md V294).
  int react_age = 256;
  /// More tracks than one device reaction can publish: `had::kInteractionSecondaryCap` is 856, and the
  /// projectile. A reaction starts only with this much room left in the staging buffer.
  int max_device_products = 1024;
  /// Beats between two looks at the tracks with very many steps.
  long long watch_beats = 65536;
  Tuning() {
    for (int& g : grant) { g = 3; }
  }
};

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

/// Room besides seats that a step may use one place of. `uses[k]` is a mask of species.
enum RoomKind : int { kRoomReactions = 0, kRoomEmExtra, kRoomHostTracks, kRoomHits, kNumRooms };
struct StepRoom {
  ll free[kNumRooms] = {};
  std::uint32_t uses[kNumRooms] = {};
};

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
  p.low_first = rules.lowest_energy_first && c.used > seats_total / 2;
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
        if ((room.uses[k] >> sp) & 1u) { n = std::min(n, left[k]); }
      }
      n = std::max<ll>(n, 0);
      if (n < want) { p.all = false; }
      for (int k = 0; k < kNumRooms; ++k) {
        if ((room.uses[k] >> sp) & 1u) { left[k] -= n; }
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
  if (waiting <= 0 || ready >= t.ready_target || c.used >= seats_total / 2) { return 0; }
  const ll ramp = std::max(t.admit_first, 2 * last_admitted);
  return std::max<ll>(0, std::min({waiting, ramp, seats_total / 2 - c.used, seats_free,
                                   t.ready_target - ready}));
}

/// THE SHARE OF A SHARED QUEUE THE DEVICE TAKES, such that both sides finish together: with W the time the
/// host would need for everything waiting, P the device's time for the steps already waiting, t its
/// usual slowest member, and c and u the host's and the device's time for one reaction,
/// g = (W - t - P) / (c + u). Not positive: the host keeps them all.
inline ll device_share(ll waiting, double host_seconds_all, double device_steps_seconds,
                       double slowest_seconds, double host_seconds_one, double device_seconds_one,
                       ll workspaces, double longest_launch_seconds = 0.5) {
  const double denom = host_seconds_one + device_seconds_one;
  if (waiting <= 0 || workspaces <= 0 || !(denom > 0)) { return 0; }
  const double g = (host_seconds_all - slowest_seconds - device_steps_seconds) / denom;
  if (!(g > 0)) { return 0; }
  ll n = (g >= static_cast<double>(waiting)) ? waiting : static_cast<ll>(g);
  if (device_seconds_one > 0) {
    n = std::min(n, std::max<ll>(1, static_cast<ll>(longest_launch_seconds / device_seconds_one)));
  }
  return std::min({n, waiting, workspaces});
}

/// Whether a captain is looked for: when something could not go for want of seats and what did go was
/// thin. A wide launch that was merely cut needs no help.
inline bool wants_captain(const StepPlan& p, ll ready, bool wide_refused, const Tuning& t) {
  if (wide_refused && p.n < t.thin) { return true; }
  return ready > 0 && p.short_of_seats && p.n < std::min(ready, t.thin);
}

}  // namespace g4gpu::seats
