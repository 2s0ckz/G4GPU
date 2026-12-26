// The scheduling loop: one thread, one BEAT at a time, over a table of seats it sees only through counts.
// Plain C++17. The engine's CUDA table and the tests' toy table implement `Table`; the loop, the
// decisions (host/seat_rules.hh) and the host side (host/seat_service.hh) are the same code in both.
//
// WHY IT ALWAYS FINISHES (docs/RISK.md V1001 has the argument, tests/test_seats.cu removes each part of it):
//   No overflow. Every write has a place granted beforehand, by this one thread, from exact counts.
//   No loss. A seat is freed only when its track has ended, has been filed as a request, or has moved.
//   Progress. If an ordinary step, seating or reaction fits, work is completed. If none does, the
//     captain moves: the reserve, one queue place and one product buffer are its alone, so nothing an
//     ordinary track holds can stop it. When its line has ended the table has one track fewer.
//   A filed request holds no seat: it lives in the queue. So a full table holds only tracks that can step,
//     and a captain can always be found in it.
#pragma once
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "host/beat_clock.hh"
#include "host/seat_rules.hh"
#include "host/seats.hh"

namespace g4gpu::seats {

/// What one captain step did.
struct CaptainStep {
  int need = 0;       ///< children it wants; more than granted: NOTHING was published, redo with `need`
  int born = 0;       ///< the first `born` granted seats now hold its children
  bool alive = false; ///< it is still in its seat
  bool filed = false; ///< it left its seat for the captain's own queue place
  Work work = Work::kNumWork;
  int species = 0;
};

struct Elected {
  int seat = -1;  ///< -1: nothing is waiting to step
  int species = 0, band = 0;
};

/// A track that has taken very many steps, for the stuck rule.
struct LongTrack {
  Track track;
  EventSlot event = kNoEvent;
  std::uint64_t event_id = 0;  ///< the number `name_event` gave the slot
  int seat = -1;               ///< good until the next beat
};

/// The memory the loop schedules: ordinary seats [0, seats()), reserve seats [seats(), seats() + reserve()),
/// the reaction queues, the staging buffer products wait in, and the hits. All calls come from one
/// thread. The table counts live tracks per event itself, wherever in it they are, and changes that
/// count with the launch that causes the change.
class Table {
 public:
  virtual ~Table() = default;

  /// The calling thread will run the loop from here on.
  virtual void begin_thread() {}

  virtual ll seats() const = 0;
  virtual ll reserve() const = 0;
  virtual void census(Census* c) = 0;
  virtual StepRoom room() const = 0;

  // ---- one beat's launches. `lay_out` prepares the plan's index list and the list of free seats; the
  // calls after it take free seats from that list in the order they come. What they seat is
  // seen by the next census.
  virtual void lay_out(const StepPlan& p, ll placing) = 0;
  virtual void line_to_table(const int* reserve_seats, int n) = 0;
  virtual void seat_staged(ll n) = 0;
  virtual void admit(const EventSlot* event, const Track* t, ll n) = 0;
  virtual void step_wide(const WideItem* w, int n) = 0;
  virtual void step(const StepPlan& p) = 0;
  virtual void finish_steps() = 0;
  /// What went wrong that cannot: a buffer over its end, a species without a kernel. Null when nothing.
  virtual const char* broken() const { return nullptr; }
  /// Brings what only the card has counted into `books`, once nothing steps any more: the neutrinos.
  virtual void close_books() {}

  // ---- products waiting for seats
  virtual ll staged() const = 0;
  virtual ll staging_room() const = 0;
  /// Copies tracks into the staging buffer: a host's products, or what a branch brought back.
  virtual void import_tracks(EventSlot e, const Track* t, int n) = 0;

  // ---- reactions
  virtual ll filed(Work w) const = 0;
  /// Entries the device would like in one launch of this kind.
  virtual ll react_width(Work w) const = 0;
  /// Products of a round over the places expected for them, the largest of the run.
  virtual double fullest_round() const { return 0; }
  /// Runs up to `n` waiting requests on the device and stages their products, all of a reaction's or none.
  /// Returns how many were published; the others stay filed and will do the same again. At least
  /// one is, whenever `staging_room() >= Tuning::max_device_products`.
  virtual ll react(Work w, ll n, bool low_first, double* seconds) = 0;
  /// Moves up to `n` waiting requests to the host. `refile` puts an untouched one back.
  virtual int export_requests(Work w, int n, bool low_first, Request* out) = 0;
  virtual void refile(const Request& r) = 0;

  // ---- the captain
  /// Marks a track as the captain's root: the wide one named, or the lowest energy waiting. The next
  /// census leaves it out of `ready` and counts its seat as used.
  virtual Elected elect(const WideItem* wide) = 0;
  /// Makes a resigned captain's root ordinary again.
  virtual void release_root(int seat) = 0;
  virtual CaptainStep captain_step(int seat, const int* grants, int n) = 0;
  /// Runs the captain's request on the device; its products wait in the captain's buffer. How many.
  virtual int captain_react() = 0;
  virtual void captain_request(Request* out) = 0;
  /// Seats the buffer's `n` tracks (counted already), or the caller's when `t` is given (counted now),
  /// on the reserve seats named.
  virtual void captain_seat(EventSlot e, const Track* t, const int* seats, int n) = 0;

  // ---- events
  /// No track of the event in a seat, a queue, the staging buffer or the captain's. Tracks at the host are
  /// the service's to count: `export_requests`, `captain_request` and `pull` take theirs off this
  /// count, `refile`, `import_tracks`, `captain_seat` and `admit` add theirs.
  virtual bool event_empty(EventSlot e) = 0;
  /// Takes ALL the tracks of an event off the table, if they are `max` or fewer and all waiting to step in
  /// ordinary seats; otherwise none. Lowest energies first.
  virtual int pull(EventSlot e, Track* out, int max) = 0;
  virtual ll hits_waiting() const = 0;
  virtual int take_hits(Hit* out, int max) = 0;
  virtual void deposit(const Request& at, double edep, double non_ionizing) = 0;
  /// The event's sums, one per scorer, and the energy its neutrinos carried away.
  virtual int n_scores() const = 0;
  virtual void scores(EventSlot e, double* out) = 0;
  /// The sums are kept by event and row: `score_rows` is asked and not `scores`, whose rows may be millions.
  virtual bool by_row() const { return false; }
  virtual void score_rows(EventSlot, std::vector<RowSum>* out) { out->clear(); }
  virtual double carried_away(EventSlot e) = 0;
  virtual void clear_event(EventSlot e) = 0;
  /// The `n` events have ended: for each `n_scores() + 1` numbers into `out`, its sums and what its neutrinos carried away. Their rows
  /// are 0 when this returns, so a slot is free as soon as its caller closes it. ALL OF A BEAT AT ONCE, because each call to a
  /// driver costs as much whatever it carries: four of them for every event were the limit of small events (V1009).
  virtual void end_events(const EventSlot* e, int n, double* out) {
    for (int i = 0; i < n; ++i, out += n_scores() + 1) {
      scores(e[i], out);
      out[n_scores()] = carried_away(e[i]);
      clear_event(e[i]);
    }
  }
  /// The same where the sums are kept by event and row.
  virtual void end_events_by_row(const EventSlot* e, int n, std::vector<RowSum>* out, double* carried) {
    for (int i = 0; i < n; ++i) {
      score_rows(e[i], &out[i]);
      carried[i] = carried_away(e[i]);
      clear_event(e[i]);
    }
  }
  /// The slot is this event's from here on, by the number `open_event` was given. Before its first track is admitted. Its random
  /// numbers go by it, so that they are the same whichever slot it got.
  virtual void name_event(EventSlot, std::uint64_t) {}

  // ---- what the engine can take, and the tracks that will not end
  virtual bool accepts(const Track& t, const char** why) = 0;
  /// Those with at least so many steps, wherever they sit. At most `max`, and then it is not said which.
  virtual int long_tracks(std::uint32_t steps, LongTrack* out, int max) = 0;
  /// Takes them out of their seats and out of their events' live counts. Their energy goes to no score: `books` has it.
  virtual void end_tracks(const LongTrack* t, int n) = 0;

  Ledger books;
};

/// An answer on its way from the host into the table.
struct HostResult {
  Request request;              ///< `event`, and for a reaction what was asked
  bool branch = false;
  bool last = true;
  bool captain = false;
  bool booked = false;          ///< the loop has begun to seat it
  Outcome outcome = Outcome::kReacted;
  bool survives = false;
  std::vector<Track> tracks;    ///< products and the survivor, or what the branch brought back
  std::size_t cursor = 0;
  double deposit = 0, non_ionizing = 0;
};

/// The world outside the table as the loop needs it: primaries, the second consumer, the events.
class Outside {
 public:
  virtual ~Outside() = default;
  virtual ll primaries_waiting() = 0;
  /// Has the table seat the next `n` primaries (never more than `primaries_waiting` said).
  virtual void admit(Table& t, ll n) = 0;
  /// How many consumers serve this kind now, and how many more requests they could be given.
  virtual int consumers(Work w) = 0;
  /// Never fewer than a few for each consumer; more when `ahead` says a device round is coming.
  virtual int demand(Work w, ll ahead) = 0;
  /// Requests set out for the consumers that none has taken yet.
  virtual int posted(Work w) = 0;
  virtual void post(const Request* r, int n, bool urgent) = 0;
  /// Untouched requests to put back in the device's queues.
  virtual void recalled(std::vector<Request>* out) = 0;
  /// The next answer, the captain's first; null when none. It stays until `result_done`.
  virtual HostResult* result() = 0;
  virtual void result_done(HostResult* r) = 0;
  virtual int hit_room() = 0;
  virtual void hits(const Hit* h, int n) = 0;
  /// Called at the end of every beat: complete what is empty. `hits_clear`: none is left on the device.
  virtual void beat_done(Table& t, bool hits_clear) = 0;
  /// Device time over thread time for one reaction of each shared kind, 0 while unknown: what the
  /// consumers prefer (`rank_kinds`).
  virtual void ratios(const double* ratio) = 0;
  /// Measured seconds of one reaction on the host, 0 while unknown.
  virtual double host_seconds(Work w) = 0;
};

class SeatLoop {
 public:
  BeatClock clock;

  SeatLoop(Table& table, Outside& outside, const Config& config, const Tuning& tuning,
           const Rules& rules = Rules{})
      : t_(table), o_(outside), config_(config), tune_(tuning), rules_(rules) {
    reserve_free_.reserve(static_cast<std::size_t>(t_.reserve()));
    for (ll s = t_.seats() + t_.reserve() - 1; s >= t_.seats(); --s) {
      reserve_free_.push_back(static_cast<int>(s));
    }
    t_.books.seats = static_cast<std::uint64_t>(t_.seats());
    t_.books.reserve = static_cast<std::uint64_t>(t_.reserve());
  }

  /// One round of everything. False when it could do nothing at all: the caller then waits for the outside
  /// (a submission, an answer, drained hits) before the next.
  bool beat() {
    if (stop_.stop != Stop::kNone) { return false; }
    ++beats_;
    moved_ = false;
    take_back();
    clock.end(BeatClock::kAnswers);
    if (stop_.stop != Stop::kNone) { return false; }
    Census& c = census_;
    t_.census(&c);
    clock.end(BeatClock::kCensus);
    if (c.free + c.used != t_.seats()) {
      return end(Stop::kInternal, Track{}, "seats free + used is not the table's size");
    }
    t_.books.peak_seats = std::max<std::uint64_t>(t_.books.peak_seats, c.used);

    // The captain's coming and going, before anything is laid out: both change who is ordinary.
    ll line = 0;
    bool resign = false;
    if (captain_on_ && line_.empty() && captain_state_ == CaptainState::kRunning) {
      captain_on_ = false;
      if (static_cast<ll>(reserve_free_.size()) != t_.reserve()) {
        return end(Stop::kInternal, Track{}, "a captain's line ended with reserve seats still taken");
      }
      moved_ = true;
    }
    ll free = c.free;
    if (captain_on_ && captain_state_ == CaptainState::kRunning) {
      // It has moved already: a captain steps in the beat that elects it, so coming and going in turn
      // cannot stand still (50 of 1,200 model runs did, where it could resign before a round).
      for (int s : line_) { line += (s >= t_.seats()) ? 1 : 0; }
      // Room for the whole line and for a launch worth making after it.
      resign = free >= line + 3 * std::min(tune_.thin, t_.seats() / 8 + 1);
    }
    if (resign) { free -= line; }
    const bool wanted = !captain_on_ && want_captain_ && rules_.captain;
    // One that could not score its step would be elected, not step, resign for the room there is and be elected again,
    // for ever: 20 of 300 model runs whose hits nobody drained.
    StepRoom room = t_.room();
    if (!rules_.hit_room) { room.uses[kRoomHits] = 0; }
    if (!rules_.adds_room) { room.uses[kRoomAdds] = 0; }
    const bool no_place = room.uses[kRoomHits] != 0 && room.free[kRoomHits] <= 0 && rules_.nobody_to_elect_sleeps;
    if (wanted && !no_place) { elect(c); }
    const bool nobody = wanted && !captain_on_;

    // Wide steps first: each needs its exact number, and there are few.
    if (!rules_.queue_room) {
      room.uses[kRoomReactions] = room.uses[kRoomEmExtra] = room.uses[kRoomHostTracks] = 0;
    }
    // The captain's step scores like any other, and its hit place is set aside before the rest are
    // planned. When there is none it waits a beat: hits are drained by whoever waits (C6).
    captain_may_step_ = true;
    if (captain_on_ && !resign && room.uses[kRoomHits] != 0) {
      captain_may_step_ = room.free[kRoomHits] > 0;
      if (captain_may_step_) { --room.free[kRoomHits]; }
    }
    int n_wide = 0;
    while (n_wide < c.n_wide && c.wide[n_wide].need <= free
           && take_room(room, c.wide[n_wide].species, c.wide[n_wide].band)) {
      free -= c.wide[n_wide].need;
      ++n_wide;
    }

    const ll staged = t_.staged();
    const StepPlan first = plan_steps(c, free, t_.seats(), room, tune_, rules_);
    const ll seat = plan_seating(staged, free, t_.seats(), first.n > 0);
    free -= seat;
    const ll ready = c.total_ready();
    ll admit = 0;
    if (seat == staged && o_.result() == nullptr) {
      admit = plan_admission(o_.primaries_waiting(), ready, c, free, t_.seats(), last_admitted_, tune_);
    }
    if (admit > 0) { last_admitted_ = admit; }
    free -= admit;
    const StepPlan plan = (seat + admit > 0)
                              ? plan_steps(c, free, t_.seats(), room, tune_, rules_)
                              : first;

    clock.end(BeatClock::kPlan);
    if (plan.n + seat + admit + n_wide > 0 || resign) {
      ll placing = seat + admit + (resign ? static_cast<ll>(line_.size()) : 0);
      for (int i = 0; i < n_wide; ++i) { placing += c.wide[i].need; }
      t_.lay_out(plan, placing);
    }
    clock.end(BeatClock::kLayOut);
    if (resign) { resign_captain(line); }
    if (seat > 0) { t_.seat_staged(seat); }
    if (admit > 0) {
      o_.admit(t_, admit);
    }
    clock.end(BeatClock::kSeat);
    if (n_wide > 0) {
      t_.step_wide(c.wide, n_wide);
      ++t_.books.launches;
      t_.books.wide_steps += static_cast<std::uint64_t>(n_wide);
    }
    if (plan.n > 0) {
      t_.step(plan);
      ++t_.books.launches;
      if (plan.short_of_seats) { ++t_.books.narrow_launches; }
    }
    if (plan.n + seat + admit + n_wide > 0) { moved_ = true; }
    if (captain_on_ && !captain_round()) { return false; }
    clock.end(BeatClock::kSteps);
    t_.finish_steps();
    clock.end(BeatClock::kFinish);
    want_captain_ = wants_captain(plan, ready, n_wide < c.n_wide, tune_);
    // It is elected in the NEXT beat, so there must be one: a full table in which nothing fits has moved nothing now, and
    // the loop's thread would sleep until somebody submits or answers, which nobody may ever do.
    // Unless this beat looked for one and there was nobody: a wide step refused for want of a queue or hit place, and
    // nothing ready. Then only the outside helps, and it wakes the loop; counted as moved, it would spin until then.
    if (want_captain_ && !captain_on_ && rules_.captain && rules_.captain_wanted_moves
        && !(nobody && rules_.nobody_to_elect_sleeps)) {
      moved_ = true;
    }

    if (t_.broken() == nullptr) { reactions(c, plan); }
    if (t_.broken() != nullptr) { return end(Stop::kInternal, Track{}, t_.broken()); }
    end_stuck_tracks();
    clock.end(BeatClock::kReactions);

    // Hits go to the host as far as it has room, and an event is complete only when none of its
    // hits can still be on the device.
    for (int k = o_.hit_room(); k > 0 && t_.hits_waiting() > 0; k = o_.hit_room()) {
      hits_.resize(static_cast<std::size_t>(std::min(k, 4096)));
      const int got = t_.take_hits(hits_.data(), static_cast<int>(hits_.size()));
      if (got <= 0) { break; }
      o_.hits(hits_.data(), got);
      moved_ = true;
    }
    clock.end(BeatClock::kHits);
    o_.beat_done(t_, t_.hits_waiting() == 0 || !rules_.hits_before_done);
    clock.end(BeatClock::kEvents);
    return moved_;
  }

  /// Where everything is, in one line, for a run that does not go on.
  std::string state() const {
    char text[320];
    ll queued[kNumWork];
    for (int k = 0; k < kNumWork; ++k) { queued[k] = t_.filed(static_cast<Work>(k)); }
    const StepRoom r = t_.room();
    std::snprintf(text, sizeof text,
                  "beat %lld: seats %lld used %lld free, ready %lld, wide %lld; staged %lld, room %lld; "
                  "filed %lld %lld %lld %lld %lld %lld %lld, host tracks %lld; room for %lld reactions, "
                  "%lld hits; captain %s, line %d, rounds %lld",
                  beats_, census_.used, census_.free, census_.total_ready(), census_.wide_total,
                  t_.staged(), t_.staging_room(), queued[0], queued[1], queued[2], queued[3], queued[4],
                  queued[5], queued[6], queued[7], r.free[kRoomReactions], r.free[kRoomHits],
                  !captain_on_ ? "none"
                  : captain_state_ == CaptainState::kRunning ? "running"
                  : captain_state_ == CaptainState::kFiled   ? "filed"
                                                             : "at the host",
                  static_cast<int>(line_.size()), rounds_);
    return text;
  }
  /// For the profile: what each kind's rounds on the card were, beside the threads' time for one.
  void report_reactions() {
    std::printf("== reactions, the card's rounds ==\n");
    for (int k = 0; k < kNumReactions; ++k) {
      const Ledger::Queue& b = t_.books.queue[k];
      if (b.filed == 0) { continue; }
      std::printf("  %-13s %lld rounds, %.3f s, of it the first %.3f s, which is not taken for a price; the largest %lld; a round costs "
                  "%.2f ms + %.1f us each; one on a thread %.1f us; %llu on the card, %llu by the threads, deepest %llu\n",
                  name_of(static_cast<Work>(k)), rounds_of_[k], b.device_seconds, first_seconds_[k], cost_[k].largest,
                  1e3 * cost_[k].fixed, 1e6 * cost_[k].each, 1e6 * o_.host_seconds(static_cast<Work>(k)),
                  static_cast<unsigned long long>(b.by_device), static_cast<unsigned long long>(b.by_host),
                  static_cast<unsigned long long>(b.deepest));
      for (int d = 0; d < 10; ++d) {
        const RoundsOf& r = by_size_[k][d];
        if (r.rounds > 0) {
          std::printf("      %7lld rounds of %6lld and more: %9lld reactions, %7.3f s, %8.2f us each\n", r.rounds, 1LL << (2 * d), r.n, r.seconds,
                      1e6 * r.seconds / static_cast<double>(r.n));
        }
      }
    }
    std::printf("  the fullest round of 16 or more: %.0f%% of the places expected for its products\n", 100 * t_.fullest_round());
  }
  const StopReport& stop() const { return stop_; }
  void stop_now(const StopReport& s) {
    if (stop_.stop == Stop::kNone) { stop_ = s; }
  }
  long long beats() const { return beats_; }
  bool captain_on() const { return captain_on_; }

 private:
  enum class CaptainState : int { kRunning = 0, kFiled, kAtHost };

  bool end(Stop s, const Track& track, const char* text) {
    if (stop_.stop == Stop::kNone) {
      stop_.stop = s;
      stop_.track = track;
      std::snprintf(stop_.text, sizeof stop_.text, "%s", text);
    }
    return false;
  }

  static bool take_room(StepRoom& r, int species, int band) {
    for (int k = 0; k < kNumRooms; ++k) {
      if (r.takes(k, species, band) && r.free[k] <= 0) { return false; }
    }
    for (int k = 0; k < kNumRooms; ++k) {
      if (r.takes(k, species, band)) { --r.free[k]; }
    }
    return true;
  }

  /// Answers from the host into the staging buffer, in parts when it has not the room for all, and
  /// requests nobody will take back into the device's queues.
  /// Whether a beat like this one would find its place in the queue again.
  static bool room_for(const StepRoom& r, int k, const StepPlan& p) {
    ll n = 0;
    for (int sp = 0; sp < kStepSpecies; ++sp) {
      for (int b = 0; b < kEnergyBands; ++b) { n += r.takes(k, sp, b) ? p.take[sp][b] : 0; }
    }
    return n <= r.free[k];
  }

  void take_back() {
    recalled_.clear();
    o_.recalled(&recalled_);
    for (const Request& r : recalled_) {
      t_.refile(r);
      moved_ = true;
    }
    for (HostResult* r = o_.result(); r != nullptr; r = o_.result()) {
      if (!r->booked) {
        r->booked = true;
        book(*r);
      }
      const int left = static_cast<int>(r->tracks.size() - r->cursor);
      if (r->captain) {
        if (left > static_cast<int>(reserve_free_.size())) {
          end(Stop::kReserveExceeded, r->request.projectile,
              "a captain's reaction has more products than the reserve has free seats");
          return;
        }
        seat_captain(r->request.event, r->tracks.data(), left);
        if (r->last) {
          captain_state_ = CaptainState::kRunning;
          ++rounds_;
        }
      } else {
        const int m = static_cast<int>(std::min<ll>(left, t_.staging_room()));
        if (m > 0) {
          t_.import_tracks(r->request.event, r->tracks.data() + r->cursor, m);
          r->cursor += static_cast<std::size_t>(m);
          moved_ = true;
        }
        if (m < left) { return; }
      }
      moved_ = true;
      o_.result_done(r);
    }
  }

  void book(const HostResult& r) {
    Ledger& b = t_.books;
    if (r.branch) {
      b.born += r.tracks.size();
      return;
    }
    Ledger::Queue& q = b.queue[static_cast<int>(r.request.work)];
    ++q.by_host;
    if (r.outcome == Outcome::kNoReaction) {
      ++q.no_reaction;
      return;
    }
    if (r.outcome == Outcome::kFailed) {
      ++q.failed;
      q.failed_mev += r.request.projectile.ekin;
      return;
    }
    const std::uint64_t products = r.tracks.size() - (r.survives ? 1 : 0);
    q.products += products;
    b.born += products;
    if (!r.survives) { ++b.ended; }
    if (r.deposit != 0 || r.non_ionizing != 0) {
      t_.deposit(r.request, r.deposit, r.non_ionizing);
    }
  }

  // ---- the captain

  void elect(Census& c) {
    // A wide step that cannot be granted its seats goes before the lowest energy: it is what is stuck.
    const WideItem* w = (c.n_wide > 0 && c.wide[0].need > c.free) ? &c.wide[0] : nullptr;
    const Elected e = t_.elect(w);
    if (e.seat < 0) { return; }
    if (w != nullptr) {
      captain_need_ = w->need;
      for (int i = 1; i < c.n_wide; ++i) { c.wide[i - 1] = c.wide[i]; }
      --c.n_wide;
      --c.wide_total;
    } else {
      captain_need_ = 0;
      --c.ready[e.species][e.band];
    }
    captain_on_ = true;
    captain_state_ = CaptainState::kRunning;
    captain_species_ = e.species;
    root_ = e.seat;
    rounds_ = 0;
    line_.assign(1, e.seat);
    ++t_.books.captains;
    moved_ = true;
  }

  void resign_captain(ll line) {
    std::vector<int>& s = seat_list_;
    s.clear();
    bool root = false;
    for (int x : line_) {
      if (x >= t_.seats()) { s.push_back(x); } else { root = true; }
    }
    if (line > 0) { t_.line_to_table(s.data(), static_cast<int>(s.size())); }
    for (int x : s) { reserve_free_.push_back(x); }
    if (root) { t_.release_root(root_); }
    line_.clear();
    captain_on_ = false;
    moved_ = true;
  }

  void seat_captain(EventSlot e, const Track* t, int n) {
    seat_list_.clear();
    for (int i = 0; i < n; ++i) {
      seat_list_.push_back(reserve_free_.back());
      reserve_free_.pop_back();
    }
    if (n > 0) { t_.captain_seat(e, t, seat_list_.data(), n); }
    for (int s : seat_list_) { line_.push_back(s); }
    note_reserve();
  }

  void note_reserve() {
    t_.books.peak_reserve = std::max<std::uint64_t>(
        t_.books.peak_reserve, static_cast<std::uint64_t>(t_.reserve()) - reserve_free_.size());
  }

  /// One round of the captain: the top of its line steps, or its request is run. The parent stays under
  /// its children, so the line is a depth-first walk and as long as the unfinished siblings along
  /// one ancestry, whatever the size of the shower.
  bool captain_round() {
    if (captain_state_ == CaptainState::kFiled) {
      const Side side = config_.side[static_cast<int>(captain_work_)];
      const bool host = side == Side::kHostOnly || captain_work_ == Work::kHostTrack;
      if (!rules_.captain_own_buffer && (host || t_.staging_room() < tune_.max_device_products)) {
        return true;  // the test's broken captain waits for the ordinary buffer
      }
      if (host) {
        Request r;
        t_.captain_request(&r);
        r.urgent = true;
        o_.post(&r, 1, true);
        captain_state_ = CaptainState::kAtHost;
      } else {
        const int n = t_.captain_react();
        if (n > static_cast<int>(reserve_free_.size())) {
          return end(Stop::kReserveExceeded, Track{},
                     "a captain's reaction has more products than the reserve has free seats");
        }
        seat_captain(kNoEvent, nullptr, n);
        captain_state_ = CaptainState::kRunning;
        ++rounds_;
      }
      moved_ = true;
      return true;
    }
    if (captain_state_ != CaptainState::kRunning || line_.empty() || !captain_may_step_) {
      return true;
    }
    if (!rules_.captain_own_buffer && t_.room().free[kRoomReactions] <= 0) { return true; }
    const int seat = line_.back();
    const int g = std::max(captain_need_, tune_.grant[captain_species_]);
    if (g > static_cast<int>(reserve_free_.size())) {
      return end(Stop::kReserveExceeded, Track{},
                 "more unfinished siblings along one ancestry than the reserve has seats");
    }
    const std::size_t at = reserve_free_.size() - static_cast<std::size_t>(g);
    const CaptainStep r = t_.captain_step(seat, reserve_free_.data() + at, g);
    ++t_.books.launches;
    moved_ = true;
    if (r.need > g) {
      captain_need_ = r.need;  // nothing was published: the same step again, with its exact number
      ++t_.books.wide_steps;
      return true;
    }
    captain_need_ = 0;
    ++t_.books.captain_steps;
    ++rounds_;
    if (!r.alive) {
      line_.pop_back();
      if (seat >= t_.seats()) { seat_back_ = seat; } else { seat_back_ = -1; }
    } else {
      seat_back_ = -1;
    }
    // The first `born` of the granted seats are taken; the others go back where they were.
    for (int i = 0; i < r.born; ++i) { line_.push_back(reserve_free_[at + static_cast<std::size_t>(i)]); }
    reserve_free_.erase(reserve_free_.begin() + static_cast<std::ptrdiff_t>(at),
                        reserve_free_.begin() + static_cast<std::ptrdiff_t>(at) + r.born);
    note_reserve();
    if (seat_back_ >= 0) { reserve_free_.push_back(seat_back_); }
    if (r.filed) {
      captain_state_ = CaptainState::kFiled;
      captain_work_ = r.work;
    }
    return true;
  }

  // ---- reactions

  void reactions(const Census& c, const StepPlan& plan) {
    const bool low_first = c.used > t_.seats() / 2;
    // Nothing stepped: whatever waits is what the run waits for, so nothing is held back for company.
    const bool idle = plan.n == 0;
    const StepRoom room = t_.room();
    const bool crowded = !room_for(room, kRoomReactions, plan) || !room_for(room, kRoomEmExtra, plan);
    QueueState q[kNumWork];
    double ratio[kNumWork] = {};
    for (int k = 0; k < kNumWork; ++k) {
      const Work w = static_cast<Work>(k);
      q[k].waiting = t_.filed(w);
      q[k].width = std::max<ll>(1, t_.react_width(w));
      q[k].cost = cost_[k];
      if (w != Work::kHostTrack && config_.side[k] != Side::kDeviceOnly) {
        q[k].servers = o_.consumers(w);
        q[k].first = static_cast<ll>(q[k].servers) * tune_.posted_per_consumer;
        q[k].posted = o_.posted(w);
        q[k].host_one = o_.host_seconds(w);
        q[k].shared = config_.side[k] == Side::kShared && q[k].servers > 0;
        q[k].retry = Now() - last_round_[k] > 100 * last_seconds_[k];
        if (q[k].shared && q[k].host_one > 0) { ratio[k] = cost_[k].of_one() / q[k].host_one; }
      }
      t_.books.queue[k].deepest = std::max<std::uint64_t>(t_.books.queue[k].deepest, q[k].waiting);
      age_[k] = (q[k].waiting > 0) ? age_[k] + 1 : 0;
    }
    ll share[kNumWork], ahead[kNumWork];
    rank_kinds(device_order_, kNumReactions, ratio, false);
    o_.ratios(ratio);
    split_reactions(q, device_order_, !idle, share, ahead);
    // The threads' part goes out first: a device round is long, and nobody is served while it runs.
    for (int k = 0; k < kNumWork; ++k) {
      const Work w = static_cast<Work>(k);
      if (w != Work::kHostTrack && config_.side[k] == Side::kDeviceOnly) { continue; }
      const int want = static_cast<int>(std::min<ll>(q[k].waiting - share[k], o_.demand(w, ahead[k])));
      if (want <= 0) { continue; }
      requests_.resize(static_cast<std::size_t>(want));
      const int got = t_.export_requests(w, want, low_first, requests_.data());
      if (got > 0) {
        o_.post(requests_.data(), got, false);
        q[k].waiting -= got;
        moved_ = true;
      }
    }
    for (int k = 0; k < kNumWork; ++k) {
      const bool alone = k != static_cast<int>(Work::kHostTrack) && config_.side[k] != Side::kHostOnly
                         && !q[k].shared;
      ll n = share[k];
      // The device's alone: all of it, once there is enough to be worth a launch or nothing else to do.
      if (alone && (idle || crowded || q[k].waiting >= q[k].width || age_[k] > tune_.react_age)) {
        n = q[k].waiting;
      }
      if (n <= 0) { continue; }
      double seconds = 0;
      const ll done = t_.react(static_cast<Work>(k), n, low_first, &seconds);
      if (done > 0) {
        moved_ = true;
        age_[k] = 0;
        int d = 0;
        while (d < 9 && (done >> (2 * d + 2)) > 0) { ++d; }
        by_size_[k][d].rounds += 1;
        by_size_[k][d].n += done;
        by_size_[k][d].seconds += seconds;
        // Not the first: the driver loads the kernels, the lanes are made and the stack gets its reserve in it, half a second for four
        // reactions. Taken for the price of a round it was more than any queue could save, and the card never got a second one.
        if (rounds_of_[k]++ > 0 || !rules_.first_round_is_not_a_price) {
          cost_[k].add(done, seconds);
        } else {
          first_seconds_[k] = seconds;
        }
        last_round_[k] = Now();
        last_seconds_[k] = seconds;
        t_.books.queue[k].device_seconds += seconds;
      }
    }
  }

  /// THE STUCK RULE, per track and never per run. A history ends when it ends; what must be caught is a track that steps for ever
  /// where it stands, or creeps along a face by the navigator's push of 1e-7 mm a step (docs/RISK.md V1030): its event would never
  /// close, and the run never end. Every `Tuning::watch_beats` beats the tracks with more than `stuck_steps` steps are listed. One
  /// that has taken more than 100 steps since the last look, has the same energy to the last bit, and is no farther off than two
  /// pushes a step, is ended and named, and its energy is counted. Geant4 does the same sooner: 25 steps of no length in a row
  /// end a track (G4Navigator::ComputeStep, fAbandonThreshold_NoZeroSteps). Nothing that gets anywhere can be taken for one:
  /// it is not the number of steps that decides.
  void end_stuck_tracks() {
    if (beats_ % tune_.watch_beats != 0) { return; }
    constexpr int kMost = 1024;
    long_now_.resize(kMost);
    const int n = t_.long_tracks(static_cast<std::uint32_t>(std::max<ll>(config_.stuck_steps, long_from_)), long_now_.data(), kMost);
    // With more than the list takes, the stuck one may be missing from it. It gains steps in every beat, so it is among those with twice as many.
    long_from_ = n < kMost ? 0 : 2 * std::max<ll>(config_.stuck_steps, long_from_);
    long_now_.resize(static_cast<std::size_t>(n));
    stuck_.clear();
    for (const LongTrack& a : long_now_) {
      for (const LongTrack& b : long_before_) {
        if (a.track.key != b.track.key || a.event != b.event || a.track.step <= b.track.step + 100 || a.track.ekin != b.track.ekin) { continue; }
        const double x = a.track.pos[0] - b.track.pos[0], y = a.track.pos[1] - b.track.pos[1], z = a.track.pos[2] - b.track.pos[2];
        const double steps = static_cast<double>(a.track.step - b.track.step), gone = std::sqrt(x * x + y * y + z * z);
        if (gone > 2e-7 * steps) { continue; }
        // Of the captain's line only the top steps; one below it waits for its children. The top may wait for an answer, or for more seats.
        const bool line = captain_on_ && std::find(line_.begin(), line_.end(), a.seat) != line_.end();
        if (line && (captain_state_ != CaptainState::kRunning || a.seat != line_.back() || captain_need_ != 0)) { continue; }
        stuck_.push_back(a);
        if (line) {
          line_.pop_back();
          if (a.seat >= t_.seats()) { reserve_free_.push_back(a.seat); }
        }
        const Track& t = a.track;
        t_.books.abandoned_mev += t.ekin;
        if (++t_.books.abandoned <= 8) {
          std::printf("ABANDONED: pdg %d of %.6g MeV in event %llu, volume %d, at (%.17g, %.17g, %.17g) mm along (%.17g, %.17g, %.17g), step %u; in the "
                      "last %.0f steps it lost no energy and got %.3g mm away (docs/RISK.md V1032)\n", t.pdg, t.ekin,
                      static_cast<unsigned long long>(a.event_id), t.volume, t.pos[0], t.pos[1], t.pos[2], t.dir[0], t.dir[1], t.dir[2], t.step,
                      steps, gone);
        }
        break;
      }
    }
    if (!stuck_.empty()) {
      t_.end_tracks(stuck_.data(), static_cast<int>(stuck_.size()));
      moved_ = true;
    }
    long_before_.swap(long_now_);
  }

  Table& t_;
  Outside& o_;
  Config config_;
  Tuning tune_;
  Rules rules_;
  StopReport stop_;
  long long beats_ = 0;
  bool moved_ = false;
  Census census_;
  ll last_admitted_ = 0;
  std::vector<Request> requests_, recalled_;
  std::vector<Hit> hits_;

  bool want_captain_ = false, captain_on_ = false, captain_may_step_ = true;
  CaptainState captain_state_ = CaptainState::kRunning;
  Work captain_work_ = Work::kNumWork;
  int captain_species_ = 0, captain_need_ = 0, root_ = -1, seat_back_ = -1;
  long long rounds_ = 0;
  std::vector<int> line_, reserve_free_, seat_list_;

  int age_[kNumWork] = {};
  static double Now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  RoundCost cost_[kNumWork];
  double last_round_[kNumWork] = {}, last_seconds_[kNumWork] = {};
  long long rounds_of_[kNumWork] = {};
  struct RoundsOf {
    ll rounds = 0, n = 0;
    double seconds = 0;
  } by_size_[kNumWork][10];
  double first_seconds_[kNumWork] = {};
  Work device_order_[kNumReactions] = {kDeviceOrder[0], kDeviceOrder[1], kDeviceOrder[2], kDeviceOrder[3],
                                       kDeviceOrder[4], kDeviceOrder[5], kDeviceOrder[6]};
  std::vector<LongTrack> long_now_, long_before_, stuck_;
  ll long_from_ = 0;  ///< steps from which the next look lists, when the last list was full
};

}  // namespace g4gpu::seats
