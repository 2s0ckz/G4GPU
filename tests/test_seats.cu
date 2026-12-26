// The scheduler's rules, on the host: no GPU, no Geant4, no kernel (docs/RISK.md V1000).
//
// Every rule here is also run with itself switched off, and the run must then FAIL: a rule whose
// removal nothing notices is either not needed or not tested.
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "host/seat_service.hh"
#include "seat_toy.hh"

// THE TEST ENDS ITSELF AT 500 MB. A run with a rule taken away may pile up tracks without end, and the
// machine is shared: everything allocated is counted, and past the limit the process says so and ends.
#include <cstdlib>
#include <malloc.h>
#include <new>
static std::atomic<long long> g_allocated{0};
static void* Counted(std::size_t n) {
  void* p = std::malloc(n);
  if (p == nullptr) { throw std::bad_alloc(); }
  if ((g_allocated += static_cast<long long>(_msize(p))) > 500000000LL) {
    std::fputs("test_seats: RAN AWAY: more than 500 MB allocated\n", stdout);
    std::fflush(stdout);
    std::_Exit(3);
  }
  return p;
}
static void Uncount(void* p) {
  if (p != nullptr) { g_allocated -= static_cast<long long>(_msize(p)); }
  std::free(p);
}
void* operator new(std::size_t n) { return Counted(n); }
void* operator new[](std::size_t n) { return Counted(n); }
void operator delete(void* p) noexcept { Uncount(p); }
void operator delete[](void* p) noexcept { Uncount(p); }
void operator delete(void* p, std::size_t) noexcept { Uncount(p); }
void operator delete[](void* p, std::size_t) noexcept { Uncount(p); }

namespace {
int g_fails = 0;
void Check(bool ok, const char* what) {
  if (!ok) {
    std::printf("  FAIL: %s\n", what);
    ++g_fails;
  }
}

/// C7 by hand: one event whose tracks leave by every way out there is, and the sums still agree.
void LedgerCloses() {
  using namespace g4gpu::seats;
  Ledger l;
  l.events_opened = l.events_closed = 1;
  l.refused_at_submit = 1;       // a species submit() will not take: never came in
  l.submitted = 3;               // A, B, C
  l.born = 1;                    // A's step makes a child the engine cannot step
  l.refused_at_birth = 1;
  Check(!l.closes(), "a ledger with three tracks still alive does not close");
  // A reacts on the host, survives, and makes two products; one is a neutrino.
  Ledger::Queue& q = l.queue[static_cast<int>(Work::kBertini)];
  q.filed = 3;
  q.by_host = 1;
  l.born += 2;
  l.carried = 1;
  // B's process declines: nothing but the queue's own lines move.
  ++q.by_host;
  ++q.no_reaction;
  // C's server fails, and the run was told to go on.
  ++q.by_host;
  ++q.failed;
  q.failed_mev = 12;
  // A ends, B leaves the world, the product is taken away in a branch.
  l.ended = 1;
  l.left[static_cast<int>(Left::kWorldBoundary)] = 1;
  l.branched = 1;
  Check(l.closes(), "every way in and out counted once: the ledger closes");

  // Each line that leaves the sum opens it again.
  Ledger m = l;
  m.refused_at_birth = 0;
  Check(!m.closes(), "a track refused at birth must be in the sum");
  m = l;
  m.carried = 0;
  Check(!m.closes(), "a booked neutrino must be in the sum");
  m = l;
  m.queue[static_cast<int>(Work::kBertini)].failed = 0;
  Check(!m.closes(), "a failed reaction's projectile must be in the sum");
  m = l;
  m.refused_at_submit = 5;
  Check(m.closes(), "a track refused by submit never came in and must stay out of the sum");
  m = l;
  m.queue[static_cast<int>(Work::kBertini)].by_host = 2;
  Check(!m.closes(), "a filed request with no server must open the ledger");
  m = l;
  m.events_closed = 0;
  Check(!m.closes(), "an event left open must open the ledger");

  // The dropped reactions are printed, and with the switch on they are printed even at zero.
  auto text = [](const Ledger& x, bool on) {
    Config c;
    c.refuse_failed_reactions = on;
    return ledger_text(x, c);
  };
  auto has = [](const std::string& s, const char* what) { return s.find(what) != std::string::npos; };
  Check(!Config{}.refuse_failed_reactions, "dropping failed reactions is off by default");
  Check(has(text(l, false), "SERVER FAILED: 1, with 12 MeV"),
        "a dropped reaction is printed with its energy");
  Check(has(text(Ledger{}, true), "SERVER FAILED: 0, with 0 MeV"),
        "a run that allowed drops says so when there were none");
  Check(!has(text(Ledger{}, false), "SERVER FAILED"),
        "a run that did not allow them prints no such line");
}
// ---------------------------------------------------------------- the loop on toy showers

using namespace g4gpu::seats;

bool g_talk = false;  ///< one case is looked at: say where it stands

struct Case {
  toy::Physics physics;
  toy::Sizes sizes;
  Tuning tuning;
  Side side = Side::kDeviceOnly;
  int events = 6, open = 3, primaries = 3;
  long long energy = 20000;
  int consumers = 0;       ///< threads that would serve reactions
  int come_and_go = 0;     ///< percent chance, each turn, that an idle one leaves or returns
  int serve_turns = 3;     ///< turns a reaction takes on the host
  bool hits = false;
  ll host_hits = 1 << 20;
  bool late_word = false;  ///< tracks, and the word that no more come, only now and then: the event runs empty between
  bool branches = false;   ///< the driver asks for the events' last tracks
  std::uint64_t seed = 1;
};

/// Why a run failed, or "" when every event came out exactly as the plain recursion.
struct Outcome_ {
  std::string why;
  Ledger ledger;
  ll most_live = 0;
};

toy::Reference WalkEvent(const Case& c, int ev) {
  toy::Reference r;
  for (int p = 0; p < c.primaries; ++p) {
    const std::uint64_t serial = static_cast<std::uint64_t>(ev * c.primaries + p);
    toy::Walk(c.physics, (p % 2 == 0) ? 2112 : 22, c.energy, toy::PrimaryKey(c.seed, serial), &r);
  }
  return r;
}

/// Over all random runs: events, those whose sums were fetched early, and those that a thread ended by itself.
long long g_events = 0, g_early = 0, g_at_once = 0;
/// The mark: every track the host sees carries its primary's, and the born bit unless it IS that primary.
long long g_marks = 0, g_bad_marks = 0;
void MarkOk(const Case& c, const Track& t, std::uint64_t event_user) {
  const bool primary = t.key == toy::PrimaryKey(c.seed, t.user);
  const bool ok = t.user / static_cast<std::uint64_t>(c.primaries) == event_user
                  && primary == ((t.flags & kBornInEngine) == 0);
  ++g_marks;
  g_bad_marks += ok ? 0 : 1;
}

/// A reaction as the toy's host would run it.
void HostReacts(const Case& c, const Request& r, std::vector<Track>* out, Products* p) {
  const toy::Reaction x = toy::React(c.physics, static_cast<long long>(r.projectile.ekin),
                                     r.projectile.key, r.projectile.step - 1);
  out->clear();
  for (const toy::Kid& k : x.kids) {
    Track t;
    t.pdg = k.pdg;
    t.ekin = static_cast<double>(k.e);
    out->push_back(t);
  }
  p->id = r.id;
  p->outcome = x.declined ? Outcome::kNoReaction : Outcome::kReacted;
  p->survives = x.survives;
  p->projectile = r.projectile;
  p->projectile.ekin = static_cast<double>(x.e_after);
  p->products = out->data();
  p->n = static_cast<int>(out->size());
  p->local_deposit = static_cast<double>(x.deposit);
}

/// A track in a volume left to the host: it comes back poorer, WITH ONE MORE than was taken.
void HostSteps(const Track& t, std::vector<Track>* back, Hit* hit, bool keeps = false) {
  const long long e = static_cast<long long>(t.ekin);
  if (keeps && e % 3 == 0) {
    back->clear();
    hit->edep = static_cast<double>(e);
    return;
  }
  const long long half = (e - 1) / 2, rest = e - 1 - half;
  back->clear();
  hit->edep = 1;
  if (rest > 0) {
    back->push_back(t);
    back->back().ekin = static_cast<double>(rest);
  }
  if (half > 0) {
    Track n;
    n.pdg = 22;
    n.ekin = static_cast<double>(half);
    n.parent_key = t.key;
    n.step = t.step - 1;
    n.child = 0;
    n.user = t.user;
    n.flags = kBornInEngine;
    back->push_back(n);
  }
}

/// The whole run on one thread, turn by turn, so that it repeats exactly: the callers' side is a list of
/// workers each of which does at most one thing a turn.
Outcome_ RunCase(const Case& c, const Rules& rules) {
  Outcome_ out;
  Config config;
  config.open_events = c.open;
  config.scoring = c.hits ? Scoring::kHits : Scoring::kSums;
  for (Side& s : config.side) { s = c.side; }
  toy::ToyTable table(c.physics, c.sizes, c.tuning, c.open, c.seed);
  table.per_event_ = c.primaries;
  table.score_hits = c.hits;
  SeatService::Limits limits;
  limits.hits = c.host_hits;
  limits.primaries = 16;
  SeatService s(table, config, c.tuning, limits, false, rules);

  struct Open {
    EventSlot slot;
    int number, sent = 0;
    bool told = false;
    double hits = 0;
  };
  struct Worker {
    Consumer id = -1;
    std::vector<Request> held;
    std::vector<Track> branch;
    Branch b;
    int turns = 0;
  };
  std::vector<Open> open;
  std::vector<Worker> workers(static_cast<std::size_t>(std::max(1, c.consumers)));
  const std::uint32_t mask = bit(Work::kHostTrack) | (c.consumers > 0 ? kAllReactions : 0u);
  for (Worker& w : workers) { w.id = s.attach(mask, Order{}); }
  int next = 0, closed = 0, idle = 0;
  std::uint64_t dice = toy::Mix(c.seed + 99);
  std::vector<Track> tracks;
  std::vector<Hit> hits(16);
  const char* why = "";
  long long turns = 0;
  while (closed < c.events) {
    bool moved = s.pump();
    if (++turns > 1000000) {
      out.why = "endless";
      return out;
    }
    if (next < c.events) {
      EventSlot e;
      if (s.open_event(static_cast<std::uint64_t>(next), &e) == Answer::kOk) {
        open.push_back({e, next++});
        moved = true;
      }
    }
    for (Open& o : open) {
      dice = toy::Mix(dice);
      const bool now = !c.late_word || dice % 40 == 0;
      if (o.sent < c.primaries && now) {
        Track t;
        t.pdg = (o.sent % 2 == 0) ? 2112 : 22;
        t.ekin = static_cast<double>(c.energy);
        t.serial = static_cast<std::uint64_t>(o.number * c.primaries + o.sent);
        t.user = t.serial;
        int taken = 0;
        s.submit(o.slot, &t, 1, &taken, &why);
        o.sent += taken;
        moved = moved || taken > 0;
        if (o.sent == c.primaries && !c.late_word) { s.no_more_tracks(o.slot); }
      } else if (c.late_word && now) {
        s.no_more_tracks(o.slot);  // again and again, which must not matter
      }
      // Hits only every few turns, so that they pile up against the limit.
      int got = 0;
      if (c.hits && turns % 3 == 0) {
        s.drain_hits(o.slot, hits.data(), static_cast<int>(hits.size()), &got);
        for (int i = 0; i < got; ++i) { o.hits += hits[static_cast<std::size_t>(i)].edep; }
        moved = moved || got > 0;
      }
    }
    for (Worker& w : workers) {
      dice = toy::Mix(dice);
      if (!w.held.empty()) {
        moved = true;
        if (--w.turns > 0) { continue; }
        Products p;
        MarkOk(c, w.held.back().projectile, w.held.back().event_user);
        HostReacts(c, w.held.back(), &tracks, &p);
        s.give(w.id, p);
        w.held.pop_back();
        w.turns = c.serve_turns;
        continue;
      }
      if (w.b.n > 0) {
        moved = true;
        if (--w.turns > 0) { continue; }
        if (w.b.host_only) {
          std::vector<Hit> h(static_cast<std::size_t>(w.b.n));
          std::vector<Track> one;
          tracks.clear();
          for (int i = 0; i < w.b.n; ++i) {
            MarkOk(c, w.branch[static_cast<std::size_t>(i)], w.b.event_user);
            HostSteps(w.branch[static_cast<std::size_t>(i)], &one, &h[static_cast<std::size_t>(i)], c.physics.host_keeps);
            tracks.insert(tracks.end(), one.begin(), one.end());
          }
          BranchResult r;
          r.id = w.b.id;
          r.hits = h.data();
          r.n_hits = w.b.n;
          // In two parts, for which the event must hold; or whole, as the hybrid's threads do.
          const bool parts = (dice >> 40) % 3 != 0;
          r.back = tracks.data();
          r.n_back = parts ? static_cast<int>(tracks.size()) / 2 : 0;
          r.last = false;
          if (parts) {
            s.give_branch(w.id, r);
            r.n_hits = 0;
          }
          r.back = tracks.data() + r.n_back;
          r.n_back = static_cast<int>(tracks.size()) - r.n_back;
          r.last = true;
          s.give_branch(w.id, r);
        } else {
          // An event's last tracks: this processor has no time for them after all and hands them back
          // as they were, state and all.
          BranchResult r;
          r.id = w.b.id;
          r.back = w.branch.data();
          r.n_back = w.b.n;
          s.give_branch(w.id, r);
        }
        w.b = Branch{};
        continue;
      }
      if (w.id >= 0 && static_cast<int>(dice % 100) < c.come_and_go) {
        s.detach(w.id);
        w.id = -1;
        moved = true;
        continue;
      }
      if (w.id < 0) {
        if (static_cast<int>(dice % 1000) < 10 * c.come_and_go) {
          w.id = s.attach(mask, Order{});
          moved = true;
        }
        continue;
      }
      Request r[2];
      int got = 0;
      if (s.take(w.id, r, 1 + static_cast<int>(dice >> 20 & 1), &got) == Answer::kOk) {
        w.held.assign(r, r + got);
        w.turns = c.serve_turns;
        moved = true;
        continue;
      }
      w.branch.resize(64);
      EventSlot want = kNoEvent;
      if (c.branches && !open.empty()) { want = open[(dice >> 30) % open.size()].slot; }
      if ((c.branches ? want != kNoEvent && dice % 64 == 0 : c.physics.host_one_in > 0)
          && s.take_branch(w.id, want, c.branches, w.branch.data(), 64, &w.b) == Answer::kOk) {
        w.turns = c.serve_turns;
        moved = true;
      }
    }
    EventDone d;
    if (s.event_done(kNoEvent, &d) == Answer::kOk) {
      moved = true;
      const auto o = std::find_if(open.begin(), open.end(),
                                  [&](const Open& x) { return x.slot == d.event; });
      double sums[2] = {0, 0};
      s.scores(d.event, sums, 2);
      // The rows say the same, each once; and `scores` never leaves one out without a word.
      std::vector<RowSum> rows;
      const Answer said = s.score_rows(d.event, &rows);
      double again[2] = {0, 0}, first = 0;
      std::size_t some = 0;
      for (const RowSum& r : rows) {
        if (r.row < 2) { again[r.row] += r.mev; }
      }
      for (double x : sums) { some += (x != 0) ? 1 : 0; }
      const bool short_said = c.sizes.adds == 0 || sums[1] == 0 || s.scores(d.event, &first, 1) == Answer::kRefused;
      if (said != Answer::kOk || rows.size() != some || again[0] != sums[0] || again[1] != sums[1] || !short_said) {
        out.why = "an event's rows are not its sums";
        return out;
      }
      int got = 0;
      while (s.drain_hits(d.event, hits.data(), static_cast<int>(hits.size()), &got) == Answer::kOk) {
        for (int i = 0; i < got; ++i) { o->hits += hits[static_cast<std::size_t>(i)].edep; }
      }
      const toy::Reference want = WalkEvent(c, o->number);
      if (sums[0] + o->hits != static_cast<double>(want.dose)
          || sums[1] != static_cast<double>(want.path)) {
        char text[160];
        std::snprintf(text, sizeof text, "dose %.0f, not %.0f; steps' sum %.0f, not %.0f",
                      sums[0] + o->hits, static_cast<double>(want.dose), sums[1],
                      static_cast<double>(want.path));
        out.why = text;
        return out;
      }
      s.close_event(d.event);
      open.erase(o);
      ++closed;
    }
    if (!table.fault.empty()) {
      out.why = table.fault;
      return out;
    }
    if (s.stop_reason().stop != Stop::kNone) {
      out.why = std::string("stopped: ") + s.stop_reason().text;
      return out;
    }
    idle = moved ? 0 : idle + 1;
    if (idle > 2000) {
      out.why = "stalled";
      if (g_talk) {
        std::printf("%s\n", s.loop().state().c_str());
        for (const Worker& w : workers) {
          std::printf("worker %d: holds %d reactions, a branch of %d\n", w.id,
                      static_cast<int>(w.held.size()), w.b.n);
        }
      }
      return out;
    }
  }
  s.pump();
  if (!table.empty()) { out.why = "the table is not empty after the last event"; }
  if (s.finish(&out.ledger) != Answer::kOk) { out.why = "finish refused"; }
  g_early += s.fetched_early();
  g_at_once += s.ended_at_once();
  g_events += c.events;
  if (out.why.empty() && !out.ledger.closes()) {
    out.why = "the ledger does not close\n" + ledger_text(out.ledger, config);
  }
  out.most_live = table.most_live_event;
  return out;
}

/// Random runs over everything that may differ: table far smaller than one shower, narrow queues, either
/// side or both, consumers that come and go, hits against a small buffer, tracks left to the host.
Case RandomCase(int i) {
  std::uint64_t h = toy::Mix(static_cast<std::uint64_t>(i) * 7919 + 5);
  const auto pick = [&](int n) {
    h = toy::Mix(h);
    return static_cast<int>(h % static_cast<std::uint64_t>(n));
  };
  Case c;
  c.seed = static_cast<std::uint64_t>(i) + 1;
  const int seats[] = {12, 24, 48, 96, 400, 4000};
  c.sizes.seats = seats[pick(6)];
  const int queue[] = {1, 4, 32, 256};
  c.sizes.queue = queue[pick(4)];
  if (c.sizes.seats > 1000) { c.sizes.queue = 256; }  // else thousands of beats for a slow toy
  c.physics.react_max = 10 + pick(50);
  c.tuning.max_device_products = c.physics.react_max + 1;
  c.sizes.staging = c.tuning.max_device_products * (1 + pick(3));
  c.tuning.thin = 1 + pick(20);
  c.tuning.launch_cap = 1000;
  c.tuning.ready_target = 1 + pick(200);
  c.tuning.admit_first = 1 + pick(8);
  c.tuning.react_age = 4;
  c.physics.wide_one_in = 20 + pick(400);
  c.physics.wide_max = 6 + pick(60);
  c.physics.react_one_in = 3 + pick(12);
  c.physics.max_children = 1 + pick(3);
  c.physics.host_one_in = pick(4) == 0 ? 10 + pick(60) : 0;
  c.physics.host_keeps = c.seed % 2 == 0;
  c.energy = 2000 + 1000 * pick(30);
  c.side = static_cast<Side>(pick(3));
  c.consumers = (c.side == Side::kDeviceOnly) ? 0 : 1 + pick(4);
  c.come_and_go = (c.side == Side::kShared && pick(2) == 0) ? 1 + pick(20) : 0;
  c.serve_turns = 1 + pick(8);
  c.hits = pick(3) == 0;
  if (c.hits) {
    c.sizes.hits = 1 + pick(64);
    c.host_hits = 1 + pick(64);
  }
  c.branches = c.physics.host_one_in == 0 && pick(3) == 0;
  if (pick(2) == 0) { c.tuning.working_set = 1 + pick(static_cast<int>(c.sizes.seats)); }
  if (pick(3) == 0) { c.sizes.adds = 4 + pick(pick(2) == 0 ? 12 : 400); }
  return c;
}

int g_runs = 240;

int CountFailures(const Rules& rules, const char* name, bool print) {
  int failed = 0;
  std::map<std::string, int> kinds;
  std::vector<Outcome_> all(static_cast<std::size_t>(g_runs));
  std::atomic<int> next{0};
  std::vector<std::thread> pool;
  for (int k = 0; k < 6; ++k) {
    pool.emplace_back([&] {
      for (int i = next++; i < g_runs; i = next++) {
        all[static_cast<std::size_t>(i)] = RunCase(RandomCase(i), rules);
      }
    });
  }
  for (std::thread& t : pool) { t.join(); }
  for (int i = 0; i < g_runs; ++i) {
    const Outcome_& r = all[static_cast<std::size_t>(i)];
    if (r.why.empty()) { continue; }
    ++failed;
    ++kinds[r.why.substr(0, 4) == "dose" ? std::string("wrong dose") : r.why];
    if (print && failed <= 5) { std::printf("    case %d: %s\n", i, r.why.c_str()); }
  }
  std::printf("  %-34s %4d of %d runs fail", name, failed, g_runs);
  for (const auto& k : kinds) { std::printf("; %d %s", k.second, k.first.substr(0, 60).c_str()); }
  std::printf("\n");
  std::fflush(stdout);
  return failed;
}

/// One event, most of whose steps end in a volume left to the host, against a table and queues of a few
/// places, and a caller that waits for room and for nothing else: P61's hang. "" when it finished.
std::string WaitsForRoomAlone(const Rules& rules) {
  Case c;
  c.physics.host_one_in = 2;
  c.sizes.seats = 12;
  c.sizes.queue = 2;
  c.tuning.max_device_products = c.physics.react_max + 1;
  c.primaries = 60;
  c.energy = 1000;
  Config config;
  config.open_events = 1;
  for (Side& s : config.side) { s = Side::kDeviceOnly; }
  toy::ToyTable table(c.physics, c.sizes, c.tuning, 1, c.seed);
  SeatService::Limits limits;
  limits.primaries = 4;
  limits.host_tracks = 4;
  SeatService s(table, config, c.tuning, limits, false, rules);
  const Consumer me = s.attach(bit(Work::kHostTrack), Order{});
  EventSlot e = kNoEvent;
  s.open_event(0, &e);
  std::vector<Track> taken(8), one, back;
  std::vector<Hit> hits;
  const auto serve = [&] {
    Branch b;
    if (s.take_branch(me, e, false, taken.data(), 8, &b) != Answer::kOk) { return false; }
    back.clear();
    hits.assign(static_cast<std::size_t>(b.n), Hit{});
    for (int i = 0; i < b.n; ++i) {
      HostSteps(taken[static_cast<std::size_t>(i)], &one, &hits[static_cast<std::size_t>(i)]);
      back.insert(back.end(), one.begin(), one.end());
    }
    BranchResult r;
    r.id = b.id;
    r.back = back.data();
    r.n_back = static_cast<int>(back.size());
    s.give_branch(me, r);
    return true;
  };
  int idle = 0, sent = 0;
  const char* why = "";
  while (sent < c.primaries) {
    Track t;
    t.pdg = (sent % 2 == 0) ? 2112 : 22;
    t.ekin = static_cast<double>(c.energy);
    t.serial = static_cast<std::uint64_t>(sent);
    int got = 0;
    bool moved = s.pump();
    if (s.submit(e, &t, 1, &got, &why) == Answer::kOk) {
      ++sent;
      moved = true;
    } else {
      WaitFor w;
      w.room = true;
      w.event = e;
      w.seconds = 0;
      if (s.wait(me, w) == Ready::kWork) { moved = serve() || moved; }
    }
    idle = moved ? 0 : idle + 1;
    if (idle > 1000) { return "hangs with " + std::to_string(sent) + " tracks submitted"; }
  }
  s.no_more_tracks(e);
  EventDone d;
  for (int turns = 0; s.event_done(e, &d) != Answer::kOk; ++turns) {
    s.pump();
    serve();
    if (turns > 1000000) { return "hangs after the last submission"; }
  }
  double sums[2];
  s.scores(e, sums, 2);
  return sums[1] == static_cast<double>(WalkEvent(c, 0).path) ? "" : "wrong steps";
}

/// `wait` reports what can be had: another event's host track is not this event's work.
bool WaitNamesTheEvent(const Rules& rules) {
  Case c;
  c.physics.host_one_in = 1;
  c.tuning.max_device_products = c.physics.react_max + 1;
  Config config;
  config.open_events = 2;
  toy::ToyTable table(c.physics, c.sizes, c.tuning, 2, c.seed);
  SeatService s(table, config, c.tuning, SeatService::Limits{}, false, rules);
  EventSlot a = kNoEvent, b = kNoEvent;
  std::thread([&] { s.open_event(0, &a); }).join();  // another thread's event
  s.open_event(1, &b);
  const Consumer me = s.attach(bit(Work::kHostTrack), Order{});
  Track t;
  t.pdg = 22;
  t.ekin = 500;
  int got = 0;
  const char* why = "";
  s.submit(a, &t, 1, &got, &why);
  for (int i = 0; i < 10; ++i) { s.pump(); }
  WaitFor w;
  w.work = bit(Work::kHostTrack);
  w.seconds = 0;
  w.event = a;
  const bool there = s.wait(me, w) == Ready::kWork;
  w.event = b;
  return there && s.wait(me, w) == Ready::kTimeout;
}

/// Showers recorded from Geant4 11.1.1: many of the same one at once through a table of `seats`, all on the
/// device and then all on the host.
void Recorded(const char* path, int events, ll seats) {
  toy::Tree tree;
  if (!tree.load(path)) {
    Check(false, (std::string("cannot read ") + path + " (run from the repository's root)").c_str());
    return;
  }
  toy::g_tree = &tree;
  for (Side side : {Side::kDeviceOnly, Side::kHostOnly}) {
    Case c;
    c.side = side;
    c.consumers = side == Side::kHostOnly ? 4 : 0;
    c.events = events;
    c.open = 4;
    c.primaries = 2;
    c.sizes.seats = seats;
    c.energy = tree.energy(0);
    c.tuning.max_device_products = 860;
    c.sizes.staging = 1000;
    c.sizes.queue = 64;
    c.tuning.react_age = 4;
    c.tuning.thin = std::min<ll>(64, seats / 8);
    const Outcome_ o = RunCase(c, Rules{});
    Check(o.why.empty(), (std::string(path) + ": " + o.why).c_str());
    std::printf("  %-24s %7d tracks a shower, %6lld seats, %s: %llu steps in %llu launches, %llu captains, "
                "reserve %llu\n", path, static_cast<int>(tree.node.size()), seats,
                side == Side::kHostOnly ? "host  " : "device",
                static_cast<unsigned long long>(o.ledger.steps),
                static_cast<unsigned long long>(o.ledger.launches),
                static_cast<unsigned long long>(o.ledger.captains),
                static_cast<unsigned long long>(o.ledger.peak_reserve));
    std::fflush(stdout);
  }
  toy::g_tree = nullptr;
}

/// A deep queue, one thread of 20 us a reaction and a card of 1 us, whose very first round takes half a second. How many the card ran.
ll CardsPart(const Rules& rules) {
  Case c;
  c.tuning.max_device_products = c.physics.react_max + 1;
  c.primaries = 400;
  Config config;
  config.open_events = 1;
  toy::ToyTable table(c.physics, c.sizes, c.tuning, 1, c.seed);
  table.first_round_seconds = 0.5;
  SeatService s(table, config, c.tuning, SeatService::Limits{}, false, rules);
  const Consumer me = s.attach(kAllReactions, Order{});
  EventSlot e = kNoEvent;
  s.open_event(0, &e);
  const char* why = "";
  std::vector<Track> products;
  EventDone d;
  WaitFor w;
  w.work = kAllReactions;
  w.seconds = 0;
  for (int sent = 0, turns = 0; turns < 1000000; ++turns) {
    if (sent < c.primaries) {
      Track t;
      t.pdg = 2112;
      t.ekin = static_cast<double>(c.energy);
      t.serial = static_cast<std::uint64_t>(sent);
      int got = 0;
      s.submit(e, &t, 1, &got, &why);
      sent += got;
      if (sent == c.primaries) { s.no_more_tracks(e); }
    }
    s.pump();
    Request r;
    int got = 0;
    if (turns % 4 == 0 && s.wait(me, w) == Ready::kWork && s.take(me, &r, 1, &got) == Answer::kOk) {
      Products p;
      HostReacts(c, r, &products, &p);
      const auto t0 = std::chrono::steady_clock::now();
      while (std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(20)) {}
      s.give(me, p);
    }
    if (sent == c.primaries && s.event_done(e, &d) == Answer::kOk) {
      std::printf("  a dear first round: %llu reactions by the card, %llu by the thread\n",
                  static_cast<unsigned long long>(table.books.queue[static_cast<int>(Work::kBertini)].by_device),
                  static_cast<unsigned long long>(table.books.queue[static_cast<int>(Work::kBertini)].by_host));
      return static_cast<ll>(table.books.queue[static_cast<int>(Work::kBertini)].by_device);
    }
  }
  return -1;
}

/// The only consumer attaches, lets requests be posted for it, takes none and leaves for good. The device
/// must get them back.
bool FinishesWithoutItsConsumer(const Rules& rules) {
  Case c;
  c.tuning.max_device_products = c.physics.react_max + 1;
  c.sizes.seats = 400;
  Config config;
  config.open_events = 1;
  toy::ToyTable table(c.physics, c.sizes, c.tuning, 1, c.seed);
  SeatService s(table, config, c.tuning, SeatService::Limits{}, false, rules);
  const Consumer me = s.attach(kAllReactions, Order{});
  EventSlot e = kNoEvent;
  s.open_event(0, &e);
  const char* why = "";
  for (int p = 0; p < c.primaries; ++p) {
    Track t;
    t.pdg = (p % 2 == 0) ? 2112 : 22;
    t.ekin = static_cast<double>(c.energy);
    t.serial = static_cast<std::uint64_t>(p);
    int got = 0;
    s.submit(e, &t, 1, &got, &why);
  }
  s.no_more_tracks(e);
  WaitFor w;
  w.work = kAllReactions;
  w.seconds = 0;
  for (int i = 0; i < 10000 && s.wait(me, w) != Ready::kWork; ++i) { s.pump(); }
  Check(s.wait(me, w) == Ready::kWork, "requests are posted for a consumer that waits");
  s.detach(me);
  EventDone d;
  for (int i = 0; i < 100000; ++i) {
    s.pump();
    if (s.event_done(e, &d) == Answer::kOk) {
      double sums[2];
      s.scores(e, sums, 2);
      return sums[1] == static_cast<double>(WalkEvent(c, 0).path);
    }
  }
  return false;
}

/// The same with real threads: `open` event threads that submit, serve and wait as the contract says, two
/// threads that only serve, and the loop on its own thread. No turn order is given, so it repeats
/// only in its doses.
void Threads() {
  Case c;
  c.physics.host_one_in = 40;
  c.sizes.seats = 200;
  c.sizes.queue = 16;
  c.tuning.max_device_products = c.physics.react_max + 1;
  c.events = 60;
  Config config;
  config.open_events = 4;
  toy::ToyTable table(c.physics, c.sizes, c.tuning, config.open_events, c.seed);
  SeatService::Limits limits;
  limits.primaries = 8;
  limits.host_tracks = 16;
  SeatService s(table, config, c.tuning, limits);
  std::atomic<int> next{0}, wrong{0}, spins{0};
  std::atomic<bool> over{false};
  const auto react = [&](Consumer me) {
    Request r;
    int got = 0;
    if (s.take(me, &r, 1, &got) != Answer::kOk) { return false; }
    std::vector<Track> products;
    Products p;
    HostReacts(c, r, &products, &p);
    s.give(me, p);
    return true;
  };
  const auto events = [&] {
    const Consumer me = s.attach(kAllReactions | bit(Work::kHostTrack), Order{});
    std::vector<Track> in(32), one, back;
    for (int ev = next++; ev < c.events; ev = next++) {
      EventSlot e = kNoEvent;
      while (s.open_event(static_cast<std::uint64_t>(ev), &e) == Answer::kNoRoomNow) {
        WaitFor slot;  // the last event's slot is free once the loop has cleared it
        slot.room = true;
        s.wait(me, slot);
      }
      const auto serve = [&] {
        Branch b;
        if (s.take_branch(me, e, false, in.data(), 32, &b) != Answer::kOk) { return react(me); }
        back.clear();
        for (int i = 0; i < b.n; ++i) {
          Hit h;
          HostSteps(in[static_cast<std::size_t>(i)], &one, &h);
          back.insert(back.end(), one.begin(), one.end());
        }
        BranchResult r;
        r.id = b.id;
        r.back = back.data();
        r.n_back = static_cast<int>(back.size());
        s.give_branch(me, r);
        return true;
      };
      const char* why = "";
      WaitFor w;
      w.event = e;
      w.work = kAllReactions;
      w.room = true;
      for (int p = 0; p < c.primaries;) {
        Track t;
        t.pdg = (p % 2 == 0) ? 2112 : 22;
        t.ekin = static_cast<double>(c.energy);
        t.serial = static_cast<std::uint64_t>(ev * c.primaries + p);
        int got = 0;
        s.submit(e, &t, 1, &got, &why);
        p += got;
        if (got == 0 && s.wait(me, w) == Ready::kWork && !serve()) { ++spins; }
      }
      s.no_more_tracks(e);
      w.room = false;
      EventDone d;
      while (s.event_done(e, &d) == Answer::kNothing) {
        if (s.wait(me, w) == Ready::kWork && !serve()) { ++spins; }
      }
      double sums[2] = {0, 0};
      s.scores(e, sums, 2);
      if (sums[1] != static_cast<double>(WalkEvent(c, ev).path)) { ++wrong; }
      s.close_event(e);
    }
    s.detach(me);
  };
  const auto servers = [&] {
    const Consumer me = s.attach(kAllReactions, Order{});
    WaitFor w;
    w.work = kAllReactions;
    w.seconds = 0.01;
    while (!over) {
      if (s.wait(me, w) == Ready::kWork) { react(me); }
    }
    s.detach(me);
  };
  std::vector<std::thread> t;
  for (int i = 0; i < config.open_events; ++i) { t.emplace_back(events); }
  std::thread a(servers), b(servers);
  for (std::thread& x : t) { x.join(); }
  over = true;
  a.join();
  b.join();
  Ledger l;
  Check(s.finish(&l) == Answer::kOk, "finish");
  Check(table.fault.empty(), table.fault.c_str());
  Check(wrong == 0, "every event right with real threads");
  Check(l.closes(), "the ledger closes with real threads");
  std::printf("  threads: %d events, %llu reactions on the host, %llu on the device, %d waits outrun\n",
              c.events, static_cast<unsigned long long>(l.queue[2].by_host),
              static_cast<unsigned long long>(l.queue[2].by_device), spins.load());
}

/// The loop's own thread beats again only while a beat has moved something, or when somebody calls. So with everything
/// submitted and nothing at the host, beats must follow one another until the event is done. How many runs stood still.
int StoodStill(const Rules& rules) {
  int still = 0;
  for (std::uint64_t seed = 1; seed <= 300; ++seed) {
    Case c;
    c.seed = seed;
    c.energy = 2000;
    c.sizes.seats = 60;
    c.sizes.queue = 256;
    c.tuning.max_device_products = c.physics.react_max + 1;
    Config config;
    config.open_events = 1;
    toy::ToyTable table(c.physics, c.sizes, c.tuning, 1, c.seed);
    SeatService s(table, config, c.tuning, SeatService::Limits{}, false, rules);
    EventSlot e = kNoEvent;
    s.open_event(seed, &e);
    for (int p = 0; p < 4; ++p) {
      Track t;
      t.pdg = 2112;
      t.ekin = static_cast<double>(c.energy);
      t.serial = static_cast<std::uint64_t>(p);
      int got = 0;
      const char* why = "";
      s.submit(e, &t, 1, &got, &why);
    }
    s.no_more_tracks(e);
    while (s.pump()) {}
    EventDone d;
    still += s.event_done(e, &d) == Answer::kOk ? 0 : 1;
    s.close_event(e);
  }
  return still;
}

/// SMALL EVENTS, one or two primaries each and hundreds of them open, is how a Geant4 program uses the engine. All that end in a beat are
/// asked for at once, whoever closes them gets the right sums in whatever order, and a slot goes from one event to the next without
/// one mistaken for the other. The number of times the table was asked, for each event; `callers` is the time outside the beats.
double ClosedTogether(int open, int events, double* seconds, double* callers) {
  Case c;
  c.primaries = 2;
  c.energy = 200;
  c.sizes.seats = 8 * open;
  c.sizes.queue = 4096;
  c.tuning.max_device_products = c.physics.react_max + 1;
  Config config;
  config.open_events = open;
  toy::ToyTable table(c.physics, c.sizes, c.tuning, open, c.seed);
  SeatService s(table, config, c.tuning, SeatService::Limits{}, false);
  std::vector<int> number(static_cast<std::size_t>(open), -1);
  int next = 0, closed = 0, wrong = 0;
  long long most = 0;
  double beats = 0;
  std::uint64_t dice = 7;
  const auto close = [&](const EventDone& d) {
    double sums[2] = {0, 0};
    const int ev = number[static_cast<std::size_t>(d.event)];
    wrong += s.scores(d.event, sums, 2) == Answer::kOk && d.event_user == static_cast<std::uint64_t>(ev) ? 0 : 1;
    if (seconds == nullptr) { wrong += sums[1] == static_cast<double>(WalkEvent(c, ev).path) ? 0 : 1; }
    EventDone again;
    wrong += s.event_done(d.event, &again) == Answer::kOk ? 1 : 0;  // told once
    s.close_event(d.event);
    number[static_cast<std::size_t>(d.event)] = -1;
    ++closed;
  };
  const auto t0 = std::chrono::steady_clock::now();
  for (int idle = 0; closed < events && idle < 1000;) {
    for (EventSlot e; next < events && s.open_event(static_cast<std::uint64_t>(next), &e) == Answer::kOk; ++next) {
      wrong += number[static_cast<std::size_t>(e)] < 0 ? 0 : 1;  // a slot still in use was given out
      number[static_cast<std::size_t>(e)] = next;
      for (int p = 0; p < c.primaries; ++p) {
        Track t;
        t.pdg = (p % 2 == 0) ? 2112 : 22;
        t.ekin = static_cast<double>(c.energy);
        t.serial = static_cast<std::uint64_t>(next * c.primaries + p);
        int got = 0;
        const char* why = "";
        s.submit(e, &t, 1, &got, &why);
        wrong += got == 1 ? 0 : 1;
      }
      s.no_more_tracks(e);
    }
    const long long calls = table.end_calls;
    const auto t1 = std::chrono::steady_clock::now();
    idle = s.pump() ? 0 : idle + 1;
    beats += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    most = std::max(most, table.end_calls - calls);
    EventDone d;
    dice
 = toy::Mix(dice);
    // Some by their slot, so that their entries in the list of the ended stay behind; the others as they come.
    for (int i = 0; i < open && seconds == nullptr; ++i) {
      if (number[static_cast<std::size_t>(i)] >= 0 && (dice >> (i % 61) & 1) != 0 && s.event_done(i, &d) == Answer::kOk) { close(d); }
    }
    while (s.event_done(kNoEvent, &d) == Answer::kOk) { close(d); }
  }
  if (seconds != nullptr) { *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
  if (callers != nullptr) { *callers = *seconds - beats; }
  Ledger l;
  Check(s.finish(&l) == Answer::kOk && l.closes(), "the ledger closes over many small events");
  Check(closed == events && wrong == 0, "many small events, each with its own sums");
  Check(most == 1, "the table is asked for the events that ended once in a beat");
  Check(table.fault.empty(), table.fault.c_str());
  return static_cast<double>(table.end_calls) / events;
}

/// The other side of the same rule. Nobody drains the hits, so in the end no step can be taken: the loop must go to sleep, not
/// turn for ever, and draining them must be enough for the run to end. How many runs were still turning.
int TurnedForNothing(const Rules& rules, int* unfinished) {
  int turning = 0;
  *unfinished = 0;
  for (std::uint64_t seed = 1; seed <= 300; ++seed) {
    Case c;
    c.seed = seed;
    c.energy = 200;
    c.sizes.seats = 60;
    c.sizes.queue = 256;
    c.sizes.hits = 2;
    c.physics.wide_one_in = 2;
    c.tuning.max_device_products = c.physics.react_max + 1;
    Config config;
    config.open_events = 1;
    config.scoring = Scoring::kHits;
    toy::ToyTable table(c.physics, c.sizes, c.tuning, 1, c.seed);
    table.score_hits = true;
    SeatService::Limits limits;
    limits.hits = 1;
    SeatService s(table, config, c.tuning, limits, false, rules);
    EventSlot e = kNoEvent;
    s.open_event(seed, &e);
    Track t;
    t.pdg = 2112;
    t.ekin = static_cast<double>(c.energy);
    int got = 0;
    const char* why = "";
    s.submit(e, &t, 1, &got, &why);
    s.no_more_tracks(e);
    EventDone d;
    bool done = false, turns = false;
    std::vector<Hit> h(64);
    for (int nap = 0; nap < 100000 && !done && !turns; ++nap) {
      int beats = 0;
      while (s.pump() && ++beats < 20000) {}
      turns = beats >= 20000;
      while (s.drain_hits(e, h.data(), 64, &got) == Answer::kOk) {}
      done = s.event_done(e, &d) == Answer::kOk;
    }
    turning += turns ? 1 : 0;
    *unfinished += done ? 0 : 1;
    s.close_event(e);
  }
  return turning;
}

/// A caller that keeps a request, and a beat that does not come back, are both named, again and again, and stop nothing.
struct SlowTable : toy::ToyTable {
  using toy::ToyTable::ToyTable;
  std::atomic<double> nap{0};
  void census(Census* c) override {
    const double s = nap.exchange(0);
    if (s > 0) { std::this_thread::sleep_for(std::chrono::duration<double>(s)); }
    toy::ToyTable::census(c);
  }
};
std::string Voice(double silence, int* about_caller, int* about_beat) {
  Case c;
  c.physics.host_one_in = 1;
  c.tuning.max_device_products = c.physics.react_max + 1;
  Config config;
  config.open_events = 1;
  SlowTable table(c.physics, c.sizes, c.tuning, 1, c.seed);
  SeatService::Limits limits;
  limits.silence = silence;
  SeatService s(table, config, c.tuning, limits);
  EventSlot e = kNoEvent;
  s.open_event(17, &e);
  const Consumer me = s.attach(bit(Work::kHostTrack), Order{});
  Track t;
  t.pdg = 22;
  t.ekin = 500;
  int got = 0;
  const char* why = "";
  s.submit(e, &t, 1, &got, &why);
  Track out;
  Branch b;
  while (s.take_branch(me, e, false, &out, 1, &b) != Answer::kOk) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
  std::this_thread::sleep_for(std::chrono::milliseconds(350));
  const std::string word = s.last_word(about_caller);
  BranchResult r;
  r.id = b.id;
  s.give_branch(me, r);
  // A second track, so that there is a round to wait for: the event itself would end without one now.
  table.nap = 0.35;
  s.submit(e, &t, 1, &got, &why);
  while (s.take_branch(me, e, false, &out, 1, &b) != Answer::kOk) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
  r.id = b.id;
  s.give_branch(me, r);
  s.no_more_tracks(e);
  EventDone d;
  while (s.event_done(e, &d) != Answer::kOk) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
  int all = 0;
  const std::string last = s.last_word(&all);
  *about_beat = all - *about_caller;
  return word + " | " + last;
}

/// A caller that forgot to say that its event is complete, and waits for it: nobody is at fault that the other two words name.
std::string Forgotten(double silence) {
  Case c;
  Config config;
  config.open_events = 1;
  toy::ToyTable table(c.physics, c.sizes, c.tuning, 1, c.seed);
  SeatService::Limits limits;
  limits.silence = silence;
  SeatService s(table, config, c.tuning, limits);
  EventSlot e = kNoEvent;
  s.open_event(17, &e);
  s.attach(0u, Order{});
  WaitFor w;
  w.event = e;
  w.seconds = 0.3;
  s.wait(0, w);
  s.no_more_tracks(e);
  int times = 0;
  const std::string word = s.last_word(&times);
  EventDone d;
  while (s.event_done(e, &d) != Answer::kOk) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
  return word;
}

/// `seats callers <threads> <events ahead> <us of the card a beat> <us of a caller's own work an event> [late]`: what the callers' threads
/// cost the loop's, with G4GPU_LOOP_PROFILE=1. The table waits for its card as the driver does, on the processor.
struct BusyCard : toy::ToyTable {
  using toy::ToyTable::ToyTable;
  double us = 0;
  static void work(double us) {
    const auto t = std::chrono::steady_clock::now();
    while (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() < us) {}
  }
  void census(Census* c) override {
    work(us);
    toy::ToyTable::census(c);
  }
};
void Callers(int threads, int ahead, double card_us, double own_us, const Rules& rules) {
  Case c;
  c.energy = 60;
  c.sizes.seats = 60000;
  // The engine's queues have 131,072 places. With the toy's usual 64 no more than 64 steps fitted into a launch, and that was measured.
  c.sizes.queue = c.sizes.staging = 1 << 16;
  c.physics.host_one_in = 8;
  Config config;
  config.open_events = threads * (1 + ahead);
  BusyCard table(c.physics, c.sizes, c.tuning, config.open_events, c.seed);
  table.us = card_us;
  SeatService s(table, config, c.tuning, SeatService::Limits{}, true, rules);
  std::atomic<std::uint64_t> next{0};
  std::atomic<bool> enough{false};
  std::atomic<long long> done{0};
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<std::thread> t;
  for (int k = 0; k < threads; ++k) {
    t.emplace_back([&] {
      const Consumer me = s.attach(bit(Work::kHostTrack), Order{});
      std::deque<EventSlot> mine;
      for (;;) {
        while (static_cast<int>(mine.size()) < 1 + ahead && !enough) {
          EventSlot e = kNoEvent;
          const std::uint64_t n = next++;
          while (s.open_event(n, &e) != Answer::kOk) { std::this_thread::yield(); }
          Track p;
          p.pdg = 22;
          p.ekin = static_cast<double>(c.energy);
          p.serial = n;
          int got = 0;
          const char* why = "";
          while (s.submit(e, &p, 1, &got, &why) != Answer::kOk || got == 0) { std::this_thread::yield(); }
          mine.push_back(e);
        }
        if (mine.empty()) { break; }
        const EventSlot e = mine.front();
        mine.pop_front();
        s.no_more_tracks(e);  // at its turn, as the hybrid does
        WaitFor w;
        w.event = e;
        w.work = bit(Work::kHostTrack);
        EventDone d;
        while (s.event_done(e, &d) != Answer::kOk) {
          Track in[16];
          Branch b;
          if (s.wait(me, w) == Ready::kWork && s.take_branch(me, e, false, in, 16, &b) == Answer::kOk) {
            BranchResult r;  // its tracks end at the host
            r.id = b.id;
            s.give_branch(me, r);
          }
        }
        s.close_event(e);
        ++done;
        BusyCard::work(own_us);
      }
      s.detach(me);
    });
  }
  std::this_thread::sleep_for(std::chrono::seconds(4));
  enough = true;
  for (std::thread& x : t) { x.join(); }
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  Ledger l;
  Check(s.finish(&l) == Answer::kOk && l.closes(), "the ledger closes");
  std::printf("%d threads, %d events ahead of each: %.0f events/s, %.1f tracks a launch\n", threads, ahead,
              static_cast<double>(done) / sec, static_cast<double>(l.steps) / static_cast<double>(std::max<std::uint64_t>(1, l.launches)));
}

/// A table that breaks: after `at` beats, or at the first one that finds a captain at work when `at` is negative.
struct BreakingTable : toy::ToyTable {
  using toy::ToyTable::ToyTable;
  int at = 0;
  mutable int beats = 0;
  bool captain = false, throws = false;
  mutable std::atomic<bool> broke{false};
  CaptainStep captain_step(int seat, const int* grants, int n) override {
    captain = true;
    return toy::ToyTable::captain_step(seat, grants, n);
  }
  void census(Census* c) override {
    ++beats;
    if (throws && at >= 0 && beats > at) {
      broke = true;
      throw std::runtime_error("the table threw as asked");
    }
    toy::ToyTable::census(c);
  }
  const char* broken() const override {
    if (throws || (at >= 0 ? beats <= at : !captain)) { return nullptr; }
    broke = true;
    return "the table broke as asked";
  }
};

/// Books with a table by event are seen, and books without the field are not taken for one.
void EventTableIsSeen() {
  struct Rows {
    double* score = nullptr;
  } rows;
  struct Sums {
    const Rows* by_event = nullptr;
  } sums;
  Check(event_table_of(rows, 0) == nullptr && event_table_of(sums, 0) == nullptr, "score rows are no table by event");
  sums.by_event = &rows;
  Check(event_table_of(sums, 0) == &rows, "a table by event is seen, and the seats refuse it");
}

/// A sum that is not a number is found when an event's scores are read, after the last beat that touched it: the event must
/// not be handed out, not even until the next beat finds the table broken.
struct BadSum : toy::ToyTable {
  using toy::ToyTable::ToyTable;
  bool bad = false;
  void scores(EventSlot e, double* out) override {
    toy::ToyTable::scores(e, out);
    bad = true;
  }
  const char* broken() const override { return bad ? "a sum is not a number" : toy::ToyTable::broken(); }
};
void SumsAreLookedAt(toy::ll adds) {
  Case c;
  c.sizes.adds = adds;
  Config config;
  config.open_events = 1;
  for (Side& s : config.side) { s = Side::kDeviceOnly; }
  BadSum table(c.physics, c.sizes, c.tuning, 1, c.seed);
  SeatService s(table, config, c.tuning, SeatService::Limits{}, false);
  EventSlot e = kNoEvent;
  s.open_event(17, &e);
  Track t;
  t.pdg = 22;
  t.ekin = 100;
  int got = 0;
  const char* why = "";
  s.submit(e, &t, 1, &got, &why);
  s.no_more_tracks(e);
  EventDone d;
  Answer a = Answer::kNothing;
  for (int beat = 0; beat < 100000 && a == Answer::kNothing; ++beat) {
    s.pump();
    a = s.event_done(e, &d);
  }
  Check(a == Answer::kFinished && s.stop_reason().event_user == 17 && std::string(s.stop_reason().text) == "a sum is not a number",
        "an event whose sum is not a number stops the run and is not handed out");
}

/// The engine fails in beat `at` while callers wait as the hybrid's threads do: each stays in its loop until its event
/// is done or the service says that the run is over, and asks nothing else. All must be out within seconds.
/// Returns how many were not, or -1 when nothing broke. `beats` tells a caller how long the run is.
int LeftWaiting(const Rules& rules, int at, bool throws, int primaries, bool consumer, int* beats) {
  Case c;
  c.physics.host_one_in = 4;  // so that some always lie at the host
  c.energy = 2000;
  c.sizes.seats = primaries > 1 ? 2000 : 60;
  c.sizes.queue = 256;
  c.tuning.max_device_products = c.physics.react_max + 1;
  Config config;
  config.open_events = 4;
  for (Side& s : config.side) { s = consumer ? Side::kShared : Side::kDeviceOnly; }
  BreakingTable table(c.physics, c.sizes, c.tuning, config.open_events, c.seed);
  table.at = at;
  table.throws = throws;
  SeatService::Limits limits;
  limits.primaries = 8;
  SeatService s(table, config, c.tuning, limits, true, rules);
  std::atomic<int> out{0}, told{0};
  std::atomic<bool> give_up{false};
  const auto event = [&](int ev) {
    const Consumer me = s.attach((consumer ? kAllReactions : 0u) | bit(Work::kHostTrack), Order{});
    std::vector<Track> in(32), one, back, products;
    const auto serve = [&] {
      if (primaries > 1) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }  // work piles up
      Branch b;
      if (s.take_branch(me, ev, false, in.data(), 32, &b) == Answer::kOk) {
        back.clear();
        for (int i = 0; i < b.n; ++i) {
          Hit h;
          HostSteps(in[static_cast<std::size_t>(i)], &one, &h);
          back.insert(back.end(), one.begin(), one.end());
        }
        BranchResult r;
        r.id = b.id;
        r.back = back.data();
        r.n_back = static_cast<int>(back.size());
        s.give_branch(me, r);
        return;
      }
      Request r;
      int got = 0;
      if (s.take(me, &r, 1, &got) == Answer::kOk && got > 0) {
        Products p;
        HostReacts(c, r, &products, &p);
        s.give(me, p);
      }
    };
    WaitFor w;
    w.event = ev;
    w.work = (consumer ? kAllReactions : 0u) | bit(Work::kHostTrack);
    bool over = false;
    for (int p = 0; p < primaries && !over && !give_up;) {
      Track t;
      t.pdg = (p % 2 == 0) ? 2112 : 22;
      t.ekin = static_cast<double>(c.energy);
      t.serial = static_cast<std::uint64_t>(ev * primaries + p);
      int got = 0;
      const char* why = "";
      over = s.submit(ev, &t, 1, &got, &why) == Answer::kFinished;
      p += got;
      if (over || got > 0) { continue; }
      w.room = true;
      const Ready r = s.wait(me, w);
      over = r == Ready::kFinished;
      if (r == Ready::kWork) { serve(); }
    }
    s.no_more_tracks(ev);
    w.room = false;
    while (!over && !give_up) {
      const Ready r = s.wait(me, w);
      if (r == Ready::kWork) { serve(); }
      over = r == Ready::kFinished;
      EventDone d;
      if (r == Ready::kEvent && s.event_done(ev, &d) == Answer::kOk) {
        s.close_event(ev);
        break;
      }
    }
    told += over ? 1 : 0;
    ++out;
    s.detach(me);
  };
  std::vector<std::thread> t;
  for (int i = 0; i < config.open_events; ++i) {
    EventSlot e = kNoEvent;
    s.open_event(static_cast<std::uint64_t>(i), &e);
    t.emplace_back(event, e);
  }
  const auto t0 = std::chrono::steady_clock::now();
  const auto seconds = [&] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };
  while (out < config.open_events && seconds() < (rules.stop_comes_first ? 20 : 2)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  if (g_talk) { std::printf("  %d primaries, broken at %d of %d beats: %.2f s, %d out\n", primaries, at, table.beats, seconds(), out.load()); if (out < 4) { std::printf("  %s\n", s.loop().state().c_str()); } }
  const int left = config.open_events - out;
  give_up = true;
  Ledger l;
  const Answer a = s.finish(&l);
  for (std::thread& x : t) { x.join(); }
  if (beats != nullptr) { *beats = table.beats; }
  if (left > 0 || !table.broke) { return left > 0 ? left : -1; }
  const char* text = throws ? "the table threw as asked" : "the table broke as asked";
  Check(a != Answer::kOk && std::string(s.stop_reason().text) == text, "the run ends with the table's own words");
  return 0;
}

/// The first beat, a quarter and half of the run, near its end, and the first beat with a captain; one primary an event
/// and 60; a table that says it is broken and one that throws; with and without threads that serve.
void StopsWakeEverybody() {
  int runs = 0, broke = 0, stuck = 0;
  Rules old;
  old.stop_comes_first = false;
  for (int primaries : {1, 60}) {
    for (int serve = 0; serve < 2; ++serve) {
      int beats = 0;
      Check(LeftWaiting(Rules{}, 1 << 30, false, primaries, serve != 0, &beats) == -1, "the unbroken run completes");
      for (int at : {0, 1, beats / 4, beats / 2, beats * 9 / 10, -1}) {
        for (int throws = 0; throws < (at < 0 ? 1 : 2); ++throws) {
          const int left = LeftWaiting(Rules{}, at, throws != 0, primaries, serve != 0, nullptr);
          ++runs;
          broke += left == 0 ? 1 : 0;
          if (left > 0) {
            std::printf("  %d threads left waiting: beat %d of %d, %d primaries\n", left, at, beats, primaries);
            ++g_fails;
          }
        }
      }
      for (int at : {beats / 4, beats / 2, beats * 3 / 4}) {
        if (primaries > 1) { stuck += LeftWaiting(old, at, false, primaries, serve != 0, nullptr) > 0 ? 1 : 0; }
      }
    }
  }
  std::printf("  the table broke in %d of %d runs and every caller was out; as it was, threads stayed in %d of 6\n",
              broke, runs, stuck);
  Check(broke >= runs - 4, "nearly every run was broken before its end");
  Check(stuck > 0, "with work reported before the stop, threads go round for ever");
}

/// The one endless thing left: a track that gets nowhere. It is named and ended, its energy is counted, and everything else of the run
/// comes out as if it had not been there. `pdg` as in toy::StepTrack. With few seats it is the captain's, or sits in a reserve seat.
/// True when the events ended within `beats`.
bool StuckRun(std::int32_t pdg, int each, ll seats, long long beats, std::uint64_t abandoned, const Rules& rules, bool* captain) {
  Case c;
  c.sizes.seats = seats;
  c.tuning.watch_beats = 500;
  Config config;
  config.open_events = 2;
  config.stuck_steps = 1000;
  toy::ToyTable table(c.physics, c.sizes, c.tuning, config.open_events, c.seed);
  SeatService s(table, config, c.tuning, SeatService::Limits{}, false, rules);
  for (int ev = 0; ev < 2; ++ev) {
    EventSlot e = kNoEvent;
    s.open_event(static_cast<std::uint64_t>(ev), &e);
    for (int p = 0; p < each + 3; ++p) {
      Track t;
      t.pdg = p < each ? pdg : 22;
      t.ekin = p < each ? 5 : 2000;
      t.pos[0] = 40.57, t.pos[1] = 69.7825, t.pos[2] = 99.565;
      t.serial = static_cast<std::uint64_t>(ev * (each + 3) + p);
      int got = 0;
      const char* why = "";
      s.submit(e, &t, 1, &got, &why);
      Check(got == 1, "the table takes the stuck track");
    }
    s.no_more_tracks(e);
  }
  int closed = 0;
  bool right = true;
  for (long long i = 0; i < beats && closed < 2 && s.stop_reason().stop == Stop::kNone; ++i) {
    s.pump();
    EventDone d;
    while (s.event_done(kNoEvent, &d) == Answer::kOk) {
      double sums[2] = {0, 0};
      s.scores(d.event, sums, 2);
      toy::Reference r;  // what is not stuck
      for (int p = 0; p < 3; ++p) {
        toy::Walk(c.physics, 22, 2000, toy::PrimaryKey(c.seed, d.event_user * static_cast<std::uint64_t>(each + 3) + each + p), &r);
      }
      right = right && sums[0] == static_cast<double>(r.dose) + (pdg == 97 || pdg == 96 ? 5.0 * each : 0.0);
      s.close_event(d.event);
      ++closed;
    }
  }
  if (closed < 2) { return false; }
  Ledger l;
  Check(s.finish(&l) == Answer::kOk && l.closes(), "the ledger closes over abandoned tracks");
  Check(right, "the doses are those of everything that was not stuck");
  Check(l.abandoned == abandoned, "exactly the tracks that get nowhere are ended");
  Check(l.abandoned_mev == static_cast<double>(abandoned) * (pdg == 96 ? 1 : 5), "and their energy is counted");
  Check((ledger_text(l, config).find("ABANDONED") != std::string::npos) == (abandoned > 0), "the ledger's text says so");
  Check(table.empty() && table.fault.empty(), table.fault.c_str());
  if (captain != nullptr) { *captain = l.captains > 0; }
  return true;
}
void Stuck() {
  bool captain = false;
  Check(StuckRun(99, 2, 4000, 20000, 4, Rules{}, &captain) && !captain, "a track that stands still is ended");
  Check(StuckRun(98, 2, 4000, 20000, 4, Rules{}, &captain) && !captain, "one that creeps by the push alone is ended");
  Check(StuckRun(97, 2, 4000, 80000, 0, Rules{}, &captain) && !captain, "one that gets somewhere, however slowly, goes on to its end");
  Check(StuckRun(98, 20, 6, 80000, 40, Rules{}, &captain) && captain, "and in a full table, where the captain steps them");
  Check(StuckRun(96, 20, 6, 80000, 40, Rules{}, &captain) && captain, "and where they sit in the reserve above their parent");
  Check(StuckRun(99, 1100, 4000, 40000, 2200, Rules{}, &captain), "and when more are stuck than one look lists");
}

/// Lowest energy first above half full is there for speed: the run ends without it, one captain step at a
/// time. The same runs with and without, on tables far smaller than a shower.
void EnergyOrder() {
  long long launches[2] = {0, 0}, captain[2] = {0, 0};
  for (int on = 0; on < 2; ++on) {
    for (int i = 0; i < 12; ++i) {
      Case c;
      c.seed = static_cast<std::uint64_t>(i) + 1;
      c.sizes.seats = 600;
      c.energy = 400000;
      c.events = 2;
      c.physics.keep = 0.3;
      c.physics.max_children = 3;
      c.tuning.max_device_products = c.physics.react_max + 1;
      Rules r;
      r.lowest_energy_first = on == 1;
      const Outcome_ o = RunCase(c, r);
      Check(o.why.empty(), "either order gives the exact doses");
      launches[on] += static_cast<long long>(o.ledger.launches);
      captain[on] += static_cast<long long>(o.ledger.captain_steps);
    }
  }
  std::printf("  highest energy first: %lld launches, %lld captain steps; lowest first when half full: "
              "%lld and %lld\n", launches[0], captain[0], launches[1], captain[1]);
  Check(launches[1] < launches[0], "the energy order pays");
}

/// The split of a shared queue in virtual time: `threads` threads take one reaction after another, the
/// device takes what `split_reactions` gives it, in rounds that cannot be called back. `n[k]` reactions
/// of each kind, all waiting at the start. Returns the time the last one ends.
struct SplitCase {
  int threads;
  double host, fixed, each;  ///< seconds: one on a thread; a device round and one more in it
  ll n[kNumWork];
  std::uint32_t device_may;  ///< kinds the device may take
  double host_ion = 0, each_ion = 0;  ///< the light-ion kind's, where it is not the same
  double on_host(int k) const { return (k == int(Work::kLightIon) && host_ion > 0) ? host_ion : host; }
  double on_device(int k) const { return (k == int(Work::kLightIon) && each_ion > 0) ? each_ion : each; }
};
double SplitTime(const SplitCase& c, bool device, ll* taken, bool set_out_ahead = true, bool rank = true) {
  Work device_order[kNumReactions];
  std::copy(kDeviceOrder, kDeviceOrder + kNumReactions, device_order);
  Order pull;
  double ratio[kNumWork] = {};
  ll table[kNumWork], posted[kNumWork] = {};
  QueueState q[kNumWork];
  for (int k = 0; k < kNumWork; ++k) { table[k] = c.n[k]; }
  std::vector<double> until(static_cast<std::size_t>(c.threads), 0.0);
  double now = 0, end = 0, busy_until = 0, host_one[kNumWork] = {}, last[kNumWork] = {}, took[kNumWork] = {};
  for (int k = 0; k < kNumWork; ++k) { taken[k] = 0; }
  for (;;) {
    ll left = 0;
    if (busy_until <= now) {  // the loop's thread is free: a beat
      for (int k = 0; k < kNumWork; ++k) {
        q[k].waiting = table[k];
        q[k].posted = posted[k];
        q[k].servers = c.threads;
        q[k].host_one = host_one[k];
        q[k].retry = now - last[k] > 100 * took[k];
        q[k].width = 4096;
        q[k].shared = device && ((c.device_may >> k) & 1u);
        if (rank && q[k].shared && host_one[k] > 0) { ratio[k] = q[k].cost.of_one() / host_one[k]; }
      }
      rank_kinds(device_order, kNumReactions, ratio, false);
      ll share[kNumWork], ahead[kNumWork];
      split_reactions(q, device_order, false, share, ahead);
      for (int k = 0; k < kNumWork; ++k) {
        const ll most = set_out_ahead ? std::max<ll>(2LL * c.threads, std::min<ll>(ahead[k], 16384))
                                      : 2LL * c.threads;
        const ll give = std::min(table[k] - share[k], std::max<ll>(0, most - posted[k]));
        table[k] -= give;
        posted[k] += give;
        if (share[k] <= 0) { continue; }
        const double s = c.fixed + c.on_device(k) * static_cast<double>(share[k]);
        table[k] -= share[k];
        taken[k] += share[k];
        q[k].cost.add(share[k], s);
        busy_until = std::max(busy_until, now) + s;
        last[k] = busy_until;
        took[k] = s;
        end = std::max(end, busy_until);
      }
    }
    for (double& u : until) {
      if (u > now) { continue; }
      rank_kinds(pull.first_to_last, kNumWork, ratio, true);
      for (Work w : pull.first_to_last) {
        const int k = static_cast<int>(w);
        if (posted[k] == 0) { continue; }
        --posted[k];
        u = now + c.on_host(k);
        host_one[k] = c.on_host(k);
        end = std::max(end, u);
        break;
      }
    }
    for (int k = 0; k < kNumWork; ++k) { left += table[k] + posted[k]; }
    if (left == 0) { return end; }
    double next = 1e300;
    for (double u : until) { if (u > now) { next = std::min(next, u); } }
    if (busy_until > now) { next = std::min(next, busy_until); }
    now = next;
  }
}
void Split() {
  const std::uint32_t both = bit(Work::kBinary) | bit(Work::kLightIon);
  const SplitCase cases[] = {
      // P61's cases (hybrid/tests/test_board.cc): a fast device, then beside three thread-only kinds
      {1, 5e-3, 20e-3, 0.5e-3, {4000, 4000}, both},
      {4, 5e-3, 20e-3, 0.5e-3, {40000, 40000}, both},
      {10, 5e-3, 20e-3, 0.5e-3, {40000, 40000}, both},
      {10, 5e-3, 20e-3, 0.5e-3, {20000, 20000, 20000, 20000, 20000}, both},
      {4, 5e-3, 200e-3, 0.5e-3, {200, 0}, both},        // little work, a dear round
      {10, 5e-3, 200e-3, 20e-3, {40000, 40000}, both},  // the device is slower than the threads
      {10, 5e-3, 20e-3, 0.5e-3, {0, 0, 40000}, both},   // nothing for the device
  };
  for (const SplitCase& c : cases) {
    ll total = 0, may = 0, taken[kNumWork], none[kNumWork];
    for (int k = 0; k < kNumWork; ++k) {
      total += c.n[k];
      if ((c.device_may >> k) & 1u) { may += c.n[k]; }
    }
    const double alone = SplitTime(c, false, none);
    const double t = SplitTime(c, true, taken);
    // The best any split could do with these rates, the device's rounds at full width.
    const double h = c.host / c.threads, d = c.each + c.fixed / 4096;
    const double best = std::max(static_cast<double>(total) * h * d / (h + d),
                                 static_cast<double>(total - may) * h);
    std::printf("  split: %2d threads at %.1f ms, device %3.0f ms + %4.1f ms each: %7.2f s, best %7.2f, the "
                "threads alone %7.2f; %lld of %lld to the device\n", c.threads, 1e3 * c.host, 1e3 * c.fixed,
                1e3 * c.each, t, best, alone, taken[0] + taken[1], total);
    // What a round costs is learnt from one probe of each kind, and from nothing else.
    int kinds = 0;
    for (int k = 0; k < kNumWork; ++k) { kinds += (((c.device_may >> k) & 1u) && c.n[k] > 0) ? 1 : 0; }
    const double probes = kinds * (2 * c.fixed + c.each * static_cast<double>(kProbe + kGrow * kProbe));
    Check(t <= 1.02 * alone + probes, "sharing costs the threads no more than its probes");
    Check(t <= 1.15 * best + probes || t <= 1.02 * alone + probes, "the split comes near what the rates allow");
  }
  ll taken[kNumWork];
  // C12 at 1 GeV/n in water (docs/RISK.md V921): Binary 98 us on the card and 0.55 ms on a thread, light-ion
  // 68 us and 1.42 ms. The given order sends the threads to the light-ion queue first.
  const SplitCase c12 = {10, 0.55e-3, 0, 98e-6, {500000, 500000}, both, 1.42e-3, 68e-6};
  const double fixed_order = SplitTime(c12, true, taken, true, false);
  const double ranked = SplitTime(c12, true, taken);
  std::printf("  split: C12 at 1 GeV/n, light-ion first %.2f s, by measured advantage %.2f s of 31.9 at best, the card alone "
              "%.2f\n", fixed_order, ranked, 500000 * 166e-6);
  Check(ranked < 1.15 * 31.9, "near the best there is, 31.9 s: the kind the card does worst goes to the threads");
  Order o;
  double r[kNumWork] = {};
  r[int(Work::kLightIon)] = 0.10;
  r[int(Work::kBinary)] = 0.12;  // within a quarter: stays where it is
  rank_kinds(o.first_to_last, kNumWork, r, true);
  Check(o.first_to_last[0] == Work::kLightIon, "a small difference does not turn the order");
  r[int(Work::kBinary)] = 0.13;
  rank_kinds(o.first_to_last, kNumWork, r, true);
  Check(o.first_to_last[0] == Work::kBinary && o.first_to_last[1] == Work::kBertini
            && o.first_to_last[6] == Work::kLightIon, "a clear one does, and the unmeasured stay put");
  const double dry = SplitTime(cases[2], true, taken, false), fed = SplitTime(cases[2], true, taken);
  std::printf("  split: with two requests a thread set out and no more, %.2f s instead of %.2f\n", dry, fed);
  Check(dry > 1.5 * fed, "threads that are not given their work before a round run dry");
}

/// A caller that gives back tracks without end while the table has no room for them: every container has a
/// limit, so it is stopped by name. Returns the most tracks that were waiting.
bool FloodIsStopped(const Rules& rules, ll limit, ll* given) {
  Case c;
  c.physics.host_one_in = 1;
  c.tuning.max_device_products = c.physics.react_max + 1;
  Config config;
  config.open_events = 1;
  toy::ToyTable table(c.physics, c.sizes, c.tuning, 1, c.seed);
  SeatService::Limits limits;
  limits.answers_most = limit;
  SeatService s(table, config, c.tuning, limits, false, rules);
  EventSlot e = kNoEvent;
  s.open_event(3, &e);
  const Consumer me = s.attach(bit(Work::kHostTrack), Order{});
  Track t;
  t.pdg = 22;
  t.ekin = 500;
  int got = 0;
  const char* why = "";
  s.submit(e, &t, 1, &got, &why);
  Track out;
  Branch b;
  for (int i = 0; i < 100 && s.take_branch(me, e, false, &out, 1, &b) != Answer::kOk; ++i) { s.pump(); }
  const std::vector<Track> many(1000, out);
  BranchResult r;
  r.id = b.id;
  r.back = many.data();
  r.n_back = 1000;
  r.last = false;
  *given = 0;
  while (*given < 20 * limit && s.give_branch(me, r) == Answer::kOk) { *given += 1000; }
  if (s.stop_reason().stop != Stop::kHostFull) { return false; }
  // After a stop nothing is set out or taken in again.
  for (int i = 0; i < 100; ++i) {
    if (s.pump() || s.give_branch(me, r) != Answer::kFinished) { return false; }
  }
  return s.stop_reason().event_user == 3;
}


/// `take_branch` and `wait` without a name: a thread with events open gets its own tracks, though another's event has the lower slot, and
/// one without gets anybody's. Asked for by name for each event of a thread that has sent 1,000 ahead, they cost it 2 ms an event (V919).
bool UnnamedIsOnesOwn() {
  Case c;
  c.physics.host_one_in = 1;
  c.tuning.max_device_products = c.physics.react_max + 1;
  Config config;
  config.open_events = 3;
  toy::ToyTable table(c.physics, c.sizes, c.tuning, 3, c.seed);
  SeatService s(table, config, c.tuning, SeatService::Limits{}, false, Rules{});
  const Consumer me = s.attach(bit(Work::kHostTrack), Order{});
  const WaitFor any{bit(Work::kHostTrack), false, kNoEvent, 0.0};
  const auto one = [&](EventSlot* e) {
    s.open_event(3, e);
    Track t;
    t.pdg = 22;
    t.ekin = 500;
    int got = 0;
    const char* why = "";
    s.submit(*e, &t, 1, &got, &why);
    for (int i = 0; i < 200; ++i) { s.pump(); }
  };
  EventSlot first = kNoEvent, second = kNoEvent;
  Track out[8];
  Branch b;
  one(&first);
  bool right = true;
  std::thread([&] {
    EventSlot empty = kNoEvent;
    s.open_event(4, &empty);
    right = right && s.wait(me, any) == Ready::kTimeout && s.take_branch(me, kNoEvent, false, out, 8, &b) == Answer::kNothing;
    one(&second);
    right = right && second > first && s.wait(me, any) == Ready::kWork && s.take_branch(me, kNoEvent, false, out, 8, &b) == Answer::kOk
            && b.event == second;
  }).join();
  std::thread([&] {
    right = right && s.wait(me, any) == Ready::kWork && s.take_branch(me, kNoEvent, false, out, 8, &b) == Answer::kOk && b.event == first
            && s.wait(me, any) == Ready::kTimeout;
  }).join();
  return right;
}

void Waiting() {
  Check(UnnamedIsOnesOwn(), "without a name a thread gets the tracks of its own events");
  for (ll seats : {16LL, 200LL, 4000LL}) {
    Recorded("tests/data/e1gev_pb.tree", 8, seats);
    Recorded("tests/data/n1_pb.tree", 8, seats);
    Recorded("tests/data/p10_pb.tree", 4, seats);
  }
  EnergyOrder();
  Check(FinishesWithoutItsConsumer(Rules{}), "requests nobody is left to take go back to the device");
  {
    Rules priced;
    priced.first_round_is_not_a_price = false;
    const ll part = CardsPart(Rules{});
    Check(part > 1000, "the card gets its part after a first round that loaded its kernels");
    const ll with = CardsPart(priced);
    Check(with >= 0 && 5 * with < part, "with the loading taken for the price of a round it does not");
  }
  Rules f;
  f.recall_on_detach = false;
  Check(!FinishesWithoutItsConsumer(f), "without the recall the event never ends");
  {
    Rules sleepy;
    sleepy.captain_wanted_moves = false;
    const int with = StoodStill(Rules{}), without = StoodStill(sleepy);
    std::printf("  stood still with nobody calling: %d of 300 runs, %d where a wanted captain is no reason to go on\n", with, without);
    Check(with == 0, "beats follow one another until the event is done");
    Check(without > 0, "without the rule the loop sleeps on a full table");
  }
  {
    Rules restless;
    restless.nobody_to_elect_sleeps = false;
    int left = 0, left_off = 0;
    const int with = TurnedForNothing(Rules{}, &left), without = TurnedForNothing(restless, &left_off);
    std::printf("  hits that nobody drains: %d of 300 runs turn for ever, %d unfinished once drained; %d where a captain nobody can be "
                "is a reason to go on\n", with, left, without);
    Check(with == 0 && left == 0, "the loop sleeps when only the outside helps, and the drain is enough");
    Check(without > 0, "without the rule it turns for ever");
  }
  {
    int caller = 0, beat = 0, none = 0, none2 = 0;
    const std::string said = Voice(0.1, &caller, &beat);
    Check(caller >= 2 && said.find("caller 0") != std::string::npos && said.find("host track of event 17") != std::string::npos,
          "who holds a request is said again and again");
    Check(beat >= 2 && said.find("the round of the loop") != std::string::npos, "and a beat that does not end");
    Voice(0, &none, &none2);
    Check(none + none2 == 0, "with the voice off nothing is said");
  }
  Threads();
  EventTableIsSeen();
  SumsAreLookedAt(0);
  SumsAreLookedAt(64);  // and where they come as rows
  StopsWakeEverybody();
  Stuck();
  const std::string on = WaitsForRoomAlone(Rules{});
  Check(on.empty(), ("a caller that waits for room alone finishes: " + on).c_str());
  Rules r;
  r.wait_tells_the_owner = false;
  const std::string off = WaitsForRoomAlone(r);
  std::printf("  the owner is not told of its tracks: %s\n", off.c_str());
  Check(!off.empty(), "without being told it must hang");
  Check(WaitNamesTheEvent(Rules{}), "a wait on an event reports that event's host tracks only");
  r = Rules{};
  r.wait_names_the_event = false;
  Check(!WaitNamesTheEvent(r), "without the rule it reports another's");
  ll given = 0;
  Check(FloodIsStopped(Rules{}, 20000, &given) && given <= 20000, "a flood of answers is stopped by name");
  r = Rules{};
  r.host_bounded = false;
  Check(!FloodIsStopped(r, 20000, &given) && given >= 400000, "without the limit it is taken in for ever");
  Split();
}

/// Small events whose last track is mostly with a thread, as a photon's is that has left the block: how many of 300 runs fail.
int EndedAtTheThreads(const Rules& rules) {
  int failed = 0;
  for (std::uint64_t seed = 1; seed <= 300; ++seed) {
    Case c;
    c.seed = seed;
    c.events = 20;
    c.open = 1 + static_cast<int>(seed % 7);
    c.primaries = 1 + static_cast<int>(seed % 2);
    c.energy = 20 + static_cast<long long>(seed % 80);
    c.physics.host_one_in = 2 + static_cast<int>(seed % 4);
    c.physics.host_keeps = true;
    c.serve_turns = 1 + static_cast<int>(seed % 5);
    c.hits = seed % 3 == 0;
    c.late_word = seed % 5 < 2;
    c.sizes.adds = seed % 4 == 1 ? 400 : 0;  // the sums by event and row
    const std::string why = RunCase(c, rules).why;
    if (!why.empty() && failed++ == 0) { std::printf("  the first to fail: run %d, %s\n", static_cast<int>(seed), why.c_str()); }
  }
  return failed;
}
/// The three ways of an event that is sent ahead of its turn, one service and no thread but this one: complete only long after its
/// shower; more tracks after its sums were fetched; and nothing ever submitted. The table is asked once each time it runs empty.
void EarlyOneByOne() {
  Case c;
  c.energy = 60;
  toy::ToyTable table(c.physics, c.sizes, c.tuning, 4, c.seed);
  Config config;
  config.open_events = 4;
  SeatService s(table, config, c.tuning, SeatService::Limits{}, false);
  const auto send = [&](EventSlot e, std::uint64_t serial) {
    Track t;
    t.pdg = 22;
    t.ekin = static_cast<double>(c.energy);
    t.serial = serial;
    int got = 0;
    const char* why = "";
    s.submit(e, &t, 1, &got, &why);
    for (int i = 0; i < 300; ++i) { s.pump(); }
  };
  const auto path = [&](std::uint64_t first, int n) {
    toy::Reference r;
    for (int i = 0; i < n; ++i) { toy::Walk(c.physics, 22, c.energy, toy::PrimaryKey(c.seed, first + static_cast<std::uint64_t>(i)), &r); }
    return r;
  };
  const auto ends_now = [&](EventSlot e, const toy::Reference& want) {
    EventDone d;
    if (s.event_done(e, &d) == Answer::kOk) { return false; }  // not before the word
    s.no_more_tracks(e);
    double sums[2] = {-1, -1};
    const bool ok = s.event_done(e, &d) == Answer::kOk && s.scores(e, sums, 2) == Answer::kOk
                    && sums[0] == static_cast<double>(want.dose) && sums[1] == static_cast<double>(want.path);
    s.close_event(e);
    return ok;
  };
  EventSlot a = kNoEvent, b = kNoEvent, none = kNoEvent;
  s.open_event(1, &a);
  send(a, 100);
  Check(table.end_calls == 1, "a silent event is asked for once");
  s.open_event(2, &b);
  send(b, 200);
  send(b, 201);
  Check(table.end_calls == 3, "and once more each time it runs empty");
  s.open_event(3, &none);
  Check(ends_now(a, path(100, 1)), "a complete event ends with the word, with its own sums");
  Check(ends_now(b, path(200, 2)), "with tracks after its sums were fetched too, and the sum of both");
  Check(ends_now(none, toy::Reference{}), "an event nothing was submitted of ends with zeros");
  EventSlot again = kNoEvent;  // a slot used before
  s.open_event(4, &again);
  Check(ends_now(again, toy::Reference{}), "also in a slot that had sums");
  Ledger l;
  Check(s.finish(&l) == Answer::kOk && l.closes() && table.fault.empty(), "the ledger closes and the table finds nothing");
}
void EarlySums() {
  EarlyOneByOne();
  g_events = g_early = g_at_once = 0;
  Check(EndedAtTheThreads(Rules{}) == 0, "small events end right, at the threads or on the card");
  std::printf("  %lld small events: sums fetched early %lld times, %lld events ended at a thread\n", g_events, g_early, g_at_once);
  Check(g_at_once > 100 && g_early > g_at_once, "both ways to end after early sums are taken");
  const std::pair<const char*, bool Rules::*> off[] = {{"an event ended by a branch that brought tracks back", &Rules::early_only_without_tracks},
                                                       {"early sums still whole after a track came back", &Rules::early_ends_with_a_return},
                                                       {"the rest put in place of the early sums", &Rules::early_sums_add}};
  for (const auto& o : off) {
    Rules r;
    r.*o.second = false;
    const int n = EndedAtTheThreads(r);
    std::printf("  %s: %d of 300 runs fail\n", o.first, n);
    Check(n > 0, o.first);
  }
}

/// The memory beside the tracks: a raise of 0 is not a lack of room, and a real lack still says so (docs/RISK.md V1022).
void MemoryIsDivided() {
  constexpr std::size_t kMb = std::size_t(1) << 20;
  const std::size_t usual = 700 * kMb, least = 500 * kMb;
  const MemoryPlan none = plan_memory(8550 * kMb, 0, 128, usual, 32, least);
  Check(!none.no_room && none.stack == 0 && none.slots == 128 && none.rest == 7850 * kMb, "no raise needed: there is room");
  const MemoryPlan kept = plan_memory(8550 * kMb, 1900 * kMb, 128, usual, 32, least);
  Check(!kept.no_room && kept.stack == 1900 * kMb && kept.rest == 5950 * kMb, "a raise is kept beside the tracks");
  const MemoryPlan few = plan_memory(2700 * kMb, 1900 * kMb, 128, usual, 32, least);
  Check(!few.no_room && few.slots == 32 && few.stack == 1900 * kMb && few.rest == 300 * kMb, "fewer slots come before no reaction");
  const MemoryPlan full = plan_memory(2000 * kMb, 1900 * kMb, 128, usual, 32, least);
  Check(full.no_room && full.stack == 0 && full.slots == 32 && full.rest == 1500 * kMb, "a real lack of room says so");
  const MemoryPlan tiny = plan_memory(600 * kMb, 0, 128, usual, 32, least);
  Check(tiny.no_room, "also where no raise is needed");
}

/// The two-copy loop's limit on the tracks in flight: what is in flight can step, and photons keep their batch (docs/RISK.md V1023).
void InFlight() {
  constexpr int kBatch = 1493048;
  constexpr ll kPool = 4ll * kBatch, kHeld = 16384;
  const int n = tracks_in_flight(kPool, kBatch, 48, kHeld);
  // The loop's own division (transport_run_engine.cuh): what is free beside the live tracks and the waiting reactions, over the places a step needs.
  const auto may_step = [&](ll live, int places) { return (kPool - live - kHeld * places) / places; };
  Check(may_step(n, 48) >= n && may_step(n + n / 50, 48) < n + n / 50, "all hadrons in flight can step, and not many more could");
  Check(tracks_in_flight(kPool, kBatch, 4, kHeld) == kBatch, "photons and electrons keep their batch");
  Check(tracks_in_flight(kPool, kBatch, 4 + 44e-5, kHeld) == kBatch, "also with a hadron among 100,000 of them");
  Check(tracks_in_flight(100000, 25000, 48, kHeld) == 1024, "a small pool keeps a launch's worth");
  Check(tracks_in_flight(100000, 500, 48, kHeld) == 500, "and never more than the batch");
}

void Rules_() {
  EarlySums();
  Waiting();
  g_marks = g_bad_marks = 0;
  Check(CountFailures(Rules{}, "all rules", true) == 0, "every run finishes with the exact dose");
  std::printf("  %lld tracks came to the host, %lld with a wrong mark\n", g_marks, g_bad_marks);
  Check(g_marks > 1000 && g_bad_marks == 0, "every track carries its primary's mark and the born bit");
  struct Off {
    const char* name;
    bool Rules::*rule;
  };
  const Off off[] = {
      {"no captain", &Rules::captain},
      {"captain without its own buffer", &Rules::captain_own_buffer},
      {"count let go at the first portion", &Rules::count_held_to_last_portion},
      {"no room kept in the queues", &Rules::queue_room},
      {"no room kept for hits", &Rules::hit_room},
      {"no room kept for deposits", &Rules::adds_room},
      {"event done before its hits", &Rules::hits_before_done},
      {"count let go before a last part", &Rules::branch_holds_event},
  };
  for (const Off& o : off) {
    Rules r;
    r.*o.rule = false;
    Check(CountFailures(r, o.name, false) > 0, o.name);
  }
}

}  // namespace

/// 100,000 events of the hybrid, each with a primary numbered (event << 24) | 1: N^2 / 2^33 = 1.2 pairs share a
/// key by chance. `low_half` is the key as it was, from the low 32 bits: only 256 of them differ.
void PrimaryKeys(bool low_half) {
  using g4gpu::seats::primary_key;
  constexpr std::uint64_t kEvents = 100000;
  std::vector<std::uint32_t> key;
  bool old_kept = true;
  for (std::uint64_t e = 0; e < kEvents; ++e) {
    const std::uint64_t serial = (e << 24) | 1;
    key.push_back(low_half ? 49u ^ static_cast<std::uint32_t>(serial) : primary_key(49u, serial));
    old_kept = old_kept && primary_key(49u, e) == (49u ^ static_cast<std::uint32_t>(e));
  }
  std::sort(key.begin(), key.end());
  const auto same = kEvents - static_cast<std::uint64_t>(std::unique(key.begin(), key.end()) - key.begin());
  std::printf("primary keys: %llu of %llu events reuse one\n", static_cast<unsigned long long>(same),
              static_cast<unsigned long long>(kEvents));
  Check(same <= 10, "the primaries of different events share keys");  // 1.2 expected: beyond 10 is 1 in 10^6
  Check(old_kept, "a serial below 2^32 changed its key");
}

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "keys") {
    PrimaryKeys(argc > 2);
    return g_fails;
  }
  if (argc > 3 && std::string(argv[1]) != "callers") {  // a recorded shower of one's own: <file> <events> <seats>
    Recorded(argv[1], std::atoi(argv[2]), std::atoll(argv[3]));
    return g_fails;
  }
  if (argc > 2 && std::string(argv[1]) == "small") {  // <events open at once>: what the service's own work costs
    double t = 0, callers = 0;
    const int open = std::atoi(argv[2]);
    ClosedTogether(open, 20 * open, &t, &callers);
    std::printf("%d events, %d open at once: %.3f s with a table that computes on this thread, %.2f us an event outside the beats\n",
                20 * open, open, t, callers * 1e6 / (20 * open));
    return g_fails;
  }
  if (argc > 5 && std::string(argv[1]) == "callers") {
    Rules r;
    r.early_sums = argc <= 6;  // a word more: as it was
    Callers(std::atoi(argv[2]), std::atoi(argv[3]), std::atof(argv[4]), std::atof(argv[5]), r);
    return g_fails;
  }
  if (argc > 1 && std::string(argv[1]) == "stuck") {
    Stuck();
    return g_fails;
  }
  if (argc > 1 && std::string(argv[1]) == "early") {
    EarlySums();
    return g_fails;
  }
  if (argc > 1 && std::string(argv[1]) == "stop") {

    g_talk = argc > 2;
    EventTableIsSeen();
    SumsAreLookedAt(0);
    SumsAreLookedAt(64);  // and where they come as rows
    StopsWakeEverybody();
    return g_fails;
  }
  if (argc > 1 && std::string(argv[1]) == "runaway") {  // the cap itself, shown to work
    std::vector<std::vector<char>> pile;
    for (;;) { pile.emplace_back(10000000); }
  }
  if (argc > 1 && std::string(argv[1]) != "split") {  // one case, to look at
    g_talk = true;
    const Case c = RandomCase(std::atoi(argv[1]));
    const auto t0 = std::chrono::steady_clock::now();
    const Outcome_ r = RunCase(c, Rules{});
    std::printf("case %s: seats %lld queue %lld staging %lld side %d energy %lld kids %d wide 1/%d of %d "
                "react 1/%d of %d host 1/%d consumers %d hits %d branches %d\n%s\n%s%.2f s\n",
                argv[1], c.sizes.seats, c.sizes.queue, c.sizes.staging, static_cast<int>(c.side), c.energy,
                c.physics.max_children, c.physics.wide_one_in, c.physics.wide_max, c.physics.react_one_in,
                c.physics.react_max, c.physics.host_one_in, c.consumers, c.hits, c.branches, r.why.c_str(),
                ledger_text(r.ledger, Config{}).c_str(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "split") {
    Split();
    return g_fails;
  }
  LedgerCloses();
  {
    const double calls = ClosedTogether(300, 6000, nullptr, nullptr);
    std::printf("  small events: the table was asked %.4f times for each\n", calls);
  }
  PrimaryKeys(false);
  MemoryIsDivided();
  InFlight();
  Rules_();
  std::printf("  %lld reactions were made behind one that found no place\n", toy::g_passed_over);
  Check(toy::g_passed_over > 100, "rounds pass over a reaction without a place");
  std::printf("test_seats: %s\n", g_fails == 0 ? "all passed" : "FAILED");
  return g_fails == 0 ? 0 : 1;
}
