// A toy table for the scheduler's tests: host arrays for the seats, and showers whose every step is a
// pure function of the track's key and step number, as in the engine. Energies are integers, so an
// event's dose is exact whatever the order: ONE lost, doubled or misplaced track changes a digit.
//
// It is also a judge: writing a seat not granted, a queue, staging or hit place that is not free, or
// publishing part of a reaction is recorded in `fault`, never handled. The engine cannot handle it.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "host/seat_loop.hh"

namespace toy {

using namespace g4gpu::seats;
using u64 = std::uint64_t;

inline u64 Mix(u64 x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

/// What the tracks do. pdg 22 steps and splits; 2112 also files reactions; 11 is a light track that only
/// loses energy; 99 stands still for ever (the stuck rule's prey).
struct Physics {
  int cut = 20;               ///< energy units; below it a track ends where it is
  int max_children = 2;       ///< of an ordinary step
  int wide_one_in = 200;      ///< one step in so many makes `wide_max` children or fewer
  int wide_max = 40;
  int react_one_in = 6;       ///< of a 2112's steps
  int react_max = 60;         ///< products
  bool host_keeps = false;    ///< a third of the tracks the host gets end there
  int host_one_in = 0;        ///< one step in so many enters a volume left to the host (0: none)
  double keep = 0.55;         ///< what a splitting track keeps for itself
  int hadron_children = 30;   ///< percent of children that are 2112
};

struct Kid {
  std::int32_t pdg;
  long long e;
};
struct StepResult {
  long long deposit = 0;
  bool alive = true, react = false, host = false;
  long long e_after = 0;
  std::vector<Kid> kids;
};

/// A shower recorded from Geant4 11.1.1 (ref/p49trees): which step of which track made what. A track's key
/// is its place in the file plus one, so the same pure functions of (key, step) read it back.
struct Tree {
  struct Node {
    std::int32_t parent, born_step, steps, pdg;
    float mev;
    std::int32_t reaction;
  };
  std::vector<Node> node;
  std::vector<int> first, kid;  ///< the children of i are kid[first[i] .. first[i + 1])
  bool load(const char* path) {
    std::FILE* f = std::fopen(path, "rb");
    if (f == nullptr) { return false; }
    Node n;
    while (std::fread(&n, sizeof n, 1, f) == 1) { node.push_back(n); }
    std::fclose(f);
    first.assign(node.size() + 1, 0);
    for (const Node& c : node) {
      if (c.parent >= 0) { ++first[static_cast<std::size_t>(c.parent) + 1]; }
    }
    for (std::size_t i = 1; i < first.size(); ++i) { first[i] += first[i - 1]; }
    kid.resize(node.size());
    std::vector<int> at(first.begin(), first.end() - 1);
    for (std::size_t i = 0; i < node.size(); ++i) {
      if (node[i].parent >= 0) {
        kid[static_cast<std::size_t>(at[static_cast<std::size_t>(node[i].parent)]++)] = static_cast<int>(i);
      }
    }
    return !node.empty();
  }
  /// The children `key` made in `step` (from 0): [a, b) in `kid`.
  void born(u64 key, std::uint32_t step, int* a, int* b) const {
    const std::size_t i = static_cast<std::size_t>(key - 1);
    const auto begin = kid.begin() + first[i], end = kid.begin() + first[i + 1];
    const auto by_step = [&](int k, int s) { return node[static_cast<std::size_t>(k)].born_step < s; };
    const int s = static_cast<int>(step) + 1;
    *a = static_cast<int>(std::lower_bound(begin, end, s, by_step) - kid.begin());
    *b = static_cast<int>(std::lower_bound(begin, end, s + 1, by_step) - kid.begin());
  }
  long long energy(int i) const {
    return 1 + static_cast<long long>(1000.0 * static_cast<double>(node[static_cast<std::size_t>(i)].mev));
  }
};
inline long long g_passed_over = 0;  ///< reactions made in a round behind one that found no place
inline const Tree* g_tree = nullptr;  ///< set by a test before its runs, null for made-up showers

inline StepResult StepTree(const Tree& tree, long long e, u64 key, std::uint32_t step) {
  StepResult r;
  int a, b;
  tree.born(key, step, &a, &b);
  r.deposit = 1;
  r.e_after = e;
  r.alive = static_cast<int>(step) + 1 < tree.node[static_cast<std::size_t>(key - 1)].steps;
  if (b > a && tree.node[static_cast<std::size_t>(tree.kid[static_cast<std::size_t>(a)])].reaction != 0) {
    r.react = true;
    r.alive = false;
    return r;
  }
  for (int k = a; k < b; ++k) {
    const int c = tree.kid[static_cast<std::size_t>(k)];
    r.kids.push_back({tree.node[static_cast<std::size_t>(c)].pdg, tree.energy(c)});
  }
  return r;
}

inline StepResult StepTrack(const Physics& ph, std::int32_t pdg, long long e, u64 key, std::uint32_t step) {
  if (g_tree != nullptr) { return StepTree(*g_tree, e, key, step); }
  StepResult r;
  u64 h = Mix(key ^ Mix(step + 1));
  // The four that lose no energy: 99 stands still, 98 creeps by 1e-7 mm a step, 97 goes 0.001 mm a step and ends after 30,000, and 96
  // makes a 98 in its first step and ends in its second.
  if (pdg >= 96 && pdg <= 99) {
    r.e_after = e;
    if ((pdg == 97 && step >= 30000) || (pdg == 96 && step > 0)) {
      r.deposit = e;
      r.alive = false;
    } else if (pdg == 96) {
      r.kids.push_back({98, 1});
    }
    return r;
  }
  if (e < ph.cut) {
    r.deposit = e;
    r.alive = false;
    return r;
  }
  if (pdg == 2112 && h % static_cast<u64>(ph.react_one_in) == 0) {
    r.react = true;
    r.alive = false;
    r.e_after = e;
    return r;
  }
  h = Mix(h);
  if (ph.host_one_in > 0 && h % static_cast<u64>(ph.host_one_in) == 0) {
    r.host = true;
    r.alive = false;
    r.e_after = e;
    return r;
  }
  h = Mix(h);
  long long left = e;
  const long long lost = 1 + static_cast<long long>(h % 8) + e / 64;
  r.deposit = std::min(left, lost);
  left -= r.deposit;
  h = Mix(h);
  int n = (pdg == 11) ? 0 : static_cast<int>(h % static_cast<u64>(ph.max_children + 1));
  h = Mix(h);
  if (pdg != 11 && ph.wide_one_in > 0 && h % static_cast<u64>(ph.wide_one_in) == 0) {
    n = 4 + static_cast<int>(Mix(h) % static_cast<u64>(ph.wide_max - 3));
  }
  long long give = static_cast<long long>(static_cast<double>(left) * (1.0 - ph.keep));
  for (int i = 0; i < n && give > 0; ++i) {
    h = Mix(h);
    const long long part = (i + 1 == n) ? give : 1 + static_cast<long long>(h % static_cast<u64>(give));
    const bool hadron = static_cast<int>(Mix(h) % 100) < ph.hadron_children;
    r.kids.push_back({hadron ? 2112 : ((h >> 20) % 4 == 0 ? 11 : 22), part});
    give -= part;
    left -= part;
  }
  r.e_after = left;
  r.alive = left > 0;
  return r;
}

inline u64 ChildKey(u64 parent, std::uint32_t step, std::uint32_t child) {
  if (g_tree != nullptr) {
    int a, b;
    g_tree->born(parent, step, &a, &b);
    return static_cast<u64>(g_tree->kid[static_cast<std::size_t>(a) + child]) + 1;
  }
  return Mix(Mix(parent) ^ (static_cast<u64>(step) << 32 | child) ^ 0xABCDull) | 1ull;
}
inline u64 PrimaryKey(u64 seed, u64 serial) {
  return g_tree != nullptr ? 1 : Mix(Mix(seed) ^ serial) | 1ull;
}

/// A reaction's products from the projectile's key and step: the same on either side in this toy, so
/// that the exact dose does not depend on the side. In the engine they differ (C3).
struct Reaction {
  long long deposit = 0;
  bool survives = false, declined = false;
  long long e_after = 0;
  std::vector<Kid> kids;
};
inline Reaction React(const Physics& ph, long long e, u64 key, std::uint32_t step) {
  Reaction r;
  if (g_tree != nullptr) {
    int a, b;
    g_tree->born(key, step, &a, &b);
    for (int k = a; k < b; ++k) {
      const int c = g_tree->kid[static_cast<std::size_t>(k)];
      r.kids.push_back({g_tree->node[static_cast<std::size_t>(c)].pdg, g_tree->energy(c)});
    }
    r.survives = static_cast<int>(step) + 1 < g_tree->node[static_cast<std::size_t>(key - 1)].steps;
    r.e_after = e;
    return r;
  }
  u64 h = Mix(key ^ Mix(step + 77) ^ 0x5151ull);
  if (h % 16 == 0) {
    r.declined = true;
    r.e_after = e;
    return r;
  }
  h = Mix(h);
  const int n = static_cast<int>(h % static_cast<u64>(ph.react_max + 1));
  h = Mix(h);
  r.survives = h % 4 == 0;
  long long left = e;
  if (r.survives) {
    r.e_after = left / 3;
    left -= r.e_after;
    if (r.e_after == 0) { r.survives = false; }
  }
  for (int i = 0; i < n && left > 0; ++i) {
    h = Mix(h);
    const long long part = 1 + static_cast<long long>(h % static_cast<u64>(std::max<long long>(1, 2 * left / 5)));
    r.kids.push_back({(Mix(h) % 3 == 0) ? 2112 : 22, std::min(part, left)});
    left -= r.kids.back().e;
  }
  r.deposit = left;
  return r;
}

/// The same tree walked by one plain recursion: what every run must reproduce, digit for digit.
/// Every step taken, as a sum that no order changes: a wrong key, or a step done twice, shows here
/// even where the energy still adds up.
inline long long StepMark(u64 key, std::uint32_t step) {
  return static_cast<long long>(Mix(key ^ (static_cast<u64>(step) << 40)) & 0xFFFFFFull);
}
struct Reference {
  u64 tracks = 0, steps = 0, reactions = 0, host = 0;
  long long dose = 0, path = 0;
  std::size_t deepest_stack = 0;
};
inline void Walk(const Physics& ph, std::int32_t pdg, long long e, u64 key, Reference* out) {
  struct Item {
    std::int32_t pdg;
    long long e;
    u64 key;
    std::uint32_t step;
  };
  std::vector<Item> stack{{pdg, e, key, 0}};
  ++out->tracks;
  while (!stack.empty()) {
    out->deepest_stack = std::max(out->deepest_stack, stack.size());
    Item t = stack.back();
    stack.pop_back();
    StepResult s = StepTrack(ph, t.pdg, t.e, t.key, t.step);
    ++out->steps;
    out->path += StepMark(t.key, t.step);
    const std::uint32_t at = t.step++;
    out->dose += s.deposit;
    if (s.host) {
      // The host's part: it makes two tracks more and sends the first on, one unit poorer.
      ++out->host;
      if (ph.host_keeps && t.e % 3 == 0) {
        out->dose += t.e;
        continue;
      }
      out->dose += 1;
      const long long half = (t.e - 1) / 2;
      const long long rest = t.e - 1 - half;
      out->tracks += 1;
      if (rest > 0) { stack.push_back({t.pdg, rest, t.key, t.step}); }
      if (half > 0) { stack.push_back({22, half, ChildKey(t.key, at, 0), 0}); }
      continue;
    }
    if (s.react) {
      ++out->reactions;
      const Reaction r = React(ph, t.e, t.key, at);
      out->dose += r.deposit;
      if (r.survives || r.declined) { stack.push_back({t.pdg, r.e_after, t.key, t.step}); }
      for (std::size_t i = 0; i < r.kids.size(); ++i) {
        ++out->tracks;
        stack.push_back({r.kids[i].pdg, r.kids[i].e, ChildKey(t.key, at, static_cast<std::uint32_t>(i)), 0});
      }
      continue;
    }
    if (s.alive) { stack.push_back({t.pdg, s.e_after, t.key, t.step}); }
    for (std::size_t i = 0; i < s.kids.size(); ++i) {
      ++out->tracks;
      stack.push_back({s.kids[i].pdg, s.kids[i].e, ChildKey(t.key, at, static_cast<std::uint32_t>(i)), 0});
    }
  }
}

struct Sizes {
  ll seats = 256, reserve = 4096, queue = 64, staging = 256, hits = 1 << 20;
  /// Deposits that find a place in the table of sums by event for certain; 0: the sums are an array, which takes any number.
  ll adds = 0;
};

class ToyTable : public Table {
 public:
  ToyTable(const Physics& ph, const Sizes& s, const Tuning& t, int events, u64 seed)
      : ph_(ph), size_(s), tune_(t), seed_(seed) {
    seat_.resize(static_cast<std::size_t>(s.seats + s.reserve));
    live_.assign(static_cast<std::size_t>(events), 0);
    dose_.assign(static_cast<std::size_t>(events), 0);
    path_.assign(static_cast<std::size_t>(events), 0);
  }

  std::string fault;
  bool score_hits = false;
  ll most_live_event = 0;

  /// Far from 0 and at an angle, as the photon of docs/RISK.md V1030 was: the push is near the last digits of the place.
  static void Move(Track* t) {
    const double by = t->pdg == 98 ? 1e-7 : t->pdg == 97 ? 1e-3 : 0;
    t->pos[0] += 0.6 * by;
    t->pos[1] += 0.8 * by;
  }
  /// 2: whatever may file a reaction (in a recorded shower a photon can too).
  static int SpeciesOf(std::int32_t pdg) {
    if (g_tree != nullptr) { return pdg == 11 ? 1 : 2; }
    return pdg == 22 ? 0 : pdg == 11 ? 1 : pdg == 2112 ? 2 : 3;
  }
  static int BandOf(double e) {
    int b = 0;
    for (long long v = static_cast<long long>(e); v > 1 && b < kEnergyBands - 1; v >>= 1) { ++b; }
    return b;
  }

  ll seats() const override { return size_.seats; }
  ll reserve() const override { return size_.reserve; }
  void census(Census* c) override {
    c->clear();
    for (ll i = 0; i < size_.seats; ++i) {
      const Seat& s = seat_[static_cast<std::size_t>(i)];
      if (!s.used) {
        ++c->free;
        continue;
      }
      ++c->used;
      if (s.captain) { continue; }
      const int sp = SpeciesOf(s.t.pdg), b = BandOf(s.t.ekin);
      if (s.need > 0) {
        ++c->wide_total;
        if (c->n_wide < kWideList) {
          WideItem& w = c->wide[c->n_wide++];
          w.seat = static_cast<int>(i);
          w.species = sp;
          w.band = b;
          w.need = s.need;
        }
      } else {
        ++c->ready[sp][b];
      }
    }
    // As the engine's: the sums' parts leave the card before a beat that may need more room than is left, while nothing steps.
    if (size_.adds > 0 && size_.adds - added_ < std::min(size_.adds, kAddsPerStep * (c->total_ready() + c->n_wide + 1))) { take_out(); }
  }
  StepRoom room() const override {
    StepRoom r;
    r.free[kRoomReactions] = size_.queue - static_cast<ll>(queue_.size());
    r.uses[kRoomReactions] = 1u << 2;
    r.free[kRoomHostTracks] = size_.queue - static_cast<ll>(host_.size());
    r.uses[kRoomHostTracks] = ph_.host_one_in > 0 ? 0xfu : 0u;
    r.free[kRoomHits] = size_.hits - static_cast<ll>(hits_.size());
    r.uses[kRoomHits] = score_hits ? 0xfu : 0u;
    r.free[kRoomAdds] = (size_.adds - added_) / kAddsPerStep - 1;  // the captain's own
    r.uses[kRoomAdds] = size_.adds > 0 ? 0xfu : 0u;
    return r;
  }

  void lay_out(const StepPlan& p, ll) override {
    free_.clear();
    for (ll i = 0; i < size_.seats; ++i) {
      if (!seat_[static_cast<std::size_t>(i)].used) { free_.push_back(static_cast<int>(i)); }
    }
    next_free_ = 0;
    items_.clear();
    StepPlan left = p;
    for (ll i = 0; i < size_.seats; ++i) {
      const Seat& s = seat_[static_cast<std::size_t>(i)];
      if (!s.used || s.captain || s.need > 0) { continue; }
      ll& n = left.take[SpeciesOf(s.t.pdg)][BandOf(s.t.ekin)];
      if (n > 0) {
        --n;
        items_.push_back(static_cast<int>(i));
      }
    }
    Check(static_cast<ll>(items_.size()) == p.n, "the plan asks for tracks that are not there");
  }
  void line_to_table(const int* reserve_seats, int n) override {
    for (int i = 0; i < n; ++i) {
      Seat& from = seat_[static_cast<std::size_t>(reserve_seats[i])];
      const int to = grant();
      if (to < 0) { return; }
      seat_[static_cast<std::size_t>(to)] = from;
      seat_[static_cast<std::size_t>(to)].captain = false;
      seat_[static_cast<std::size_t>(to)].need = 0;
      from = Seat{};
    }
  }
  void seat_staged(ll n) override {
    for (ll i = 0; i < n; ++i) {
      if (staged_.empty()) { return Fault("more seated than staged"); }
      put(grant(), staged_.back().event, staged_.back().t);
      staged_.pop_back();
    }
  }
  void admit(const EventSlot* event, const Track* t, ll n) override {
    for (ll i = 0; i < n; ++i) {
      number_.resize(live_.size(), -1);
      const ll whose = number_[static_cast<std::size_t>(event[i])];
      Check(whose >= 0, "a track before its event was named");
      Check(per_event_ == 0 || static_cast<ll>(t[i].user) / per_event_ == whose, "an event under another one's number");
      Track x = t[i];
      derive_key(&x);
      ++live(event[i]);
      put(grant(), event[i], x);
    }
  }
  void step_wide(const WideItem* w, int n) override {
    for (int i = 0; i < n; ++i) {
      grants_.clear();
      for (int k = 0; k < w[i].need; ++k) { grants_.push_back(grant()); }
      seat_[static_cast<std::size_t>(w[i].seat)].need = 0;
      one(w[i].seat, grants_.data(), w[i].need);
    }
  }
  void step(const StepPlan&) override {
    for (int s : items_) {
      const int g = tune_.grant[SpeciesOf(seat_[static_cast<std::size_t>(s)].t.pdg)];
      grants_.clear();
      for (int k = 0; k < g; ++k) { grants_.push_back(grant()); }
      one(s, grants_.data(), g);
    }
  }
  void finish_steps() override { flying_ = unseen_ = false; }

  ll staged() const override { return static_cast<ll>(staged_.size()); }
  ll staging_room() const override { return size_.staging - staged(); }
  void import_tracks(EventSlot e, const Track* t, int n) override {
    for (int i = 0; i < n; ++i) {
      Track x = t[i];
      derive_key(&x);
      ++live(e);
      stage(e, x);
    }
  }

  ll filed(Work w) const override {
    return static_cast<ll>(w == Work::kBertini ? queue_.size() : w == Work::kHostTrack ? host_.size() : 0);
  }
  ll react_width(Work) const override { return 16; }
  double first_round_seconds = 0;  ///< a driver that loads the kernels in the first round (docs/RISK.md V1186)
  ll react(Work w, ll n, bool low_first, double* seconds) override {
    if (w != Work::kBertini) { return 0; }
    order(&queue_, low_first);
    if (size_.adds > 0) {  // before the launch and not within it; what does not fit is left for the next one
      if (size_.adds - added_ < kAddsPerStep * n) { take_out(); }
      n = std::min(n, (size_.adds - added_) / kAddsPerStep);
    }
    ll done = 0;
    *seconds = 1e-6 * static_cast<double>(n) + first_round_seconds;
    first_round_seconds = 0;
    // As on the card (docs/RISK.md V1015): who finds no place stays, and a smaller one behind it may still find some. So a large one can be
    // passed over again and again, and it is only the room for the largest, which a round begins with, that brings it through.
    std::vector<Entry> back;
    for (ll i = 0; i < n && !queue_.empty(); ++i) {
      const Entry e = queue_.back();
      queue_.pop_back();
      std::vector<Track> out;
      products(e, &out);
      if (static_cast<ll>(out.size()) > staging_room()) {
        ++books.queue[static_cast<int>(w)].redone;
        back.push_back(e);
        continue;
      }
      book_reaction(e, out);
      for (const Track& t : out) { stage(e.event, t); }
      ++done;
      g_passed_over += back.empty() ? 0 : 1;
    }
    queue_.insert(queue_.end(), back.rbegin(), back.rend());
    flying_ = unseen_ = false;
    Check(done > 0 || staging_room() < tune_.max_device_products, "no reaction fits an empty buffer");
    return done;
  }
  int export_requests(Work w, int n, bool low_first, Request* out) override {
    std::vector<Entry>& q = (w == Work::kHostTrack) ? host_ : queue_;
    order(&q, low_first);
    int k = 0;
    for (; k < n && !q.empty(); ++k) {
      out[k] = request(q.back(), w);
      --live(q.back().event);
      q.pop_back();
    }
    return k;
  }
  void refile(const Request& r) override {
    ++live(r.event);
    // The device's queue holds one place back for each request posted ahead (the engine's is 1/8 larger).
    queue_.push_back({r.event, r.projectile});
  }

  Elected elect(const WideItem* wide) override {
    Elected e;
    double best = 0;
    if (wide != nullptr) {
      e.seat = wide->seat;
    } else {
      for (ll i = 0; i < size_.seats; ++i) {
        const Seat& s = seat_[static_cast<std::size_t>(i)];
        if (!s.used || s.need > 0) { continue; }
        if (e.seat < 0 || s.t.ekin < best) {
          e.seat = static_cast<int>(i);
          best = s.t.ekin;
        }
      }
    }
    if (e.seat < 0) { return e; }
    Seat& s = seat_[static_cast<std::size_t>(e.seat)];
    s.captain = true;
    s.need = 0;
    e.species = SpeciesOf(s.t.pdg);
    e.band = BandOf(s.t.ekin);
    return e;
  }
  void release_root(int seat) override { seat_[static_cast<std::size_t>(seat)].captain = false; }
  CaptainStep captain_step(int seat, const int* grants, int n) override {
    Seat& s = seat_[static_cast<std::size_t>(seat)];
    CaptainStep r;
    if (!s.used) {
      Fault("the captain steps an empty seat");
      return r;
    }
    r.species = SpeciesOf(s.t.pdg);
    capt_filed_ = false;
    const StepResult x = StepTrack(ph_, s.t.pdg, static_cast<ll>(s.t.ekin), s.t.key, s.t.step);
    if (static_cast<int>(x.kids.size()) > n) {
      r.need = static_cast<int>(x.kids.size());
      r.alive = true;
      return r;
    }
    in_captain_ = true;
    one(seat, grants, n);
    in_captain_ = false;
    r.born = static_cast<int>(x.kids.size());
    r.alive = s.used;
    r.filed = capt_filed_;
    r.work = x.host ? Work::kHostTrack : Work::kBertini;
    return r;
  }
  int captain_react() override {
    buffer_.clear();
    products(capt_, &buffer_);
    book_reaction(capt_, buffer_);
    buffer_event_ = capt_.event;
    return static_cast<int>(buffer_.size());
  }
  void captain_request(Request* out) override {
    *out = request(capt_, capt_host_ ? Work::kHostTrack : Work::kBertini);
    --live(capt_.event);
  }
  void captain_seat(EventSlot e, const Track* t, const int* seats, int n) override {
    for (int i = 0; i < n; ++i) {
      Track x = (t != nullptr) ? t[i] : buffer_[static_cast<std::size_t>(i)];
      const EventSlot ev = (t != nullptr) ? e : buffer_event_;
      if (t != nullptr) {
        derive_key(&x);
        ++live(ev);
      }
      put(seats[i], ev, x);
      seat_[static_cast<std::size_t>(seats[i])].captain = true;
    }
  }

  bool event_empty(EventSlot e) override { return live(e) == 0; }
  int pull(EventSlot e, Track* out, int max) override {
    std::vector<int> mine;
    for (ll i = 0; i < size_.seats; ++i) {
      const Seat& s = seat_[static_cast<std::size_t>(i)];
      if (!s.used || s.captain || s.need > 0) { continue; }
      if (s.event == e) { mine.push_back(static_cast<int>(i)); }
    }
    if (mine.empty() || static_cast<ll>(mine.size()) != live(e) || static_cast<int>(mine.size()) > max) {
      return 0;
    }
    const auto seat_e = [&](int s) { return seat_[static_cast<std::size_t>(s)].t.ekin; };
    std::sort(mine.begin(), mine.end(), [&](int a, int b) { return seat_e(a) < seat_e(b); });
    int n = 0;
    for (int s : mine) {
      out[n] = seat_[static_cast<std::size_t>(s)].t;
      out[n++].has_state = true;
      seat_[static_cast<std::size_t>(s)] = Seat{};
      --live(e);
    }
    return n;
  }
  ll hits_waiting() const override { return static_cast<ll>(hits_.size()); }
  int take_hits(Hit* out, int max) override {
    int n = 0;
    while (n < max && !hits_.empty()) {
      out[n++] = hits_.back();
      hits_.pop_back();
    }
    return n;
  }
  void deposit(const Request& at, double edep, double) override {
    dose_[static_cast<std::size_t>(at.event)] += static_cast<ll>(edep);
  }
  int n_scores() const override { return 2; }
  /// With a table by event the service is given rows, the last first: nobody may count on an order.
  bool by_row() const override { return size_.adds > 0; }
  void score_rows(EventSlot e, std::vector<RowSum>* out) override {
    double sum[2] = {};
    scores(e, sum);
    out->clear();
    for (int i = 1; i >= 0; --i) {
      if (sum[i] != 0) { out->push_back({static_cast<std::uint64_t>(i), sum[i]}); }
    }
  }
  void scores(EventSlot e, double* out) override {
    if (!part_.empty()) { take_out(); }
    out[0] = static_cast<double>(dose_[static_cast<std::size_t>(e)]);
    out[1] = static_cast<double>(path_[static_cast<std::size_t>(e)]);
  }
  double carried_away(EventSlot) override { return 0; }
  ll per_event_ = 0;  ///< if set, `Track::user` is the event's number times this, and the track's place in it
  void name_event(EventSlot e, std::uint64_t number) override {
    number_.resize(live_.size(), -1);
    Check(number_[static_cast<std::size_t>(e)] != static_cast<ll>(number), "an event named twice");
    number_[static_cast<std::size_t>(e)] = static_cast<ll>(number);
  }
  void clear_event(EventSlot e) override {
    // The name stays: an event's sums may be fetched and cleared before its last track has come, and it is not named again.
    Check(live(e) == 0, "an event is closed with live tracks");
    if (!part_.empty()) { take_out(); }
    dose_[static_cast<std::size_t>(e)] = path_[static_cast<std::size_t>(e)] = 0;
  }
  /// One call to the card's driver or a few, however many events: `ClosedTogether` counts them.
  long long end_calls = 0;
  void end_events(const EventSlot* e, int n, double* out) override {
    ++end_calls;
    Table::end_events(e, n, out);
  }
  bool accepts(const Track& t, const char** why) override {
    if (t.pdg == 22 || t.pdg == 11 || t.pdg == 2112 || (t.pdg >= 96 && t.pdg <= 99)) { return true; }
    *why = "species not known to the toy";
    return false;
  }
  int long_tracks(std::uint32_t steps, LongTrack* out, int max) override {
    int n = 0;
    for (std::size_t i = 0; i < seat_.size(); ++i) {
      const Seat& s = seat_[i];
      if (s.used && s.t.step > steps && n < max) { out[n++] = {s.t, s.event, static_cast<std::uint64_t>(s.event), static_cast<int>(i)}; }
    }
    return n;
  }
  void end_tracks(const LongTrack* t, int n) override {
    for (int i = 0; i < n; ++i) {
      Seat& s = seat_[static_cast<std::size_t>(t[i].seat)];
      --live(s.event);
      s = Seat{};
    }
  }

  /// Nothing anywhere, after a run.
  bool empty() const {
    for (const Seat& s : seat_) {
      if (s.used) { return false; }
    }
    return queue_.empty() && host_.empty() && staged_.empty() && hits_.empty();
  }

 private:
  struct Seat {
    bool used = false, captain = false;
    int need = 0;
    EventSlot event = kNoEvent;
    Track t;
  };
  struct Entry {
    EventSlot event;
    Track t;
  };

  void Fault(const char* what) {
    if (fault.empty()) { fault = what; }
  }
  void Check(bool ok, const char* what) {
    if (!ok) { Fault(what); }
  }
  ll& live(EventSlot e) { return live_[static_cast<std::size_t>(e)]; }
  int grant() {
    if (next_free_ >= free_.size()) {
      Fault("more seats granted than are free");
      return -1;
    }
    return free_[next_free_++];
  }
  void put(int seat, EventSlot e, const Track& t) {
    if (seat < 0) { return; }
    Seat& s = seat_[static_cast<std::size_t>(seat)];
    Check(!s.used, "a seat is written that holds a track");
    s = Seat{};
    s.used = true;
    s.event = e;
    s.t = t;
  }
  void stage(EventSlot e, const Track& t) {
    Check(staging_room() > 0, "the staging buffer overflows");
    staged_.push_back({e, t});
  }
  void derive_key(Track* t) const {
    if (t->key != 0) { return; }
    t->key = (t->parent_key != 0) ? ChildKey(t->parent_key, t->step, t->child) : PrimaryKey(seed_, t->serial);
    t->step = 0;
  }
  static Track child(const Track& parent, std::uint32_t step, std::uint32_t i, const Kid& k) {
    Track t;
    t.pdg = k.pdg;
    t.ekin = static_cast<double>(k.e);
    t.key = ChildKey(parent.key, step, i);
    t.parent_key = parent.key;
    t.user = parent.user;
    for (int k = 0; k < 3; ++k) { t.pos[k] = parent.pos[k]; }
    t.flags = kBornInEngine;
    return t;
  }
  static void order(std::vector<Entry>* q, bool low_first) {
    // The one wanted next last. Ties by key, so that two runs agree.
    std::sort(q->begin(), q->end(), [&](const Entry& a, const Entry& b) {
      if (a.t.ekin != b.t.ekin) { return low_first ? a.t.ekin > b.t.ekin : a.t.ekin < b.t.ekin; }
      return a.t.key < b.t.key;
    });
  }
  static Request request(const Entry& e, Work w) {
    Request r;
    r.work = w;
    r.event = e.event;
    r.projectile = e.t;
    r.projectile.has_state = true;
    r.projectile.child = 0;  // a step that files a reaction has made no children in this toy
    return r;
  }

  /// A deposit made on the card. The key of a part is the SLOT, so a part left there when the slot is given away would be the next event's.
  void add(EventSlot e, ll mev) {
    if (size_.adds == 0) {
      dose_[static_cast<std::size_t>(e)] += mev;
      return;
    }
    flying_ = unseen_ = true;
    added_ += kAddsPerStep;  // the worst case, as it is planned: no part shares a place, and there is a non-ionizing one
    Check(added_ <= size_.adds, "a deposit finds no room in the table by event");
    part_.push_back({e, mev});
  }
  void take_out() {
    Check(!flying_, "the table by event is read while launches write it");
    Check(!unseen_, "parts of the table by event that nobody was told of");
    for (const auto& p : part_) { dose_[static_cast<std::size_t>(p.first)] += p.second; }
    part_.clear();
    added_ = 0;
  }

  /// One step with its granted seats, all or nothing.
  void one(int seat, const int* grants, int n) {
    Seat& s = seat_[static_cast<std::size_t>(seat)];
    const StepResult x = StepTrack(ph_, s.t.pdg, static_cast<ll>(s.t.ekin), s.t.key, s.t.step);
    if (static_cast<int>(x.kids.size()) > n) {
      s.need = static_cast<int>(x.kids.size());
      return;
    }
    ++books.steps;
    path_[static_cast<std::size_t>(s.event)] += StepMark(s.t.key, s.t.step);
    const Track parent = s.t;
    const EventSlot ev = s.event;
    for (std::size_t i = 0; i < x.kids.size(); ++i) {
      put(grants[i], ev, child(parent, parent.step, static_cast<std::uint32_t>(i), x.kids[i]));
      if (in_captain_) { seat_[static_cast<std::size_t>(grants[i])].captain = true; }
    }
    books.born += x.kids.size();
    live(ev) += static_cast<ll>(x.kids.size());
    if (score_hits) {
      if (x.deposit != 0) {
        Check(static_cast<ll>(hits_.size()) < size_.hits, "the hit buffer overflows");
        Hit h;
        h.event = ev;
        h.edep = static_cast<double>(x.deposit);
        hits_.push_back(h);
      }
    } else {
      if (x.deposit != 0) { add(ev, x.deposit); }
    }
    ++s.t.step;
    Move(&s.t);
    if (x.react || x.host) {
      const Entry e{ev, s.t};
      ++books.queue[static_cast<int>(x.host ? Work::kHostTrack : Work::kBertini)].filed;
      if (in_captain_) {
        capt_ = e;
        capt_filed_ = true;
        capt_host_ = x.host;
      } else {
        std::vector<Entry>& q = x.host ? host_ : queue_;
        Check(static_cast<ll>(q.size()) < size_.queue, "a queue overflows");
        q.push_back(e);
      }
      s = Seat{};
    } else if (x.alive) {
      s.t.ekin = static_cast<double>(x.e_after);
    } else {
      s = Seat{};
      ++books.ended;
      --live(ev);
    }
    most_live_event = std::max(most_live_event, live(ev));
  }

  void products(const Entry& e, std::vector<Track>* out) const {
    // The step that filed it has been counted: its number is one less than the track's.
    const Reaction r = React(ph_, static_cast<ll>(e.t.ekin), e.t.key, e.t.step - 1);
    if (r.survives || r.declined) {
      out->push_back(e.t);
      out->back().ekin = static_cast<double>(r.e_after);
    }
    for (std::size_t i = 0; i < r.kids.size(); ++i) {
      out->push_back(child(e.t, e.t.step - 1, static_cast<std::uint32_t>(i), r.kids[i]));
    }
  }
  void book_reaction(const Entry& e, const std::vector<Track>& out) {
    const Reaction r = React(ph_, static_cast<ll>(e.t.ekin), e.t.key, e.t.step - 1);
    Ledger::Queue& q = books.queue[static_cast<int>(Work::kBertini)];
    ++q.by_device;
    q.no_reaction += r.declined ? 1 : 0;
    q.products += r.kids.size();
    books.born += r.kids.size();
    if (!r.survives && !r.declined) { ++books.ended; }
    if (r.deposit != 0) { add(e.event, r.deposit); }
    live(e.event) += static_cast<ll>(out.size()) - 1;
  }

  Physics ph_;
  Sizes size_;
  Tuning tune_;
  u64 seed_;
  std::vector<Seat> seat_;
  std::vector<int> free_, items_, grants_;
  std::size_t next_free_ = 0;
  std::vector<Entry> queue_, host_, staged_;
  std::vector<Hit> hits_;
  static constexpr ll kAddsPerStep = 2;
  std::vector<std::pair<EventSlot, ll>> part_;
  ll added_ = 0;
  bool flying_ = false, unseen_ = false;
  Entry capt_{};
  bool capt_filed_ = false, capt_host_ = false, in_captain_ = false;
  std::vector<Track> buffer_;
  EventSlot buffer_event_ = kNoEvent;
  std::vector<ll> live_, dose_, path_;
  std::vector<ll> number_;  ///< the event a slot was last named for; -1: none yet
};

}  // namespace toy
