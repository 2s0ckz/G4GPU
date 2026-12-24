// `Service` (host/seats.hh) over a `SeatLoop` and any `Table`: the mailboxes between the caller's threads
// and the one thread that runs the beats. The CUDA table and the tests' toy table are served by the
// same code, so what the tests show of the contract's host side holds for the engine.
//
// ONE MUTEX, NEVER HELD ACROSS A BEAT. The loop thread takes it in the short `Outside` calls below, the
// callers in every method; nothing under it touches the device.
//
// WHERE A LIVE TRACK IS COUNTED. The table counts what is in it. A track that is with the host - waiting to
// be admitted, posted, taken, in a branch, on its way back - is one of `Event::holds` here, and so
// is the caller's own hold. Only the loop thread moves a track across, and it looks at both counts
// between beats, so an event is empty exactly when both are zero.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <condition_variable>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "host/seat_loop.hh"

namespace g4gpu::seats {

class SeatService final : public Service, private Outside {
 public:
  struct Limits {
    ll primaries = 65536;     ///< submitted tracks waiting for a seat
    ll host_tracks = 65536;   ///< `kHostTrack` tracks waiting for their event's thread
    ll hits = 1 << 20;        ///< hits on the host, not yet drained
    /// Answers wait here until the table has room. Past `answers` tracks no more reactions are set out for
    /// the consumers; what they hold already is still taken, up to `answers_most`, a named stop
    /// (`Stop::kHostFull`). A branch's hits stop the run at twice `hits`. With these every container
    /// here is bounded whatever the caller does: at the defaults about 1 GB in all, and 0.1 in use.
    ll answers = 1 << 18, answers_most = 1 << 20;
    ll taken = 65536;         ///< requests and branches the consumers may hold between them
    ll posted = 16384;        ///< requests of one kind set out for them
    /// Beats an unasked-for branch waits before its tracks go back to the table.
    int branch_beats = 4096;
    /// A user is never left without a word: after so many seconds, and again after as many, the run says which caller
    /// holds a request and since when, or that one beat has not come back. Nothing is stopped: a reaction may be slow.
    double silence = 60;
  };

  /// `own_thread` false: nothing runs until `pump` is called, for tests that must repeat exactly.
  SeatService(Table& table, const Config& config, const Tuning& tuning, const Limits& limits,
              bool own_thread = true, const Rules& rules = Rules{})
      : table_(table), config_(config), tune_(tuning), limits_(limits), rules_(rules),
        loop_(table, *this, config, tuning, rules) {
    events_.resize(static_cast<std::size_t>(std::max(1, config.open_events)));
    by_row_ = table.by_row();
    if (!by_row_) {
      for (Event& e : events_) { e.score.resize(static_cast<std::size_t>(table.n_scores())); }
    }
    if (own_thread) {
      thread_ = std::thread([this] { run(); });
      if (limits_.silence > 0) { watcher_ = std::thread([this] { watch(); }); }
    }
  }
  ~SeatService() override { join(); }

  /// One beat on the caller's thread; for `own_thread` false.
  bool pump() {
    {
      Lock l(m_);
      if (over_) { return false; }  // a stop from the caller's side: nothing may be set out after it
      in_beat_ = true;
      beat_since_ = Clock::now();
    }
    bool moved = false;
    try {
      moved = loop_.beat();
    } catch (const std::exception& f) {  // Fatal where a host program has set a handler, or memory that ran out
      StopReport s;
      const Fatal* const fatal = dynamic_cast<const Fatal*>(&f);
      s.card_dead = fatal != nullptr && fatal->card_dead;
      s.stop = Stop::kInternal;
      std::snprintf(s.text, sizeof s.text, "%s", f.what());
      loop_.stop_now(s);
    }
    {
      Lock l(m_);
      in_beat_ = false;
    }
    after_beat();
    return moved;
  }
  const SeatLoop& loop() const { return loop_; }
  /// What the watching thread last said, and how often it has spoken.
  std::string last_word(int* times) const {
    std::lock_guard<std::mutex> l(m_);
    *times = spoken_;
    return word_;
  }

  // ---------------------------------------------------------------- events and tracks

  Answer open_event(std::uint64_t event_user, EventSlot* out) override {
    Lock l(m_);
    if (over_) { return Answer::kFinished; }
    for (std::size_t i = 0; i < events_.size(); ++i) {
      Event& e = events_[i];
      if (e.state != EventState::kFree) { continue; }
      e.state = EventState::kOpen;
      e.user = event_user;
      e.named = false;
      e.holds = 1;
      e.more = true;
      e.owner = std::this_thread::get_id();
      ++opened_;
      *out = static_cast<EventSlot>(i);
      return Answer::kOk;
    }
    ++no_room_;
    return Answer::kNoRoomNow;
  }

  Answer submit(EventSlot event, const Track* t, int n, int* taken, const char** why) override {
    Lock l(m_);
    *taken = 0;
    if (over_) { return Answer::kFinished; }
    Event* e = event_at(event);
    if (e == nullptr || !e->more) {
      *why = "the event is not open for tracks";
      return Answer::kRefused;
    }
    Answer a = Answer::kOk;
    while (*taken < n) {
      if (!table_.accepts(t[*taken], why)) {
        ++refused_;
        a = Answer::kRefused;
        break;
      }
      if (static_cast<ll>(primaries_.size()) >= limits_.primaries) {
        ++no_room_;
        a = Answer::kNoRoomNow;
        break;
      }
      primaries_.push_back({event, t[*taken]});
      ++e->holds;
      ++submitted_;
      ++*taken;
    }
    if (*taken > 0) { wake_loop(); }
    return a;
  }

  void no_more_tracks(EventSlot event) override {
    Lock l(m_);
    Event* e = event_at(event);
    if (e != nullptr && e->more) {
      e->more = false;
      --e->holds;
      wake_loop();
    }
  }

  Answer event_done(EventSlot event, EventDone* out) override {
    Lock l(m_);
    for (std::size_t i = 0; i < done_.size(); ++i) {
      if (event != kNoEvent && done_[i] != event) { continue; }
      Event& e = events_[static_cast<std::size_t>(done_[i])];
      out->event = done_[i];
      out->event_user = e.user;
      out->carried_away = e.carried;
      e.told = true;
      done_.erase(done_.begin() + static_cast<std::ptrdiff_t>(i));
      return Answer::kOk;
    }
    return over_ ? Answer::kFinished : Answer::kNothing;
  }

  Answer scores(EventSlot event, double* out, int n) override {
    Lock l(m_);
    const Event* e = event_at(event);
    if (e == nullptr || e->state != EventState::kDone) {
      return over_ ? Answer::kFinished : Answer::kNothing;
    }
    if (!by_row_) {
      std::copy_n(e->score.begin(), std::min<std::size_t>(e->score.size(), n), out);
      return Answer::kOk;
    }
    std::fill_n(out, n, 0.0);
    for (const RowSum& r : e->rows) {
      if (r.row >= static_cast<std::uint64_t>(n)) { return Answer::kRefused; }
      out[r.row] = r.mev;
    }
    return Answer::kOk;
  }
  Answer score_rows(EventSlot event, std::vector<RowSum>* out) override {
    Lock l(m_);
    out->clear();
    const Event* e = event_at(event);
    if (e == nullptr || e->state != EventState::kDone) {
      return over_ ? Answer::kFinished : Answer::kNothing;
    }
    if (by_row_) {
      *out = e->rows;
      return Answer::kOk;
    }
    for (std::size_t i = 0; i < e->score.size(); ++i) {
      if (e->score[i] != 0) { out->push_back({i, e->score[i]}); }
    }
    return Answer::kOk;
  }

  Answer drain_hits(EventSlot event, Hit* out, int max, int* got) override {
    Lock l(m_);
    *got = 0;
    if (event == kNoEvent) {
      for (Event& e : events_) { *got += move_hits(e, out + *got, max - *got); }
    } else if (Event* e = event_at(event)) {
      *got = move_hits(*e, out, max);
    }
    if (*got > 0) {
      wake_loop();
      return Answer::kOk;
    }
    return over_ ? Answer::kFinished : Answer::kNothing;
  }

  void close_event(EventSlot event) override {
    Lock l(m_);
    Event* e = event_at(event);
    if (e == nullptr || e->state != EventState::kDone) { return; }
    const auto d = std::find(done_.begin(), done_.end(), event);
    if (d != done_.end()) { done_.erase(d); }
    e->state = EventState::kClosing;  // the loop thread clears its row, then the slot is free
    ++closed_;
    wake_loop();
  }

  // ---------------------------------------------------------------- the second consumer

  Consumer attach(std::uint32_t work, const Order& order) override {
    Lock l(m_);
    std::size_t i = 0;
    while (i < consumers_.size() && consumers_[i].attached) { ++i; }
    if (i == consumers_.size()) { consumers_.emplace_back(); }
    ConsumerState& c = consumers_[i];
    c = ConsumerState{};
    c.attached = true;
    c.work = work;
    c.order = order;
    wake_loop();
    return static_cast<Consumer>(i);
  }

  void detach(Consumer c) override {
    Lock l(m_);
    ConsumerState& s = consumers_[static_cast<std::size_t>(c)];
    if (!s.attached) { return; }
    s.attached = false;
    if (s.held > 0) {
      StopReport r;
      r.stop = Stop::kReactionFailed;
      for (const auto& t : taken_) {
        if (t.second.by == c) {
          r.track = t.second.request.projectile;
          r.event_user = t.second.request.event_user;
        }
      }
      std::snprintf(r.text, sizeof r.text, "a consumer detached holding %d requests or branches",
                    s.held);
      stop_all(r);
      return;
    }
    if (!rules_.recall_on_detach) { return; }
    // What was posted for it and nobody is left to take goes back to the device. No random number
    // of these was drawn, so their side was not fixed yet (C3).
    for (int k = 0; k < kNumWork; ++k) {
      const Work w = static_cast<Work>(k);
      if (config_.side[k] != Side::kShared || w == Work::kHostTrack || servers(w) > 0) { continue; }
      for (const Request& r : posted_[k]) { recalled_.push_back(r); }
      posted_[k].clear();
    }
    wake_loop();
  }

  Answer take(Consumer c, Request* out, int max, int* got) override {
    Lock l(m_);
    *got = 0;
    if (over_) { return Answer::kFinished; }
    ConsumerState& s = consumers_[static_cast<std::size_t>(c)];
    for (std::size_t i = 0; i < urgent_.size() && *got < max;) {
      if (bit(urgent_[i].work) & s.work & ~bit(Work::kHostTrack)) {
        out[(*got)++] = urgent_[i];
        urgent_.erase(urgent_.begin() + static_cast<std::ptrdiff_t>(i));
      } else {
        ++i;
      }
    }
    rank_kinds(s.order.first_to_last, kNumWork, ratio_, true);  // as given until there are measurements
    for (Work w : s.order.first_to_last) {
      if (w == Work::kNumWork || w == Work::kHostTrack || !(bit(w) & s.work)) { continue; }
      std::deque<Request>& q = posted_[static_cast<int>(w)];
      while (*got < max && !q.empty()) {
        out[(*got)++] = q.front();
        q.pop_front();
      }
    }
    if (*got == 0) { return Answer::kNothing; }
    s.held += *got;
    for (int i = 0; i < *got; ++i) { taken_[out[i].id] = {out[i], c, Clock::now()}; }
    wake_loop();  // there is demand for more
    return Answer::kOk;
  }

  Answer give(Consumer c, const Products& p) override {
    Lock l(m_);
    if (over_) { return Answer::kFinished; }
    const auto it = taken_.find(p.id);
    if (it == taken_.end() || it->second.by != c) { return Answer::kRefused; }
    const Taken was = it->second;
    taken_.erase(it);
    --consumers_[static_cast<std::size_t>(c)].held;
    const int k = static_cast<int>(was.request.work);
    const double s = std::chrono::duration<double>(Clock::now() - was.at).count();
    host_total_[k] += s;
    host_one_[k] = (host_one_[k] > 0) ? 0.9 * host_one_[k] + 0.1 * s : s;

    StopReport stop;
    stop.track = was.request.projectile;
    stop.event_user = was.request.event_user;
    if (p.outcome == Outcome::kReacted && p.n > kMaxProducts) {
      stop.stop = Stop::kTooManyProducts;
      std::snprintf(stop.text, sizeof stop.text, "one reaction made %d products, the most is %d", p.n,
                    kMaxProducts);
      stop_all(stop);
      return Answer::kFinished;
    }
    if (p.outcome == Outcome::kFailed && !config_.refuse_failed_reactions) {
      stop.stop = Stop::kReactionFailed;
      std::snprintf(stop.text, sizeof stop.text, "a reaction failed on the host: %s",
                    p.why != nullptr ? p.why : "no reason given");
      stop_all(stop);
      return Answer::kFinished;
    }
    auto r = std::make_unique<HostResult>();
    r->request = was.request;
    r->captain = was.request.id == captain_id_;
    r->outcome = p.outcome;
    if (p.outcome == Outcome::kNoReaction) {
      r->tracks.assign(1, was.request.projectile);
    } else if (p.outcome == Outcome::kReacted) {
      r->survives = p.survives;
      if (config_.scoring == Scoring::kSums) {
        r->deposit = p.local_deposit;
        r->non_ionizing = p.non_ionizing;
      } else if (p.local_deposit != 0 || p.non_ionizing != 0) {
        // Already on the host, so it goes to the event's hits without a trip through the card.
        const Track& at = was.request.projectile;
        Hit h;
        h.event = was.request.event;
        h.volume = at.volume;
        h.volume_path = at.volume_path;
        h.pdg = at.pdg;
        h.edep = p.local_deposit;
        h.non_ionizing = p.non_ionizing;
        std::copy(at.pos, at.pos + 3, h.pos_pre);
        std::copy(at.pos, at.pos + 3, h.pos_post);
        h.ekin_pre = at.ekin;
        h.global_time = at.global_time;
        h.weight = at.weight;
        h.track_user = at.user;
        events_[static_cast<std::size_t>(h.event)].hits.push_back(h);
        ++n_hits_;
        callers_.notify_all();
      }
      r->tracks.reserve(static_cast<std::size_t>(p.n) + (p.survives ? 1 : 0));
      // The mark is the projectile's, whoever ran the reaction, and a survivor is no newer than it was.
      const Track& was_track = was.request.projectile;
      if (p.survives) {
        r->tracks.push_back(p.projectile);
        r->tracks.back().user = was_track.user;
        r->tracks.back().flags =
            (p.projectile.flags & ~kBornInEngine) | (was_track.flags & kBornInEngine);
      }
      for (int i = 0; i < p.n; ++i) {
        Track t = p.products[i];
        if (t.key == 0) {
          t.parent_key = was.request.projectile.key;
          t.step = was.request.projectile.step - 1;  // the step that filed it
          t.child = was.request.projectile.child + static_cast<std::uint32_t>(i);
        }
        t.user = was_track.user;
        t.flags |= kBornInEngine;
        r->tracks.push_back(t);
      }
    }
    return push_result(std::move(r));
  }

  // ---------------------------------------------------------------- branches

  Answer take_branch(Consumer c, EventSlot event, bool last_only, Track* out, int max,
                     Branch* b) override {
    Lock l(m_);
    if (over_) { return Answer::kFinished; }
    if (max <= 0) { return Answer::kNothing; }
    // Tracks the device left to the host, the captain's first and alone: its answer goes to the reserve.
    for (auto it = urgent_.begin(); it != urgent_.end(); ++it) {
      if (it->work != Work::kHostTrack || (event != kNoEvent && it->event != event)) { continue; }
      const Request r = *it;
      urgent_.erase(it);
      out[0] = r.projectile;
      hand_out(c, r, 1, true, b);
      return Answer::kOk;
    }
    // Each event keeps its own list. One list for all was searched from its head at every call and every wake-up of a
    // waiting thread: with 65,536 tracks in it, a run that gave 1.1 tracks a photon back stood still.
    EventSlot of = event;
    if (of == kNoEvent) {
      for (std::size_t i = 0; i < events_.size() && of == kNoEvent; ++i) {
        if (!events_[i].host.empty()) { of = static_cast<EventSlot>(i); }
      }
    }
    Event* e = (of < 0 || of >= static_cast<EventSlot>(events_.size())) ? nullptr : &events_[static_cast<std::size_t>(of)];
    if (e != nullptr && !e->host.empty()) {
      const int n = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(max), e->host.size()));
      Request first;
      first.id = ++next_id_;
      first.work = Work::kHostTrack;
      first.event = of;
      first.event_user = e->user;
      first.projectile = e->host.front();
      std::copy(e->host.begin(), e->host.begin() + n, out);
      e->host.erase(e->host.begin(), e->host.begin() + n);
      host_waiting_ -= n;
      e->holds -= n - 1;  // one hold for the whole branch
      hand_out(c, first, n, true, b);
      wake_loop();
      return Answer::kOk;
    }
    if (!last_only || event == kNoEvent) { return Answer::kNothing; }
    for (std::size_t i = 0; i < pulled_.size(); ++i) {
      Pulled& p = *pulled_[i];
      if (p.request.event != event || static_cast<int>(p.tracks.size()) > max) { continue; }
      std::copy(p.tracks.begin(), p.tracks.end(), out);
      hand_out(c, p.request, static_cast<int>(p.tracks.size()), false, b);
      pulled_.erase(pulled_.begin() + static_cast<std::ptrdiff_t>(i));
      return Answer::kOk;
    }
    // The table is the loop thread's: ask it, and let `wait` say when there is an answer.
    for (Want& w : wants_) {
      if (w.event == event) {
        w.max = std::max(w.max, max);
        return Answer::kNothing;
      }
    }
    if (event_at(event) != nullptr) {
      wants_.push_back({event, max});
      wake_loop();
    }
    return Answer::kNothing;
  }

  Answer give_branch(Consumer c, const BranchResult& r) override {
    Lock l(m_);
    if (over_) { return Answer::kFinished; }
    const auto it = taken_.find(r.id);
    if (it == taken_.end() || it->second.by != c || r.n_back > kMaxProducts) {
      return Answer::kRefused;
    }
    auto h = std::make_unique<HostResult>();
    h->request = it->second.request;
    h->captain = it->second.request.id == captain_id_;
    h->branch = true;
    h->last = r.last;
    h->tracks.assign(r.back, r.back + r.n_back);
    Event& e = events_[static_cast<std::size_t>(h->request.event)];
    for (int i = 0; i < r.n_hits; ++i) {
      e.hits.push_back(r.hits[i]);
      e.hits.back().event = h->request.event;
    }
    n_hits_ += r.n_hits;
    if (r.n_hits > 0) { callers_.notify_all(); }  // whoever drains them may be another thread, and asleep
    if (n_hits_ > 2 * limits_.hits) { return host_full(*h, "hits given back with branches"); }
    if (r.last) {
      taken_.erase(it);
      --consumers_[static_cast<std::size_t>(c)].held;
    }
    return push_result(std::move(h));
  }

  // ---------------------------------------------------------------- waiting

  Ready wait(Consumer, const WaitFor& what) override {
    Lock l(m_);
    const auto until = Clock::now() + std::chrono::duration_cast<Clock::duration>(
                                          std::chrono::duration<double>(what.seconds));
    for (;;) {
      Ready r;
      if (ready(what, &r)) { return r; }
      if (callers_.wait_until(l, until) == std::cv_status::timeout) {
        return ready(what, &r) ? r : Ready::kTimeout;
      }
    }
  }

  // ---------------------------------------------------------------- the run

  void announce_events(std::uint64_t total) override {
    Lock l(m_);
    announced_ = total;
  }

  Answer finish(Ledger* out) override {
    {
      Lock l(m_);
      for (const Event& e : events_) {
        if (!over_ && e.state != EventState::kFree && e.state != EventState::kClosing) {
          return Answer::kRefused;
        }
      }
      over_ = true;
      loop_wake_.notify_all();
      callers_.notify_all();
    }
    join();
    table_.close_books();
    Ledger& b = table_.books;
    b.events_opened = opened_;
    b.events_closed = closed_;
    b.submitted = submitted_;
    b.refused_at_submit = refused_;
    b.no_room_answers = no_room_;
    for (int k = 0; k < kNumWork; ++k) { b.queue[k].host_seconds = host_total_[k]; }
    *out = b;
    return stop_.stop == Stop::kNone ? Answer::kOk : Answer::kFinished;
  }

  StopReport stop_reason() const override {
    std::lock_guard<std::mutex> l(m_);
    return stop_;
  }

 private:
  using Lock = std::unique_lock<std::mutex>;
  using Clock = std::chrono::steady_clock;

  /// kDone keeps the slot until the caller closes it; kClosing until the loop has cleared its row.
  enum class EventState : int { kFree = 0, kOpen, kDone, kClosing };
  struct Event {
    EventState state = EventState::kFree;
    std::uint64_t user = 0;
    ll holds = 0;
    bool more = false, told = false;
    bool named = false;  ///< the table knows whose the slot is
    std::thread::id owner;  ///< the thread that opened it, whose waits are told of its host tracks
    double carried = 0;
    std::vector<double> score;
    std::vector<RowSum> rows;  ///< in place of `score` where the table keeps the sums by row
    std::deque<Hit> hits;
    std::deque<Track> host;  ///< tracks the device left to this event's thread
  };
  ll waiting(Work w) const {
    return w == Work::kHostTrack ? host_waiting_ : static_cast<ll>(posted_[static_cast<int>(w)].size());
  }
  struct ConsumerState {
    bool attached = false;
    std::uint32_t work = 0;
    Order order;
    int held = 0;
    std::uint64_t oldest = 0;  ///< the request `next_word` is about
    double next_word = 0;
  };
  struct Taken {
    Request request;
    Consumer by = -1;
    Clock::time_point at;
  };
  struct Primary {
    EventSlot event;
    Track track;
  };
  struct Want {
    EventSlot event;
    int max;
  };
  struct Pulled {
    Request request;
    std::vector<Track> tracks;
    long long beat = 0;
  };

  Event* event_at(EventSlot e) {
    if (e < 0 || e >= static_cast<EventSlot>(events_.size())) { return nullptr; }
    Event& v = events_[static_cast<std::size_t>(e)];
    return (v.state == EventState::kFree || v.state == EventState::kClosing) ? nullptr : &v;
  }

  int move_hits(Event& e, Hit* out, int max) {
    const int n = static_cast<int>(std::min<std::size_t>(e.hits.size(), static_cast<std::size_t>(max)));
    std::copy_n(e.hits.begin(), n, out);
    e.hits.erase(e.hits.begin(), e.hits.begin() + n);
    n_hits_ -= n;
    return n;
  }

  int servers(Work w) const {
    int n = 0;
    for (const ConsumerState& c : consumers_) { n += (c.attached && (c.work & bit(w))) ? 1 : 0; }
    return n;
  }

  void hand_out(Consumer c, const Request& r, int n, bool host_only, Branch* b) {
    b->host_only = host_only;
    b->id = r.id;
    b->event = r.event;
    b->event_user = events_[static_cast<std::size_t>(r.event)].user;
    b->n = n;
    taken_[r.id] = {r, c, Clock::now()};
    ++consumers_[static_cast<std::size_t>(c)].held;
  }

  Answer push_result(std::unique_ptr<HostResult> r) {
    const ll n = static_cast<ll>(r->tracks.size());
    if (rules_.host_bounded && answer_tracks_ + n > limits_.answers_most) {
      return host_full(*r, "tracks in answers waiting for the table");
    }
    answer_tracks_ += n;
    if (r->captain) { results_.push_front(std::move(r)); } else { results_.push_back(std::move(r)); }
    wake_loop();
    return Answer::kOk;
  }
  Answer host_full(const HostResult& r, const char* what) {
    StopReport s;
    s.stop = Stop::kHostFull;
    s.track = r.request.projectile;
    s.event_user = r.request.event_user;
    std::snprintf(s.text, sizeof s.text, "more %s than the host's fixed share of memory holds", what);
    stop_all(s);
    return Answer::kFinished;
  }

  /// What `wait` answers, in `Ready`'s order.
  bool ready(const WaitFor& w, Ready* r) {
    // First of all: after a stop `take` and `take_branch` hand out nothing, so a caller told of the work still lying
    // here asked for it, got kFinished, waited, and was told of it again, at full CPU and without a word.
    if (over_ && rules_.stop_comes_first) {
      *r = Ready::kFinished;
      return true;
    }
    const Event* e = event_at(w.event);
    const bool all_events = w.event == kNoEvent && w.any_event;
    if (e != nullptr ? !e->hits.empty() : (all_events && n_hits_ > 0)) {
      *r = Ready::kHits;
      return true;
    }
    bool work = false;
    for (const Request& q : urgent_) {
      if (q.work == Work::kHostTrack) { continue; }
      work = work || (w.work & bit(q.work));
    }
    for (int k = 0; k < kNumWork; ++k) {
      if (static_cast<Work>(k) == Work::kHostTrack) { continue; }
      work = work || ((w.work & bit(static_cast<Work>(k))) && !posted_[k].empty());
    }
    // Host tracks: of the event named, or of any when none is and they were asked for; and of the
    // caller's own events in any case, since nobody else can take those (C2).
    const bool asked = (w.work & bit(Work::kHostTrack)) != 0;
    const bool any = asked && (w.event == kNoEvent || !rules_.wait_names_the_event);
    const std::thread::id me = std::this_thread::get_id();
    const auto mine = [&](EventSlot q) {
      if (any || (asked && q == w.event)) { return true; }
      return rules_.wait_tells_the_owner
             && (q == w.event || events_[static_cast<std::size_t>(q)].owner == me);
    };
    for (const Request& q : urgent_) { work = work || (q.work == Work::kHostTrack && mine(q.event)); }
    if (e != nullptr && asked) { work = work || !e->host.empty(); }
    for (std::size_t i = 0; host_waiting_ > 0 && !work && i < events_.size(); ++i) {
      work = !events_[i].host.empty() && mine(static_cast<EventSlot>(i));
    }
    for (const auto& p : pulled_) { work = work || (asked && mine(p->request.event)); }
    if (work) {
      *r = Ready::kWork;
      return true;
    }
    if (w.room) {
      bool room = false;
      if (w.event != kNoEvent) {
        room = static_cast<ll>(primaries_.size()) < limits_.primaries;
      } else {
        for (const Event& v : events_) { room = room || v.state == EventState::kFree; }
      }
      if (room) {
        *r = Ready::kRoom;
        return true;
      }
    }
    for (EventSlot d : done_) {
      if (all_events || w.event == d) {
        *r = Ready::kEvent;
        return true;
      }
    }
    if (over_) {
      *r = Ready::kFinished;
      return true;
    }
    return false;
  }

  // ---------------------------------------------------------------- the loop thread

  void run() {
    try {
      table_.begin_thread();
    } catch (const Fatal&) {
      // The first beat meets the same error and reports it.
    }
    for (;;) {
      std::uint64_t seen;
      {
        Lock l(m_);
        if (over_) { return; }
        seen = calls_;
      }
      if (pump()) { continue; }
      Lock l(m_);
      const auto woken = [&] { return over_ || calls_ != seen; };
      // A branch nobody comes for goes back after some beats, so beats must go on while one waits.
      if (pulled_.empty()) {
        loop_wake_.wait(l, woken);
      } else {
        loop_wake_.wait_for(l, std::chrono::microseconds(200), woken);
      }
    }
  }
  void wake_loop() {
    ++calls_;
    loop_wake_.notify_one();
  }
  void join() {
    {
      Lock l(m_);
      over_ = true;
      loop_wake_.notify_all();
      callers_.notify_all();
    }
    if (thread_.joinable()) { thread_.join(); }  // the watcher speaks while this lasts
    {
      Lock l(m_);
      watched_ = true;
    }
    watch_end_.notify_all();
    if (watcher_.joinable()) { watcher_.join(); }
  }

  // ---------------------------------------------------------------- the watching thread

  void say(const char* format, ...) {
    char text[320];
    va_list a;
    va_start(a, format);
    std::vsnprintf(text, sizeof text, format, a);
    va_end(a);
    std::printf("seats: %s\n", text);
    std::fflush(stdout);
    word_ = text;
    ++spoken_;
  }
  void watch() {
    const double every = limits_.silence;
    const auto since = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
    Clock::time_point about{};
    double next = every;
    Lock l(m_);
    while (!watch_end_.wait_for(l, std::chrono::duration<double>(every / 20), [this] { return watched_; })) {
      // Its oldest speaks for all that a caller holds.
      for (std::size_t i = 0; i < consumers_.size(); ++i) {
        ConsumerState& c = consumers_[i];
        if (c.held <= 0) { continue; }
        const Taken* first = nullptr;
        for (const auto& t : taken_) {
          if (t.second.by == static_cast<Consumer>(i) && (first == nullptr || t.second.at < first->at)) { first = &t.second; }
        }
        if (first == nullptr) { continue; }
        if (c.oldest != first->request.id) {
          c.oldest = first->request.id;
          c.next_word = every;
        }
        const double held = since(first->at);
        if (held < c.next_word) { continue; }
        c.next_word += every;
        say("no answer from caller %d for %.0f s: it holds %d request%s, the oldest %s of event %llu. The run waits for it",
            static_cast<int>(i), held, c.held, c.held == 1 ? "" : "s", name_of(first->request.work),
            static_cast<unsigned long long>(first->request.event_user));
      }
      if (!in_beat_) { continue; }
      if (beat_since_ != about) {
        about = beat_since_;
        next = every;
      }
      if (since(about) >= next) {
        next += every;
        say("the round of the loop that began %.0f s ago has not ended: a call to the card does not come back, or a launch is very long",
            since(about));
      }
    }
  }
  void after_beat() {
    if (loop_.stop().stop != Stop::kNone) {
      Lock l(m_);
      stop_all(loop_.stop());
    }
  }
  /// Called with the mutex held.
  void stop_all(const StopReport& r) {
    if (stop_.stop == Stop::kNone) { stop_ = r; }
    over_ = true;
    loop_wake_.notify_all();
    callers_.notify_all();
  }

  // ---------------------------------------------------------------- Outside, all on the loop thread

  ll primaries_waiting() override {
    Lock l(m_);
    return static_cast<ll>(primaries_.size());
  }
  void admit(Table& t, ll n) override {
    admit_event_.clear();
    admit_track_.clear();
    {
      Lock l(m_);
      for (ll i = 0; i < n; ++i) {
        const Primary& p = primaries_.front();
        admit_event_.push_back(p.event);
        admit_track_.push_back(p.track);
        Event& e = events_[static_cast<std::size_t>(p.event)];
        --e.holds;
        if (!e.named) { t.name_event(p.event, e.user); }
        e.named = true;
        primaries_.pop_front();
      }
      callers_.notify_all();
    }
    t.admit(admit_event_.data(), admit_track_.data(), n);
  }
  int consumers(Work w) override {
    Lock l(m_);
    return servers(w);
  }
  int demand(Work w, ll ahead) override {
    Lock l(m_);
    const ll here = waiting(w);
    ll most = (w == Work::kHostTrack) ? limits_.host_tracks
                                      : static_cast<ll>(servers(w)) * tune_.posted_per_consumer;
    if (most > 0 && w != Work::kHostTrack) { most = std::max(most, std::min(ahead, limits_.posted)); }
    if (rules_.host_bounded && w != Work::kHostTrack
        && (answer_tracks_ >= limits_.answers || static_cast<ll>(taken_.size()) >= limits_.taken)) {
      most = 0;
    }
    return static_cast<int>(std::max<ll>(0, most - here));
  }
  int posted(Work w) override {
    Lock l(m_);
    return static_cast<int>(waiting(w));
  }
  void post(const Request* r, int n, bool urgent) override {
    Lock l(m_);
    for (int i = 0; i < n; ++i) {
      Request q = r[i];
      q.id = ++next_id_;
      q.urgent = urgent;
      Event& e = events_[static_cast<std::size_t>(q.event)];
      q.event_user = e.user;
      ++e.holds;
      if (q.work == Work::kHostTrack) {
        ++table_.books.queue[static_cast<int>(q.work)].by_host;
        ++table_.books.branched;
      }
      if (urgent) {
        captain_id_ = q.id;
        urgent_.push_back(q);
      } else if (q.work == Work::kHostTrack) {
        e.host.push_back(q.projectile);
        ++host_waiting_;
      } else {
        posted_[static_cast<int>(q.work)].push_back(q);
      }
    }
    callers_.notify_all();
  }
  void recalled(std::vector<Request>* out) override {
    Lock l(m_);
    out->swap(recalled_);
    for (const Request& r : *out) { --events_[static_cast<std::size_t>(r.event)].holds; }
  }
  HostResult* result() override {
    Lock l(m_);
    if (results_.empty()) { return nullptr; }
    HostResult* r = results_.front().get();
    if (!rules_.count_held_to_last_portion && !r->booked) {
      --events_[static_cast<std::size_t>(r->request.event)].holds;  // the test's broken count
    }
    return r;
  }
  void result_done(HostResult* r) override {
    Lock l(m_);
    // Not always the front: a captain's answer may have gone before it meanwhile.
    for (auto it = results_.begin(); it != results_.end(); ++it) {
      if (it->get() != r) { continue; }
      if (r->last && rules_.count_held_to_last_portion) {
        --events_[static_cast<std::size_t>(r->request.event)].holds;
      }
      if (!r->last && !rules_.branch_holds_event) {
        --events_[static_cast<std::size_t>(r->request.event)].holds;  // the test's broken count
      }
      if (r->last && r->captain) {
        captain_id_ = 0;
      }
      answer_tracks_ -= static_cast<ll>(r->tracks.size());
      results_.erase(it);
      break;
    }
    callers_.notify_all();
  }
  int hit_room() override {
    Lock l(m_);
    return static_cast<int>(std::max<ll>(0, limits_.hits - n_hits_));
  }
  void hits(const Hit* h, int n) override {
    Lock l(m_);
    for (int i = 0; i < n; ++i) { events_[static_cast<std::size_t>(h[i].event)].hits.push_back(h[i]); }
    n_hits_ += n;
    callers_.notify_all();
  }
  void ratios(const double* ratio) override {
    Lock l(m_);
    std::copy_n(ratio, kNumWork, ratio_);
  }
  double host_seconds(Work w) override {
    Lock l(m_);
    return host_one_[static_cast<int>(w)];
  }

  void beat_done(Table& t, bool hits_clear) override {
    // An event's last tracks, asked for: they leave the table with everything that will come of them.
    std::vector<Want> wants;
    {
      Lock l(m_);
      wants = wants_;
      wants_.clear();
    }
    for (const Want& w : wants) {
      auto p = std::make_unique<Pulled>();
      p->tracks.resize(static_cast<std::size_t>(w.max));
      const EventSlot e = w.event;
      const int n = only_in_table(e) ? t.pull(e, p->tracks.data(), w.max) : 0;
      if (n <= 0) {
        // Not yet: it has more than were asked for, or some at the host. Look again next beat.
        Lock l(m_);
        if (event_at(e) != nullptr) { wants_.push_back(w); }
        continue;
      }
      p->tracks.resize(static_cast<std::size_t>(n));
      p->beat = loop_.beats();
      p->request.event = e;
      p->request.work = Work::kHostTrack;
      t.books.branched += static_cast<std::uint64_t>(n);
      Lock l(m_);
      p->request.id = ++next_id_;
      p->request.event_user = events_[static_cast<std::size_t>(e)].user;
      ++events_[static_cast<std::size_t>(e)].holds;
      pulled_.push_back(std::move(p));
      callers_.notify_all();
    }

    Lock l(m_);
    // A branch nobody came for goes back: its event must not wait for it for ever.
    for (std::size_t i = 0; i < pulled_.size();) {
      if (loop_.beats() - pulled_[i]->beat <= limits_.branch_beats) {
        ++i;
        continue;
      }
      auto h = std::make_unique<HostResult>();
      h->request = pulled_[i]->request;
      h->branch = true;
      h->tracks = std::move(pulled_[i]->tracks);
      answer_tracks_ += static_cast<ll>(h->tracks.size());
      results_.push_back(std::move(h));
      ++calls_;
      pulled_.erase(pulled_.begin() + static_cast<std::ptrdiff_t>(i));
    }
    bool told = false;
    for (std::size_t i = 0; i < events_.size(); ++i) {
      Event& e = events_[i];
      const EventSlot slot = static_cast<EventSlot>(i);
      if (e.state == EventState::kOpen && !e.more && e.holds <= 0 && hits_clear
          && t.event_empty(slot)) {
        by_row_ ? t.score_rows(slot, &e.rows) : t.scores(slot, e.score.data());
        e.carried = t.carried_away(slot);
        if (t.broken() != nullptr) {  // a sum that is not a number is never handed out
          StopReport s;
          s.stop = Stop::kInternal;
          s.event_user = e.user;
          std::snprintf(s.text, sizeof s.text, "%s", t.broken());
          stop_all(s);
          return;
        }
        e.state = EventState::kDone;
        done_.push_back(slot);
        told = true;
      } else if (e.state == EventState::kClosing) {
        n_hits_ -= static_cast<ll>(e.hits.size());
        t.clear_event(slot);
        const std::vector<double> row = std::move(e.score);
        e = Event{};
        e.score.assign(row.size(), 0.0);
        told = true;
      }
    }
    if (told) { callers_.notify_all(); }
  }
  /// Whether nothing of the event is with the host, so that the table's tracks are its last.
  bool only_in_table(EventSlot e) {
    Lock l(m_);
    const Event* v = event_at(e);
    return v != nullptr && !v->more && v->holds == 0;
  }

  Table& table_;
  bool by_row_ = false;
  Config config_;
  Tuning tune_;
  Limits limits_;
  Rules rules_;

  mutable std::mutex m_;
  std::condition_variable loop_wake_, callers_, watch_end_;
  std::uint64_t calls_ = 0;
  bool over_ = false;
  StopReport stop_;
  std::vector<Event> events_;
  std::deque<Primary> primaries_;
  std::vector<EventSlot> admit_event_;  ///< the loop thread's
  std::vector<Track> admit_track_;
  std::deque<EventSlot> done_;
  std::vector<ConsumerState> consumers_;
  std::deque<Request> posted_[kNumWork], urgent_;
  ll host_waiting_ = 0;  ///< in all the events' `host`
  std::vector<Request> recalled_;
  std::unordered_map<std::uint64_t, Taken> taken_;
  std::deque<std::unique_ptr<HostResult>> results_;
  std::vector<Want> wants_;
  std::vector<std::unique_ptr<Pulled>> pulled_;
  ll n_hits_ = 0, answer_tracks_ = 0;
  std::uint64_t next_id_ = 0, captain_id_ = 0, announced_ = 0;
  std::uint64_t opened_ = 0, closed_ = 0, submitted_ = 0, refused_ = 0, no_room_ = 0;
  double host_one_[kNumWork] = {}, host_total_[kNumWork] = {}, ratio_[kNumWork] = {};

  SeatLoop loop_;
  bool in_beat_ = false, watched_ = false;
  Clock::time_point beat_since_{};
  std::string word_;
  int spoken_ = 0;
  std::thread thread_, watcher_;
};

}  // namespace g4gpu::seats
