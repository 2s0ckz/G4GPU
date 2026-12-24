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
#include <cstdio>
#include <cstdlib>
#include <condition_variable>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "host/seat_loop.hh"
#include "host/seat_owners.hh"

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
    for (std::size_t i = events_.size(); i > 0; --i) { free_.push_back(static_cast<EventSlot>(i - 1)); }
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
  /// Events whose sums were fetched while the last of them was at the threads, and those that ended there; after a run.
  ll fetched_early() const { return fetched_early_; }
  ll ended_at_once() const { return at_once_; }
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
    if (free_.empty()) {
      ++no_room_;
      return Answer::kNoRoomNow;
    }
    *out = free_.back();
    free_.pop_back();
    Event& e = events_[static_cast<std::size_t>(*out)];
    e.state = EventState::kOpen;
    e.user = event_user;
    e.named = false;
    e.holds = 1;
    e.away = 0;
    e.coming = 0;
    e.early = true;  // nothing of it has been on the card: its sums are 0
    e.begun = e.listed = false;
    e.more = true;
    e.told = false;
    e.owner = std::this_thread::get_id();
    owners_.opened(e.owner);
    ++opened_;
    return Answer::kOk;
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
      // Mostly the case for events sent ahead of their turn: their showers are long over when it comes.
      if (at_rest(*e)) {
        ++at_once_;
        done(event);
        callers_.notify_all();
      } else {
        wake_loop();
      }
    }
  }

  Answer event_done(EventSlot event, EventDone* out) override {
    Lock l(m_);
    if (event == kNoEvent) {
      // An event that was asked for by its slot leaves its entry here; it is known by its number.
      while (!done_.empty() && !untold(done_.front())) { done_.pop_front(); }
      if (!done_.empty()) { event = done_.front().slot; }
    }
    Event* const e = event_at(event);
    if (e == nullptr || e->state != EventState::kDone || e->told) { return over_ ? Answer::kFinished : Answer::kNothing; }
    out->event = event;
    out->event_user = e->user;
    out->carried_away = e->carried;
    e->told = true;
    --untold_;
    return Answer::kOk;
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
    if (!e->told) { --untold_; }
    ++closed_;
    // Its rows are 0 and it has no track anywhere, so the slot is free now. The memory of its lists stays with it.
    if (!e->hits.empty()) {
      n_hits_ -= static_cast<ll>(e->hits.size());
      wake_loop();
    }
    e->hits.clear();
    e->host.clear();
    std::vector<RowSum>().swap(e->rows);  // an event may have had 100,000 of them, and the next in this slot ten
    owners_.closed(e->owner);
    e->state = EventState::kFree;
    wants_.erase(std::remove_if(wants_.begin(), wants_.end(), [&](const Want& w) { return w.event == event; }), wants_.end());
    free_.push_back(event);
    if (free_.size() == 1) { callers_.notify_all(); }  // somebody may have been told that there is none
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
    const std::thread::id me = std::this_thread::get_id();
    for (auto it = urgent_.begin(); it != urgent_.end(); ++it) {
      if (it->work != Work::kHostTrack || (event != kNoEvent ? it->event != event : !may_have(it->event, me))) { continue; }
      const Request r = *it;
      urgent_.erase(it);
      out[0] = r.projectile;
      hand_out(c, r, 1, true, b);
      return Answer::kOk;
    }
    // Each event keeps its own list. One list for all was searched from its head at every call and every wake-up of a
    // waiting thread: with 65,536 tracks in it, a run that gave 1.1 tracks a photon back stood still.
    const EventSlot of = event == kNoEvent ? owners_.choice(me) : event;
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
      if (e->host.empty()) { owners_.has(of, e->owner, false); }
      host_waiting_ -= n;
      e->holds -= n - 1;  // one hold for the whole branch
      e->away -= n - 1;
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
    // Nothing of the event is left anywhere but in this branch, and its sums are here: it ends now. Through the loop it would
    // take a beat more, and with one such branch an event ten threads spent 88% of their time in that beat (docs/RISK.md V1013).
    if (r.last && e.early && e.away > 0 && e.coming == 0 && !h->captain
        && (r.n_back == 0 || !rules_.early_only_without_tracks)) {
      --e.away;
      --e.holds;
      if (at_rest(e)) {
        ++at_once_;
        done(h->request.event);
        callers_.notify_all();
      }
      return Answer::kOk;
    }
    ++e.coming;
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
        if (!over_ && e.state != EventState::kFree) {
          return Answer::kRefused;
        }
      }
      over_ = true;
      loop_wake_.notify_all();
      callers_.notify_all();
    }
    join();
    table_.close_books();
    where_.report(events_.size());
    if (where_.on) {
      std::printf("== ends of events: %llu, the sums fetched %lld times before the end, %lld events ended by their thread without another beat ==\n",
                  static_cast<unsigned long long>(opened_), fetched_early_, at_once_);
    }
    loop_.clock.report(loop_.beats());
    if (where_.on) { loop_.report_reactions(); }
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

  /// kEnding: the loop's thread is fetching its sums, without the lock. kDone keeps the slot until the caller closes it.
  enum class EventState : int { kFree = 0, kOpen, kEnding, kDone };
  struct Event {
    EventState state = EventState::kFree;
    std::uint64_t user = 0;
    ll holds = 0;
    bool more = false, told = false;
    bool named = false;  ///< the table knows whose the slot is
    std::thread::id owner;  ///< the thread that opened it, whose waits are told of its host tracks
    /// Of `holds`: host tracks waiting for a thread, and branches out with one or on their way back.
    ll away = 0;
    int coming = 0;      ///< answers of its branches that the loop has not taken yet
    bool early = false;   ///< its sums are here, and since then nothing of it has been on the card
    bool listed = false;  ///< in `on_card_`
    bool begun = false;  ///< `score` holds a part of its sums
    double carried = 0;
    ll number = 0;  ///< DoneEvent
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
    return (v.state == EventState::kFree) ? nullptr : &v;
  }
  struct DoneEvent {
    EventSlot slot;
    ll number;  ///< of all that ended, so that the entries of a slot's earlier events are seen to be old and go
  };
  /// Whether `take_branch` without a name gives this thread the event's tracks: `HostTrackOwners::choice`, for a single one.
  bool may_have(EventSlot e, std::thread::id me) const {
    return events_[static_cast<std::size_t>(e)].owner == me || !owners_.has_events(me);
  }
  bool untold(const DoneEvent& d) const {

    const Event& e = events_[static_cast<std::size_t>(d.slot)];
    return e.state == EventState::kDone && !e.told && e.number == d.number;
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

  /// With the mutex held, these three. Nothing of it is anywhere, nothing more will come, and its sums are here.
  static bool at_rest(const Event& e) { return e.state == EventState::kOpen && e.early && !e.more && e.holds == 0; }
  /// Something of it goes to the card, or a deposit does: its sums there have to be looked at again.
  void to_card(EventSlot slot) {
    Event& e = events_[static_cast<std::size_t>(slot)];
    if (rules_.early_ends_with_a_return || !e.begun) { e.early = false; }
    if (!e.listed) { on_card_.push_back(slot); }
    e.listed = true;
  }
  void done(EventSlot slot) {
    Event& e = events_[static_cast<std::size_t>(slot)];
    if (!e.begun) {
      std::fill(e.score.begin(), e.score.end(), 0.0);
      e.carried = 0;
    }
    e.state = EventState::kDone;
    e.number = ++ended_;
    done_.push_back({slot, e.number});
    ++untold_;
    // Callers that name their event never look at this list.
    if (done_.size() > 2 * events_.size() + 64) {
      done_.erase(std::remove_if(done_.begin(), done_.end(), [&](const DoneEvent& d) { return !untold(d); }), done_.end());
    }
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
    const bool unnamed = asked && w.event == kNoEvent, any = asked && !rules_.wait_names_the_event;
    const std::thread::id me = std::this_thread::get_id();
    const auto mine = [&](EventSlot q) {
      if (any || (asked && q == w.event) || (unnamed && may_have(q, me))) { return true; }
      return rules_.wait_tells_the_owner
             && (q == w.event || events_[static_cast<std::size_t>(q)].owner == me);
    };
    for (const Request& q : urgent_) { work = work || (q.work == Work::kHostTrack && mine(q.event)); }
    if (host_waiting_ > 0) {
      const bool told = rules_.wait_tells_the_owner;
      work = work || any || (unnamed && owners_.choice(me) != kNoEvent) || (told && owners_.own(me))
             || ((asked || told) && e != nullptr && !e->host.empty());
    }
    for (const auto& p : pulled_) { work = work || (asked && mine(p->request.event)); }
    if (work) {
      *r = Ready::kWork;
      return true;
    }
    if (w.room) {
      if (w.event != kNoEvent ? static_cast<ll>(primaries_.size()) < limits_.primaries : !free_.empty()) {
        *r = Ready::kRoom;
        return true;
      }
    }
    if (all_events ? untold_ > 0 : (e != nullptr && e->state == EventState::kDone && !e->told)) {
      *r = Ready::kEvent;
      return true;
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
    loop_.clock.begin();
    beats();
    loop_.clock.stop();
  }
  void beats() {
    for (;;) {
      std::uint64_t seen;
      {
        Lock l = locked();
        if (over_) { return; }
        seen = calls_;
      }
      loop_.clock.end(BeatClock::kBetween);
      if (pump()) {
        asleep_ = false;
        continue;
      }
      std::string state = (limits_.silence > 0) ? loop_.state() : std::string();
      Lock l = locked();
      loop_.clock.end(BeatClock::kBetween);
      if (!asleep_) { moved_until_ = Clock::now(); }
      asleep_ = true;
      loop_state_.swap(state);
      const auto woken = [&] { return over_ || calls_ != seen; };
      // A branch nobody comes for goes back after some beats, so beats must go on while one waits.
      if (pulled_.empty()) {
        loop_wake_.wait(l, woken);
      } else {
        loop_wake_.wait_for(l, std::chrono::microseconds(200), woken);
      }
      loop_.clock.end(BeatClock::kAsleep);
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

  /// The mutex for the loop's thread, and its word to the callers, on the loop's clock.
  Lock locked() {
    Lock l(m_, std::defer_lock);
    loop_.clock.lock([&] { l.lock(); });
    return l;
  }
  void tell_callers() {
    loop_.clock.wake([&] { callers_.notify_all(); });
  }

  ll primaries_waiting() override {
    Lock l = locked();
    return static_cast<ll>(primaries_.size());
  }
  void admit(Table& t, ll n) override {
    admit_event_.clear();
    admit_track_.clear();
    {
      Lock l = locked();
      for (ll i = 0; i < n; ++i) {
        const Primary& p = primaries_.front();
        admit_event_.push_back(p.event);
        admit_track_.push_back(p.track);
        Event& e = events_[static_cast<std::size_t>(p.event)];
        --e.holds;
        if (!e.named) { t.name_event(p.event, e.user); }
        e.named = true;
        to_card(p.event);
        primaries_.pop_front();
      }
      tell_callers();
    }
    t.admit(admit_event_.data(), admit_track_.data(), n);
  }
  int consumers(Work w) override {
    Lock l = locked();
    return servers(w);
  }
  int demand(Work w, ll ahead) override {
    Lock l = locked();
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
    Lock l = locked();
    return static_cast<int>(waiting(w));
  }
  void post(const Request* r, int n, bool urgent) override {
    Lock l = locked();
    for (int i = 0; i < n; ++i) {
      Request q = r[i];
      q.id = ++next_id_;
      q.urgent = urgent;
      Event& e = events_[static_cast<std::size_t>(q.event)];
      q.event_user = e.user;
      ++e.holds;
      e.away += (q.work == Work::kHostTrack && !urgent) ? 1 : 0;
      if (q.work == Work::kHostTrack) {
        ++table_.books.queue[static_cast<int>(q.work)].by_host;
        ++table_.books.branched;
      }
      if (urgent) {
        captain_id_ = q.id;
        urgent_.push_back(q);
      } else if (q.work == Work::kHostTrack) {
        if (e.host.empty()) { owners_.has(q.event, e.owner, true); }
        e.host.push_back(q.projectile);
        ++host_waiting_;
      } else {
        posted_[static_cast<int>(q.work)].push_back(q);
      }
    }
    tell_callers();
  }
  void recalled(std::vector<Request>* out) override {
    Lock l = locked();
    out->swap(recalled_);
    for (const Request& r : *out) { --events_[static_cast<std::size_t>(r.event)].holds; }
  }
  HostResult* result() override {
    Lock l = locked();
    if (results_.empty()) { return nullptr; }
    HostResult* r = results_.front().get();
    if (!rules_.count_held_to_last_portion && !r->booked) {
      --events_[static_cast<std::size_t>(r->request.event)].holds;  // the test's broken count
    }
    return r;
  }
  void result_done(HostResult* r) override {
    Lock l = locked();
    // Not always the front: a captain's answer may have gone before it meanwhile.
    for (auto it = results_.begin(); it != results_.end(); ++it) {
      if (it->get() != r) { continue; }
      if (r->last && rules_.count_held_to_last_portion) {
        --events_[static_cast<std::size_t>(r->request.event)].holds;
      }
      if (r->branch) {
        Event& e = events_[static_cast<std::size_t>(r->request.event)];
        --e.coming;
        e.away -= (r->last && !r->captain) ? 1 : 0;
        if (!r->tracks.empty()) { to_card(r->request.event); }
        if (at_rest(e)) { done(r->request.event); }
      } else {
        to_card(r->request.event);  // the deposit of a reaction is on its way there, even if nothing else is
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
    tell_callers();
  }
  int hit_room() override {
    Lock l = locked();
    return static_cast<int>(std::max<ll>(0, limits_.hits - n_hits_));
  }
  void hits(const Hit* h, int n) override {
    Lock l = locked();
    for (int i = 0; i < n; ++i) { events_[static_cast<std::size_t>(h[i].event)].hits.push_back(h[i]); }
    n_hits_ += n;
    tell_callers();
  }
  void ratios(const double* ratio) override {
    Lock l = locked();
    std::copy_n(ratio, kNumWork, ratio_);
  }
  double host_seconds(Work w) override {
    Lock l = locked();
    return host_one_[static_cast<int>(w)];
  }

  /// Which of the events that end now has a sum that is no number; the first when it is a track that was none.
  std::size_t broken_one(std::size_t rows) const {
    for (std::size_t i = 0; i < ending_.size(); ++i) {
      bool ok = true;
      if (by_row_) {
        for (const RowSum& r : left_rows_[i]) { ok = ok && std::isfinite(r.mev); }
      } else {
        for (std::size_t r = 0; r < rows; ++r) { ok = ok && std::isfinite(left_[i * (rows + 1) + r]); }
      }
      if (!ok) { return i; }
    }
    return 0;
  }
  /// Both in the order of their rows, each row once.
  static void add_rows(std::vector<RowSum>* to, const std::vector<RowSum>& more) {
    std::vector<RowSum> all;
    all.reserve(to->size() + more.size());
    auto a = to->begin();
    for (const RowSum& m : more) {
      while (a != to->end() && a->row < m.row) { all.push_back(*a++); }
      const double had = (a != to->end() && a->row == m.row) ? (a++)->mev : 0;
      all.push_back({m.row, had + m.mev});
    }
    all.insert(all.end(), a, to->end());
    to->swap(all);
  }
  /// G4GPU_LOOP_PROFILE=1: where the open events are, in every 16th beat, because a card that waits for events and one that
  /// waits for the threads to close them look the same from outside: few tracks a launch.
  struct WhereEvents {
    static constexpr int kEvery = 16;
    enum : int { kCard = 0, kUnseated, kThreads, kFilling, kEnds, kDone, kN };
    bool on = false;
    long long beats = 0, looks = 0, n[kN] = {};
    WhereEvents() {
      const char* v = std::getenv("G4GPU_LOOP_PROFILE");
      on = v != nullptr && v[0] != '\0' && v[0] != '0';
    }
    void report(std::size_t slots) const {
      if (looks == 0) { return; }
      static const char* const kName[kN] = {"with a track on the card", "primaries or reactions on their way", "its last tracks at the threads",
                                            "nothing of it anywhere, its thread may still send", "about to end", "ended, its thread has not closed it"};
      std::printf("== where the events are (mean of %lld beats, %zu slots) ==\n", looks, slots);
      for (int k = 0; k < kN; ++k) { std::printf("  %10.1f  %s\n", static_cast<double>(n[k]) / static_cast<double>(looks), kName[k]); }
    }
  };
  /// Called with the mutex held.
  void look_where(Table& t) {
    using W = WhereEvents;
    ++where_.looks;
    for (std::size_t i = 0; i < events_.size(); ++i) {
      const Event& e = events_[i];
      if (e.state == EventState::kFree) { continue; }
      ++where_.n[e.state == EventState::kDone     ? W::kDone
                 : e.state == EventState::kEnding ? W::kEnds
                 : e.named && !t.event_empty(static_cast<EventSlot>(i)) ? W::kCard
                 : e.holds > e.away + (e.more ? 1 : 0) ? W::kUnseated
                 : e.away > 0 ? W::kThreads
                 : e.more     ? W::kFilling
                              : W::kEnds];
    }
  }

  /// The events whose last track has ended. The lock is held while lists change hands, not while the card is asked: every
  /// thread of a Geant4 program that opens, fills or closes an event waits for it.
  void end_events(Table& t, bool hits_clear) {
    {
      Lock l = locked();
      if (where_.on && ++where_.beats % WhereEvents::kEvery == 0) { look_where(t); }
    }
    if (!hits_clear || on_card_.empty()) { return; }
    // An event's sums are fetched once each time it has nothing left on the card and no reaction at a thread, whatever else it waits
    // for: a track of its a thread has, mostly for good, or the word that no more will come, which the hybrid gives at the event's
    // turn. Then the last of these ends it on the caller's own thread. Until something of it goes to the card again it is on no list.
    const auto ended = std::stable_partition(on_card_.begin(), on_card_.end(), [&](EventSlot e) { return !t.event_empty(e); });
    if (ended == on_card_.end()) { return; }
    ending_.clear();
    {
      Lock l = locked();
      const auto held = std::stable_partition(ended, on_card_.end(), [&](EventSlot slot) {
        const Event& e = events_[static_cast<std::size_t>(slot)];
        return e.holds > 0 && !(rules_.early_sums && e.holds == e.away + (e.more ? 1 : 0));
      });
      ending_.assign(held, on_card_.end());
      for (EventSlot slot : ending_) {
        Event& e = events_[static_cast<std::size_t>(slot)];
        e.listed = false;
        if (e.holds == 0) { e.state = EventState::kEnding; }
      }
      on_card_.erase(held, on_card_.end());
    }
    if (ending_.empty()) { return; }
    const std::size_t rows = static_cast<std::size_t>(t.n_scores());
    const int n = static_cast<int>(ending_.size());
    if (by_row_) {
      left_.resize(ending_.size());
      left_rows_.resize(ending_.size());
      t.end_events_by_row(ending_.data(), n, left_rows_.data(), left_.data());
    } else {
      left_.resize(ending_.size() * (rows + 1));
      t.end_events(ending_.data(), n, left_.data());
    }
    Lock l = locked();
    if (t.broken() != nullptr) {  // a sum that is not a number is never handed out
      StopReport s;
      s.stop = Stop::kInternal;
      s.event_user = events_[static_cast<std::size_t>(ending_[broken_one(rows)])].user;
      std::snprintf(s.text, sizeof s.text, "%s", t.broken());
      stop_all(s);
      return;
    }
    for (std::size_t i = 0; i < ending_.size(); ++i) {
      const EventSlot slot = ending_[i];
      Event& e = events_[static_cast<std::size_t>(slot)];
      const bool add = e.begun && rules_.early_sums_add;
      const double* const row = left_.data() + (by_row_ ? i : i * (rows + 1));
      const double carried = by_row_ ? row[0] : row[rows];
      if (by_row_) {
        add ? add_rows(&e.rows, left_rows_[i]) : e.rows.swap(left_rows_[i]);
      } else if (add) {
        for (std::size_t r = 0; r < rows; ++r) { e.score[r] += row[r]; }
      } else {
        std::copy_n(row, rows, e.score.begin());
      }
      e.carried = (add ? e.carried : 0) + carried;
      e.begun = true;
      if (e.state == EventState::kEnding || e.holds == 0) {  // the last word on it may have come while the card was asked
        done(slot);
      } else {
        e.early = true;
        ++fetched_early_;
      }
    }
    tell_callers();
  }

  void beat_done(Table& t, bool hits_clear) override {
    // An event's last tracks, asked for: they leave the table with everything that will come of them.
    std::vector<Want> wants;
    {
      Lock l = locked();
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
        Lock l = locked();
        if (event_at(e) != nullptr) { wants_.push_back(w); }
        continue;
      }
      p->tracks.resize(static_cast<std::size_t>(n));
      p->beat = loop_.beats();
      p->request.event = e;
      p->request.work = Work::kHostTrack;
      t.books.branched += static_cast<std::uint64_t>(n);
      Lock l = locked();
      p->request.id = ++next_id_;
      p->request.event_user = events_[static_cast<std::size_t>(e)].user;
      ++events_[static_cast<std::size_t>(e)].holds;
      ++events_[static_cast<std::size_t>(e)].away;
      pulled_.push_back(std::move(p));
      tell_callers();
    }

    send_back_branches();
    end_events(t, hits_clear);
  }
  void send_back_branches() {
    Lock l = locked();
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
      ++events_[static_cast<std::size_t>(h->request.event)].coming;
      answer_tracks_ += static_cast<ll>(h->tracks.size());
      results_.push_back(std::move(h));
      ++calls_;
      pulled_.erase(pulled_.begin() + static_cast<std::ptrdiff_t>(i));
    }
  }
  /// Whether nothing of the event is with the host, so that the table's tracks are its last.
  bool only_in_table(EventSlot e) {
    Lock l = locked();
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
  std::deque<DoneEvent> done_;
  HostTrackOwners owners_;
  std::vector<EventSlot> free_;   ///< slots nobody has open
  std::vector<EventSlot> on_card_, ending_;  ///< events the card has had something of since their sums were fetched, and those fetched now: the loop thread's
  std::vector<double> left_;
  std::vector<std::vector<RowSum>> left_rows_;
  ll ended_ = 0, untold_ = 0, fetched_early_ = 0, at_once_ = 0;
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
  // The loop asleep: since when nothing has moved, and what it saw last. `asleep_` is written by the loop's thread, read by the watcher.
  std::atomic<bool> asleep_{false};
  Clock::time_point moved_until_{};
  std::string loop_state_;
  WhereEvents where_;
  int waiting_ = 0;  ///< callers in `wait`
  std::thread thread_, watcher_;
};

}  // namespace g4gpu::seats
