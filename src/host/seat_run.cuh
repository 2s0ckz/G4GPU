// The standalone engine on the seat scheduler: a window of events goes in, and every shower of it ends, of
// whatever size, at whatever table. docs/RISK.md V1000-V1004.
#pragma once
#include <memory>
#include <string>

#include "host/seat_service.hh"
#include "host/seat_table.cuh"

namespace g4gpu::host {

inline seats::Tuning seat_tuning() {
  seats::Tuning t;
  seat_grants(&t);
  // Everything that is ready steps while the table has room: the order costs no digit and a pass over tracks
  // that then do not step is a pass for nothing. The queues hold the steps that may file to a million.
  t.launch_cap = seat_env("G4GPU_SEATS_LAUNCH", 1 << 23);
  t.ready_target = seat_env("G4GPU_SEATS_READY", 1 << 21);
  t.admit_first = seat_env("G4GPU_SEATS_ADMIT", static_cast<int>(t.admit_first));
  t.working_set = seat_env("G4GPU_SEATS_SET", 1 << 21);
  return t;
}

/// What the engine's own run asks of the seats. The engine sees this and `seat_windows` and never the table's class:
/// an `extern template` line does not hold back the members a class defines in its body, so transport_run.obj had a
/// copy of all of them, and the linker took whichever it met first.
class SeatWindows {
 public:
  virtual ~SeatWindows() = default;
  virtual bool window(const void* primaries, int n, unsigned int key_base, const RunKey& run_key,
                      std::uint32_t event_base) = 0;
  virtual std::string why() const = 0;
  virtual const NonFiniteTrack& nonfinite() const = 0;
  virtual const seats::Ledger& ledger() const = 0;
  virtual long long beats() const = 0;
};

/// The loop's outside when there are no host threads: a window of primaries already on the device, whose
/// events keep the score column the two-copy loop gave them.
template <typename real_t, typename StepHook>
class SeatRun final : public SeatWindows, public seats::Outside {
 public:
  explicit SeatRun(const SeatEngine<real_t, StepHook>& e)
      : tune_(seat_tuning()), table_(e, tune_, fraction(), 0), loop_(table_, *this, config(), tune_) {}

  /// Runs `n` events to their end. False when it stopped; `why` says at what.
  bool window(const void* primaries, int n, unsigned int key_base, const RunKey& run_key,
              std::uint32_t event_base) override {
    table_.run_key(run_key, event_base);
    table_.sizes_clear();
    prim_ = static_cast<const Primary<real_t>*>(primaries);
    n_ = n;
    next_ = 0;
    key_base_ = key_base;
    long long still = 0;
    while (!(next_ == n_ && !loop_.captain_on() && table_.empty())) {
      still = loop_.beat() ? 0 : still + 1;
      if (loop_.stop().stop != seats::Stop::kNone) { return false; }
      if (still > 4LL * tune_.react_age) {  // a reaction waits for company at most `react_age` beats
        stuck_ = "the scheduler has work left and moves nothing: " + loop_.state();
        return false;
      }
    }
    table_.flush_deposits();
    if (!table_.finite()) {
      stuck_ = table_.broken();
      return false;
    }
    table_.close_books();
    table_.books.events_opened += static_cast<std::uint64_t>(n);
    table_.books.events_closed += static_cast<std::uint64_t>(n);
    if (!table_.books.closes()) {
      stuck_ = "the ledger does not close: a track was lost or counted twice";
      return false;
    }
    table_.report_profile();
    table_.sizes_report(n, event_base);
    return true;
  }
  const NonFiniteTrack& nonfinite() const override { return table_.nonfinite(); }
  std::string why() const override { return stuck_.empty() ? stop_text(loop_.stop()) : stuck_; }
  const seats::Ledger& ledger() const override { return table_.books; }
  long long beats() const override { return loop_.beats(); }

  seats::ll primaries_waiting() override { return n_ - next_; }
  void admit(seats::Table&, seats::ll n) override {
    table_.seed(prim_, next_, n, key_base_);
    next_ += static_cast<int>(n);
  }
  int consumers(seats::Work) override { return 0; }
  int demand(seats::Work, seats::ll) override { return 0; }
  int posted(seats::Work) override { return 0; }
  void post(const seats::Request*, int, bool) override {}
  void recalled(std::vector<seats::Request>* out) override { out->clear(); }
  seats::HostResult* result() override { return nullptr; }
  void result_done(seats::HostResult*) override {}
  int hit_room() override { return 0; }
  void hits(const seats::Hit*, int) override {}
  void beat_done(seats::Table&, bool) override {}
  void ratios(const double*) override {}
  double host_seconds(seats::Work) override { return 0; }

 private:
  static double fraction() {
    const char* v = std::getenv("G4GPU_SEAT_FRACTION");
    return (v != nullptr && v[0] != '\0') ? std::atof(v) : 1.0;
  }
  static seats::Config config() {
    seats::Config c;
    for (seats::Side& s : c.side) { s = seats::Side::kDeviceOnly; }
    return c;
  }
  static std::string stop_text(const seats::StopReport& s) { return s.text; }

  seats::Tuning tune_;
  SeatTable<real_t, StepHook> table_;
  seats::SeatLoop loop_;
  const Primary<real_t>* prim_ = nullptr;
  int n_ = 0, next_ = 0;
  unsigned int key_base_ = 0;
  std::string stuck_;
};

/// Not inline, so that the `extern template` line below holds.
template <typename real_t, typename StepHook>
std::unique_ptr<SeatWindows> seat_windows(const SeatEngine<real_t, StepHook>& e) {
  return std::make_unique<SeatRun<real_t, StepHook>>(e);
}

/// A table with the service in front of it. The table goes last: the service's thread works in it.
template <typename real_t, typename StepHook>
struct SeatServer {
  SeatTable<real_t, StepHook> table;
  seats::SeatService service;
  SeatServer(const SeatEngine<real_t, StepHook>& e, const seats::Config& c, const seats::Tuning& t)
      : table(e, t, c.seat_fraction, c.open_events, &c), service(table, c, t, seats::SeatService::Limits{}) {}
};

/// The first of the arena goes to the hits when the caller scores for itself: room for one deposit from every
/// step of a full launch.
template <typename real_t, typename StepHook>
std::shared_ptr<seats::Service> serve_seats(SeatEngine<real_t, StepHook> e, const seats::Config& config) {
  const seats::Tuning t = seat_tuning();
  if (config.scoring == seats::Scoring::kHits) {
    if constexpr (std::is_same<StepHook, StepTap<real_t>>::value) {
      const std::size_t most = e.arena_bytes / 16 / sizeof(DepositRecord<real_t>);
      const std::size_t n = std::min<std::size_t>(most, static_cast<std::size_t>(t.launch_cap) + 65536);
      const std::size_t bytes = TrackSlab::align_up(n * sizeof(DepositRecord<real_t>));
      e.hook.deposits = reinterpret_cast<DepositRecord<real_t>*>(e.arena);
      e.hook.deposit_capacity = static_cast<int>(n);
      e.arena += bytes;
      e.arena_bytes -= bytes;
    } else {
      std::printf("\nFATAL: hits are the stock hook's; an engine with its own hook scores sums.\n");
      seats::leave(3);
    }
  }
  if (config.seat_bytes > 0) { e.arena_bytes = std::min(e.arena_bytes, config.seat_bytes); }
  auto s = std::make_shared<SeatServer<real_t, StepHook>>(e, config, t);
  return std::shared_ptr<seats::Service>(s, &s->service);
}

// The stock engine's, in a unit of its own (host/transport_run_seats.cu).
#ifndef G4GPU_SEATS_UNIT
extern template std::unique_ptr<SeatWindows> seat_windows<double, StepTap<double>>(
    const SeatEngine<double, StepTap<double>>&);
extern template std::shared_ptr<seats::Service> serve_seats<double, StepTap<double>>(
    SeatEngine<double, StepTap<double>>, const seats::Config&);
#endif

}  // namespace g4gpu::host
