// Where the wall time of the loop's thread goes, part by part of a beat. Plain C++17. G4GPU_LOOP_PROFILE=1.
//
// WHY: a beat's launches can be timed on the card, but between them this thread waits for the card, for the mutex that every
// caller takes, and for a processor, and only a clock on the thread itself sees the three apart. `end` is called at the end of
// a part and gives it the time since the last mark, so nothing is left out: the parts add up to the thread's whole time.
#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
#ifdef _WIN32
#include <intrin.h>
// Declared here and not by <windows.h>, whose macros (min, max, small) reach into every header after it.
extern "C" __declspec(dllimport) int __stdcall QueryThreadCycleTime(void* thread, unsigned long long* cycles);
extern "C" __declspec(dllimport) void* __stdcall GetCurrentThread(void);
#endif

namespace g4gpu::seats {

class BeatClock {
 public:
  enum Part : int { kAnswers = 0, kCensus, kPlan, kLayOut, kSeat, kSteps, kFinish, kReactions, kHits, kEvents, kAsleep, kBetween, kParts };

  BeatClock() {
    const char* v = std::getenv("G4GPU_LOOP_PROFILE");
    on = v != nullptr && v[0] != '\0' && v[0] != '0';
  }
  bool on = false;

  /// On the loop's thread, before its first beat.
  void begin() {
    if (!on) { return; }
    from_ = last_ = Clock::now();
#ifdef _WIN32
    ticks_ = __rdtsc();
    QueryThreadCycleTime(GetCurrentThread(), &cycles_);
#endif
  }
  void end(Part p) {
    if (!on) { return; }
    const auto now = Clock::now();
    ns_[p] += ns(now - last_);
    last_ = now;
  }
  /// The same thread's waits for the mutex and its calls that wake others, which lie WITHIN the parts above.
  template <typename F>
  void lock(F&& f) { within(&lock_ns_, &locks_, f); }
  template <typename F>
  void wake(F&& f) { within(&wake_ns_, &wakes_, f); }

  /// On the loop's thread, after its last beat.
  void stop() {
    if (!on) { return; }
    all_ = ns(Clock::now() - from_);
#ifdef _WIN32
    unsigned long long c = 0;
    QueryThreadCycleTime(GetCurrentThread(), &c);
    const unsigned long long t = __rdtsc() - ticks_;
    if (t > 0) { busy_ = static_cast<double>(c - cycles_) / static_cast<double>(t); }
#endif
  }
  void report(long long beats) const {
    if (!on || beats <= 0) { return; }
    static const char* const kName[kParts] = {"answers and branches taken back", "census: the scan, and the wait for the card",
                                              "plan and captain", "lay out", "tracks onto seats", "launches of steps", "finish of the steps",
                                              "reactions and tracks for the host", "hits", "events: asked, closed, handed over",
                                              "asleep, nothing to do", "between two beats"};
    std::printf("== the loop's thread, microseconds a beat (%lld beats, %.1f ms) ==\n", beats, 1e-6 * static_cast<double>(all_));
    for (int p = 0; p < kParts; ++p) {
      if (ns_[p] > 0) { std::printf("  %10.1f  %s\n", per(ns_[p], beats), kName[p]); }
    }
    std::printf("  of these %.1f for the mutex (%.1f times) and %.1f to wake callers (%.1f times)\n", per(lock_ns_, beats),
                static_cast<double>(locks_) / static_cast<double>(beats), per(wake_ns_, beats),
                static_cast<double>(wakes_) / static_cast<double>(beats));
    // The driver spins while it waits for the card. So a thread that neither sleeps nor waits for the mutex and still has less than
    // the whole of a processor was put off it by others.
    if (busy_ >= 0) { std::printf("  the thread had a processor for %.0f%% of its time\n", 100 * busy_); }
  }

 private:
  using Clock = std::chrono::steady_clock;
  static long long ns(Clock::duration d) { return std::chrono::duration_cast<std::chrono::nanoseconds>(d).count(); }
  static double per(long long n, long long beats) { return 1e-3 * static_cast<double>(n) / static_cast<double>(beats); }
  template <typename F>
  void within(long long* sum, long long* times, F& f) {
    if (!on) {
      f();
      return;
    }
    const auto t = Clock::now();
    f();
    *sum += ns(Clock::now() - t);
    ++*times;
  }

  Clock::time_point from_{}, last_{};
  long long ns_[kParts] = {}, all_ = 0, lock_ns_ = 0, locks_ = 0, wake_ns_ = 0, wakes_ = 0;
  unsigned long long ticks_ = 0, cycles_ = 0;
  double busy_ = -1;
};

}  // namespace g4gpu::seats
