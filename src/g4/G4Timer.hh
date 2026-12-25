// G4Timer: time by the clock and time of the processor between Start and Stop. The engine's threads count as user time, the card does not.
#pragma once
#include <chrono>
#include <ctime>
#include <iomanip>
#include <ostream>
#include <sstream>

#include "g4/G4Exception.hh"
#include "g4/G4Types.hh"

#ifdef _WIN32
// Declared as windows.h does it, without its macros (min, max, small ...) in every program.
struct _FILETIME;
extern "C" __declspec(dllimport) void* __stdcall GetCurrentProcess(void);
extern "C" __declspec(dllimport) int __stdcall GetProcessTimes(void*, _FILETIME*, _FILETIME*, _FILETIME*, _FILETIME*);
#else
#include <sys/times.h>
#include <unistd.h>
#endif

class G4Timer {
 public:
  void Start() {
    valid_ = false;
    start_ = Now();
  }
  void Stop() {
    stop_ = Now();
    valid_ = true;
  }
  G4bool IsValid() const { return valid_; }
  const char* GetClockTime() const {
    const std::time_t t = std::time(nullptr);
    return std::asctime(std::localtime(&t));
  }
  G4double GetRealElapsed() const {
    Valid("G4Timer::GetRealElapsed()");
    return std::chrono::duration<G4double>(stop_.real - start_.real).count();
  }
  G4double GetSystemElapsed() const {
    Valid("G4Timer::GetSystemElapsed()");
    return stop_.system - start_.system;
  }
  G4double GetUserElapsed() const {
    Valid("G4Timer::GetUserElapsed()");
    return stop_.user - start_.user;
  }

  /// Of the port: the time of the processor that this process has had, user and system.
  static G4double ProcessorSeconds() { const Moment t = Now(); return t.user + t.system; }

 private:
  struct Moment {
    std::chrono::high_resolution_clock::time_point real;
    G4double user = 0, system = 0;
  };
  static Moment Now() {
    Moment t;
#ifdef _WIN32
    unsigned long long created = 0, ended = 0, kernel = 0, user = 0;  // 100 ns
    const auto as = [](unsigned long long& u) { return reinterpret_cast<_FILETIME*>(&u); };
    if (GetProcessTimes(GetCurrentProcess(), as(created), as(ended), as(kernel), as(user)) != 0) {
      t.user = 1e-7 * static_cast<G4double>(user);
      t.system = 1e-7 * static_cast<G4double>(kernel);
    }
#else
    tms u{};
    times(&u);
    t.user = static_cast<G4double>(u.tms_utime) / sysconf(_SC_CLK_TCK);
    t.system = static_cast<G4double>(u.tms_stime) / sysconf(_SC_CLK_TCK);
#endif
    t.real = std::chrono::high_resolution_clock::now();
    return t;
  }
  void Valid(const char* call) const {
    if (!valid_) { G4Exception(call, "InvalidCondition", FatalException, "Timer not stopped or times not recorded!"); }
  }
  Moment start_, stop_;
  G4bool valid_ = false;
};

inline std::ostream& operator<<(std::ostream& os, const G4Timer& t) {
  std::stringstream s;
  s << std::fixed;
  if (!t.IsValid()) { return os << "User=****s Real=****s Sys=****s"; }
  s << "User=" << t.GetUserElapsed() << "s Real=" << t.GetRealElapsed() << "s Sys=" << t.GetSystemElapsed() << "s";
  if (t.GetRealElapsed() > 1.0e-6) { s << std::setprecision(1) << " [Cpu=" << (t.GetUserElapsed() + t.GetSystemElapsed()) / t.GetRealElapsed() * 100. << "%]"; }
  return os << s.str();
}
