#pragma once
// How the engine ends when it cannot go on: by itself in the standalone program, through a handler in a host
// program. Included by every header whose tables are read or built in `TransportEngine::Upload`; it includes
// nothing of the engine's.

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace g4gpu::seats {

/// What the engine does when it cannot go on: a CUDA error, a table that does not fit, a scene it refuses. The
/// standalone program prints the reason and ends. A HOST PROGRAM MUST NOT BE ENDED FROM IN HERE, so it sets a
/// handler (once, before it uploads anything): the handler is given the reason, on whichever thread met it, and
/// when it returns `Fatal` is thrown. `Upload` and `Serve` let it through to their caller; the service's
/// own thread turns it into a stop, which every call then reports (`Stop::kInternal`).
struct Fatal : std::runtime_error {
  using std::runtime_error::runtime_error;
};
using FatalHandler = void (*)(const char* why);
inline FatalHandler& fatal_handler() {
  static FatalHandler h = nullptr;
  return h;
}
[[noreturn]] inline void fatal(const char* why, int exit_code = 3) {
  if (const FatalHandler h = fatal_handler()) {
    h(why);
    throw Fatal(why);
  }
  std::printf("\nFATAL: %s\n", why);
  std::exit(exit_code);
}
/// For the places that have printed their reason at length already.
[[noreturn]] inline void leave(int exit_code) {
  if (fatal_handler() != nullptr) { fatal("the engine refused; its reason is printed above", exit_code); }
  std::exit(exit_code);
}

}  // namespace g4gpu::seats
