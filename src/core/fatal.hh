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
  explicit Fatal(const char* why, bool dead = false) : std::runtime_error(why), card_dead(dead) {}
  /// A fault on the card and not a refusal: its context is good for nothing any more. The host program may not launch or free anything
  /// after this, and must end by `std::_Exit` once its own files are written: the CUDA runtime's clean-up, at `std::exit` or
  /// at the return from main, was seen to spin for ever on such a context (docs/RISK.md V943).
  bool card_dead;
};
using FatalHandler = void (*)(const char* why);
inline FatalHandler& fatal_handler() {
  static FatalHandler h = nullptr;
  return h;
}
[[noreturn]] inline void fatal(const char* why, int exit_code = 3, bool card_dead = false) {
  if (const FatalHandler h = fatal_handler()) {
    h(why);
    throw Fatal(why, card_dead);
  }
  std::printf("\nFATAL: %s\n", why);
  std::exit(exit_code);
}
/// For the places that have printed their reason at length already. The card is alive: what follows a FAILED CUDA CALL ends by
/// `exit_after_cuda_error` (core/stop.cuh).
[[noreturn]] inline void leave(int exit_code) {
  if (fatal_handler() != nullptr) { fatal("the engine refused; its reason is printed above", exit_code); }
  std::exit(exit_code);
}

}  // namespace g4gpu::seats
