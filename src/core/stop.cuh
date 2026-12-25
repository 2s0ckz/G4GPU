// How a kernel ends the run and says why (docs/RISK.md V1123).
//
// A trap alone comes back as cudaErrorLaunchFailure, which any fault can be, so the kernel first writes one
// word to page-locked host memory and the host reads it when the error arrives. ONE 64-bit store: a reason
// written in several steps was found half there when 100,000 threads stopped at once. The fence is what
// CUDA's guide asks for between a write and a host that shall see it before what follows. That the host can
// still read the memory after the kernel died is measured (160 of 160 runs on a Titan V) and in no guide, so an
// empty word is possible: then the run still ends with an error, and says that the reason is missing.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "core/fatal.hh"
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <vector>
#endif

namespace g4gpu {

enum class StopReason : uint32_t { kNone = 0, kRngStream = 1, kElementSelector = 2, kWentzelTable = 3 };

/// The exit code of each reason (host/nonfinite.cuh has 4).
__host__ __device__ inline int stop_exit_code(StopReason r) { return r == StopReason::kRngStream ? 5 : 3; }

/// The same in one line, for a host program's handler (core/fatal.hh).
inline const char* stop_text(StopReason r) {
  switch (r) {
    case StopReason::kRngStream: return "a random stream was drawn past its last block (V1123)";
    case StopReason::kElementSelector: return "an electromagnetic interaction has no element selector (V1053)";
    case StopReason::kWentzelTable: return "a hadron's multiple scattering has no mean free path table (V1056)";
    default: return "a kernel stopped the run; its reason is printed above";
  }
}

inline void print_stop(StopReason r,
 uint32_t event, uint32_t purpose, uint32_t track) {
  if (r == StopReason::kRngStream) {
    std::printf("\nFATAL: a random stream was drawn past its last block. The next draw would be another track's, so\n"
                "       the program stops. A step or a nucleus has made more draws than src/core/rng.cuh allows it;\n"
                "       that is a loop that does not end, or a limit to widen there (docs/RISK.md V1123).\n"
                "       Event %u of the run's stream, purpose %u, track key ending in 0x%06x.\n", event, purpose, track);
  } else if (r == StopReason::kElementSelector) {
    std::printf("\nFATAL: an electromagnetic interaction has no element selector (Scene::elements, docs/RISK.md V1053)\n");
  } else if (r == StopReason::kWentzelTable) {
    std::printf("\nFATAL: a hadron's multiple scattering has no mean free path table (Scene::wv_lepton, docs/RISK.md V1056)\n");
  } else {
    std::printf("\nFATAL: a kernel stopped the run for reason %u, which has no text\n", static_cast<uint32_t>(r));
  }
  std::fflush(stdout);
}

#ifdef __CUDACC__
/// Where a kernel of this translation unit writes its reason. One per unit, because the engine is linked
/// without relocatable device code and its modules share no symbol; `arm_stop_word` fills them all.
static __constant__ unsigned long long* stop_word = nullptr;
inline std::vector<const void*>& stop_symbols() {
  static std::vector<const void*> v;
  return v;
}
static const bool stop_symbol_listed = (stop_symbols().push_back(&stop_word), true);

inline unsigned long long*& stop_word_host() {
  static unsigned long long* p = nullptr;
  return p;
}

/// Gives every unit the address of the word, once per process and before the first kernel that may stop.
/// A unit whose kernels never stop has no such symbol on the card, which is the one error let through.
inline cudaError_t arm_stop_word() {
  unsigned long long*& h = stop_word_host();
  if (h != nullptr) { return cudaSuccess; }
  unsigned long long* p = nullptr;
  cudaError_t e = cudaHostAlloc(reinterpret_cast<void**>(&p), sizeof *p, cudaHostAllocMapped);
  if (e != cudaSuccess) { return e; }
  *p = 0;
  unsigned long long* d = nullptr;
  e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&d), p, 0);
  for (const void* s : stop_symbols()) {
    if (e != cudaSuccess) { return e; }
    e = ::cudaMemcpyToSymbol(s, &d, sizeof d, 0, cudaMemcpyHostToDevice);
    if (e == cudaErrorInvalidSymbol) { cudaGetLastError(); e = cudaSuccess; }
  }
  if (e == cudaSuccess) { h = p; }
  return e;
}

/// Ends the program after a CUDA error. A fault on the card (an illegal address, a trap) leaves a context that is good for
/// nothing: every later call returns the same error. `std::exit` then runs the runtime's own clean-up, which unloads the
/// program's modules from that context, and with the engine's units the driver was seen to spin there for ever, on one
/// core, with the message still in stdout's buffer (docs/RISK.md V943). So: the text first, and no clean-up after a fault.
/// The card is asked again rather than the error compared with a list; an error the card survives (no memory left, a refused
/// setting) ends with `std::exit` as before.
/// A HOST PROGRAM IS NOT ENDED FROM HERE, dead card or not: its handler gets the reason and `seats::Fatal` goes up to the caller (core/fatal.hh).
[[noreturn]] inline void exit_after_cuda_error(int code, const char* why = "the card stopped; its reason is printed above") {
  std::fflush(nullptr);
  const bool dead = cudaDeviceSynchronize() != cudaSuccess;
  if (seats::fatal_handler() != nullptr) { seats::fatal(why, code, dead); }
  if (dead) { std::_Exit(code); }
  std::exit(code);
}

/// After a CUDA error: if a kernel left its reason, says it and ends the run with that reason's
/// exit code. Without one it returns, and the caller ends the run with its own.
inline void exit_if_stopped(cudaError_t e) {
  const unsigned long long* h = stop_word_host();
  const unsigned long long w = h ? *static_cast<const volatile unsigned long long*>(h) : 0ull;
  if (w == 0ull) {
    if (e == cudaErrorLaunchFailure) { std::printf("FATAL: the card stopped without a reason (719)\n"); std::fflush(stdout); }
    return;
  }
  const StopReason r = static_cast<StopReason>(w >> 60);
  print_stop(r, static_cast<uint32_t>(w >> 28), static_cast<uint32_t>(w >> 24) & 15u, static_cast<uint32_t>(w) & 0xffffffu);
  exit_after_cuda_error(stop_exit_code(r), stop_text(r));
}
#endif

/// Ends the run. On the card the kernel traps and `G4GPU_CUDA_CHECK` calls `exit_if_stopped`.
/// Not inlined: the generator asks for it at every draw, and a stepping kernel had 274 copies of the store, the fence and the trap
/// (docs/RISK.md V1195).
__host__ __device__ __noinline__ inline void stop_run(StopReason reason, uint32_t event = 0u, uint32_t purpose = 0u, uint32_t track = 0u) {
#ifdef __CUDA_ARCH__
  *static_cast<volatile unsigned long long*>(stop_word) =
      (static_cast<unsigned long long>(reason) << 60) | (static_cast<unsigned long long>(event) << 28) |
      ((purpose & 15u) << 24) | (track & 0xffffffu);
  __threadfence_system();
  __trap();
#else
  print_stop(reason, event, purpose, track & 0xffffffu);
  seats::leave(stop_exit_code(reason));  // a reaction on a host thread of a Geant4 program too
#endif
}

}  // namespace g4gpu
