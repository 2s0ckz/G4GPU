// A card test that dies in a kernel says why, as the engine does (docs/RISK.md V1123).
//
// A kernel that must stop writes its reason into one word of host memory and traps. The engine reads the word in
// G4GPU_CUDA_CHECK; the tests check their launches in ways of their own, and a table that a scene lacked showed as
// "illegal access" or 719 (test_lepton_transport's lead slab, V1125). Called first in main, this gives the kernels the word
// and prints the reason when the program ends, however the test ends itself. The test's verdict and exit code stay its own.
#pragma once
#include <cstdio>
#include <cstdlib>

#include "core/stop.cuh"

inline void report_stops() {
#ifdef __CUDACC__
  // No card, or no kernel here that can stop: the test finds that out itself.
  if (g4gpu::arm_stop_word() != cudaSuccess) { cudaGetLastError(); return; }
  std::atexit([] {
    const unsigned long long w = *static_cast<const volatile unsigned long long*>(g4gpu::stop_word_host());
    if (w == 0ull) { return; }
    g4gpu::print_stop(static_cast<g4gpu::StopReason>(w >> 60), static_cast<uint32_t>(w >> 28),
                      static_cast<uint32_t>(w >> 24) & 15u, static_cast<uint32_t>(w) & 0xffffffu);
  });
#endif
}
