// What the card has: its free memory, and how many threads the device stack is reserved for. The engine plans its pools
// by these two, so a test can ask what it would plan on a card that is not in the machine (test_small_cards).
//
// A program that never calls `pretend_card` gets CUDA's own answers. There is no environment variable for it: an engine that
// believes in less memory than there is only runs slower, but one that believes in more would page.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

#include "host/device_select.cuh"

namespace g4gpu::host {

struct PretendedCard {
  std::size_t bytes = 0;  ///< 0: nobody pretends
  int units = 0;          ///< streaming multiprocessors
  int threads = 0;        ///< resident threads of each
};
inline PretendedCard& pretended_card() {
  static PretendedCard c;
  return c;
}

/// The threads that CUDA reserves the device stack for: all that the card can hold, whatever a launch asks for (docs/RISK.md V190).
inline std::size_t card_threads_of_its_own() {
  const cudaDeviceProp& p = select_device().prop;
  return static_cast<std::size_t>(p.multiProcessorCount) * static_cast<std::size_t>(p.maxThreadsPerMultiProcessor);
}
inline std::size_t card_threads() {
  const PretendedCard& c = pretended_card();
  return c.bytes != 0 ? static_cast<std::size_t>(c.units) * static_cast<std::size_t>(c.threads) : card_threads_of_its_own();
}

/// `cudaMemGetInfo`. For a pretended card what is in use here is in use there, but for the stack of the threads that it does not have.
inline cudaError_t card_memory(std::size_t* free_bytes, std::size_t* total_bytes) {
  const cudaError_t e = cudaMemGetInfo(free_bytes, total_bytes);
  const PretendedCard& c = pretended_card();
  if (e != cudaSuccess || c.bytes == 0) { return e; }
  std::size_t stack = 0;
  cudaDeviceGetLimit(&stack, cudaLimitStackSize);
  const std::size_t own = card_threads_of_its_own(), there = card_threads();
  const std::size_t less = own > there ? stack * (own - there) : 0;
  const std::size_t in_use = *total_bytes - *free_bytes;
  const std::size_t used = in_use > less ? in_use - less : 0;
  *free_bytes = c.bytes > used ? c.bytes - used : 0;
  *total_bytes = c.bytes;
  return e;
}

/// For a test, before its engine is made: the engine plans as on a card of @p bytes with @p units times @p threads. 0 bytes: as it is.
inline void pretend_card(std::size_t bytes, int units, int threads) { pretended_card() = {bytes, units, threads}; }

}  // namespace g4gpu::host
