// The memory for the scorers' sums where each copy number has a slot (docs/RISK.md V1216). The engine keeps 8 bytes for each slot and event of a batch, on the card and in the computer,
// and never takes fewer than 1024 events.
//
// Asked before the engine is given the scene. On Windows a card that is full does not refuse: its memory is paged into the computer's, and the run crawls.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <string>

#include <cuda_runtime.h>

#include "g4/G4Refusal.hh"
#include "host/device_select.cuh"

#ifdef _WIN32
// Declared as windows.h does it, without its macros (min, max, small ...) in every program.
struct _MEMORYSTATUSEX;
extern "C" __declspec(dllimport) int __stdcall GlobalMemoryStatusEx(_MEMORYSTATUSEX*);
#else
#include <unistd.h>
#endif

namespace g4gpu::g4 {

struct FreeMemory { std::size_t card = 0, computer = 0; };  ///< bytes; 0 where nobody can say

inline std::size_t FreeOfComputer() {
#ifdef _WIN32
  struct { unsigned long length, load; unsigned long long total, free, rest[5]; } m{};
  m.length = sizeof m;
  if (GlobalMemoryStatusEx(reinterpret_cast<_MEMORYSTATUSEX*>(&m)) != 0) { return static_cast<std::size_t>(m.free); }
#else
  const long pages = sysconf(_SC_AVPHYS_PAGES), size = sysconf(_SC_PAGESIZE);
  if (pages > 0 && size > 0) { return static_cast<std::size_t>(pages) * static_cast<std::size_t>(size); }
#endif
  return 0;
}
/// Opens a context on the card that the engine will take.
inline FreeMemory FreeMemoryNow() {
  FreeMemory f{0, FreeOfComputer()};
  std::size_t all = 0;
  if (g4gpu::host::select_device().count > 0 && cudaMemGetInfo(&f.card, &all) != cudaSuccess) { f.card = 0; }
  return f;
}
/// Whom the run manager asks. A test puts numbers of its own here.
inline FreeMemory (*&AskMemory())() {
  static FreeMemory (*ask)() = &FreeMemoryNow;
  return ask;
}

/// The most events that a batch may have with @p slots for a quarter of the computer's free memory: the tracks, the reactions and the program itself need the rest.
/// Ends the program where that, or a quarter of the card's, is less than the engine's least batch. A quarter, because what the engine itself needs is known only inside its Upload.
inline long long MostEvents(std::size_t slots, const FreeMemory& f) {
  constexpr long long kLeastBatch = 1024;
  const std::size_t event = sizeof(double) * slots;
  const auto fits = [&](std::size_t memory, const char* where) {
    const long long fit = memory == 0 ? (1LL << 40) : static_cast<long long>(memory / 4 / event);
    if (fit < kLeastBatch) {
      char t[600];
      std::snprintf(t, sizeof t, "Each slot has a sum for each of at least %lld events. That is %.3g GB; %.3g GB are free %s, and a quarter of it is the most for the sums.\n"
                    "  Two ways out: fewer copy numbers (copies with one number share a slot), or a sum over the run instead of a hits map: a G4VoxelGrid with G4PSEnergyDeposit3D has one "
                    "for each cell, and a program without G4THitsMap.hh one for each scorer.", kLeastBatch, double(event) * double(kLeastBatch) / 1073741824.0,
                    double(memory) / 1073741824.0, where);
      Refuse(("scorers read event by event with " + std::to_string(slots) + " slots, one for each copy number").c_str(), t);
    }
    return fit;
  };
  fits(f.card, "on the card");  // a larger batch than that the engine itself fits in beside its tracks (V1127)
  return fits(f.computer, "in the computer");
}

}  // namespace g4gpu::g4
