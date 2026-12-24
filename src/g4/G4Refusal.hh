// What this port does with a call that Geant4 answers and it cannot: it names the call, says what to use instead, and ends the program.
//
// The other way, returning zero or taking a setting and doing nothing with it, gives a run whose numbers look like measurements. docs/SURFACE.md
// has every class and setter of src/g4 with what becomes of it: it works as in Geant4, it refuses, or it has no effect on any result.
#pragma once
#include <cstdio>
#include <cstdlib>

namespace g4gpu::g4 {

[[noreturn]] inline void Refuse(const char* what, const char* instead) {
  std::printf("\nFATAL: %s\n  %s\n", what, instead);
  std::fflush(stdout);
  std::exit(2);
}

/// Where a quantity of single steps is to be had. One sentence for the scorers, the builder's buttons and the aggregated step.
inline constexpr const char* kUseStepTally =
    "The kernels add up only the energy deposit. Track length, flux and number of steps come from a step tally: StepTally in "
    "src/core/step_hook.cuh, README \"Step-level scoring\".";

}  // namespace g4gpu::g4
