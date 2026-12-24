// P15's interaction kernel for G4HadronStoppingProcess - Bertini AND FTFP. In its first form, September 2026, ptxas took 660 s and
// 19,770 MB; as it was in 8fa5d53 the unit took 1,982 s with the front end's two minutes. How it is compiled now: docs/RISK.md V942.
//
// One of the transport engine's translation units. Each holds the explicit instantiation of one
// kernel and nothing else; the block under the kernels in transport_run_impl.cuh is what keeps
// that kernel out of every other object, and says why. docs/RISK.md V65.
//
// THESE FIVE ARE THE ONLY OBJECTS IN THE BUILD THAT CARRY A HADRONIC MODEL, and there are five
// of them rather than one because ptxas cannot compile four models into one module: the
// single-kernel version went past 22 GB of working set in 200 seconds and was still climbing.
// One at a time they compile, and the figure in this file's first line is what this one costs.
// docs/RISK.md V189 has the whole table and the reason nothing had ever found this before -
// every model test in this project is host-only.
#define G4GPU_ENGINE_KERNELS_ONLY  // a kernel unit: no engine host code here (P32)
#include "host/transport_run_int_impl.cuh"

namespace g4gpu::host {

template G4GPU_INTERACTION(had::InteractionBucket::kAtRest, StepTap<double>);

}  // namespace g4gpu::host
