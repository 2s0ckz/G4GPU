// The seat scheduler of the stock engine: its small kernels and its host code, and no physics (the step kernels
// are launched through the `extern template` lines of transport_run_impl.cuh). docs/RISK.md V1004.
#define G4GPU_ENGINE_KERNELS_ONLY  // no engine host code here (P32)
#define G4GPU_SEATS_UNIT
#include "host/seat_run.cuh"

namespace g4gpu::host {

template class SeatTable<double, StepTap<double>>;
template class SeatRun<double, StepTap<double>>;
template std::shared_ptr<seats::Service> serve_seats<double, StepTap<double>>(
    SeatEngine<double, StepTap<double>>, const seats::Config&);

}  // namespace g4gpu::host
