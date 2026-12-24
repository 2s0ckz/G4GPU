// The rounds of slow Bertini reactions, played by every free thread (docs/RISK.md V1183; the numbering and the streams are in
// physics/hadronic/bertini/rounds.cuh).
//
// `run_interaction<kBertini>` plays a reaction's first rounds. One that needs more goes on the pool's list with its next round, and nothing of
// it is written. After the launch `bertini_rounds_drain` gives rounds from there on to all slots, some to each reaction, and keeps
// the LOWEST that ends the call. That round is then played once more by the kernel's own body, which writes the result: the
// same one a single thread would have reached, whatever the number of threads. A hook project's engine plays all rounds in one thread;
// its digits are the same.
#pragma once

#include <cstddef>

#include "core/step_hook.cuh"
#include "host/flat_drain.cuh"
#include "core/track_buffer.cuh"
#include "physics/hadronic/interaction_queue.cuh"
#include "physics/hadronic/wiring.cuh"
#include "physics/scene.cuh"
#include "render/trajectory.cuh"

namespace g4gpu::had {
template <typename real_t>
struct InteractionPool;
}

namespace g4gpu::host {

/// Of the whole process, for the report at the end of a run.
struct BertiniRoundsStats {
  long long reactions = 0;  ///< that needed more than the first rounds
  long long launches = 0;
  int last_round = 0;       ///< the highest that ended a call
};

/// Finishes the reactions on the pool's list. Returns their number. All @p n_slots slots of the pool must be free.
int bertini_rounds_drain(Scene<double> scene, const had::PendingInteraction<double>* items, TrackBuffer<double> out,
                         int batch, double* score, double* voxel_score, had::HadronicWiring<double> had,
                         const had::InteractionPool<double>* pool, int n_slots, vis::TrajectoryBuffer traj, int* status_warn,
                         SecondaryArena sec, EmitterBooks books, StepTap<double> hook, BertiniRoundsStats& stats);

/// The device stack of the search's kernel (docs/RISK.md V1181).
std::size_t bertini_rounds_stack_bytes(const char** kernel);

}  // namespace g4gpu::host
