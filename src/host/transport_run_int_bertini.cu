// P15's interaction kernel for the Bertini cascade. In its first form, September 2026, ptxas took 210 s and
// 9,319 MB; as it was in 8fa5d53 the unit took 766 s with the front end's two minutes. How it is compiled now: docs/RISK.md V942.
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
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "host/bertini_rounds.cuh"
#include "host/transport_run_int_impl.cuh"

namespace g4gpu::host {

template G4GPU_INTERACTION(had::InteractionBucket::kBertini, StepTap<double>);

namespace {

namespace bert = physics::hadronic::bert;

/// Threads in turn on the reactions, each with every `per`-th round of its own: the first rounds are all played before the search can end
/// at a later one, because a thread stops only at a find below its next round.
__global__ void bertini_search(Scene<double> scene, const had::PendingInteraction<double>* items, const int* idx, const int* from, int n, int per,
                               int strides, int* found, had::HadronicWiring<double> had, const had::InteractionPool<double>* pool_ptr) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, e = i % n, j = i / n;
  if (j >= per) { return; }
  const had::InteractionPool<double>& pool = *pool_ptr;
  const had::PendingInteraction<double>& q = items[idx[e]];
  for (int s = 0; s < strides; ++s) {
    bert::RoundWindow w;
    w.from = from[e] + j + s * per;
    w.to = w.from + 1;
    if (w.from >= bert::kRounds || *const_cast<volatile int*>(&found[e]) < 2 * w.from) { return; }
    Philox<double> rng = track_rng<double>(scene, q.track, RngPurpose::kInteraction);
    physics::hadronic::HadProjectile<double> proj;
    proj.pdg = pdg_code(q.species);
    proj.charge = particle_def<double>(q.species).charge;
    proj.mass = particle_def<double>(q.species).mass;
    proj.kin_energy = q.track.ekin;
    proj.baryon_number = had::baryon_number_of(q.species, ion_a_of(q.track.ion_za));
    had::InelasticTables<double> xs = had.inelastic;
    xs.neutron = had.neutron.inelastic;
    had::run_inelastic<double, had::InelasticModel::kBertini>(proj, q.species, scene.materials[q.material], xs, q.xs_at_step_start, *pool.slot(i), pool, i,
                                                              had.level_data, pool.fermi, 0, 0, rng, &w);
    const int f = bert::round_found(w);
    if (f != bert::kNothingFound) { atomicMin(&found[e], f); }
  }
}

}  // namespace

std::size_t bertini_rounds_stack_bytes(const char** kernel) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, bertini_search) != cudaSuccess) { cudaGetLastError(); }
  *kernel = "bertini_search";
  return a.localSizeBytes;
}

int bertini_rounds_drain(Scene<double> scene, const had::PendingInteraction<double>* items, TrackBuffer<double> out,
                         int batch, double* score, double* voxel_score, had::HadronicWiring<double> had,
                         const had::InteractionPool<double>* pool, int n_slots, vis::TrajectoryBuffer traj, int* status_warn,
                         SecondaryArena sec, EmitterBooks books, StepTap<double> hook, BertiniRoundsStats& stats) {
  had::InteractionPool<double> view;
  G4GPU_CUDA_CHECK(cudaMemcpy(&view, pool, sizeof(view), cudaMemcpyDeviceToHost));
  int n_left = 0;
  G4GPU_CUDA_CHECK(cudaMemcpy(&n_left, view.bertini_n_left, sizeof(int), cudaMemcpyDeviceToHost));
  if (n_left == 0) { return 0; }
  G4GPU_CUDA_CHECK(cudaMemset(view.bertini_n_left, 0, sizeof(int)));
  // The proof that the answer does not hang on the width asks for 1 and 7 threads (docs/RISK.md V1183).
  static const int width_asked = [] {
    const char* v = std::getenv("G4GPU_BERTINI_ROUND_THREADS");
    return v != nullptr ? std::max(std::atoi(v), 1) : 0;
  }();
  const int width = width_asked > 0 ? std::min(width_asked, n_slots) : n_slots;
  n_left = std::min(n_left, had::kBertiniLeftCap);  // the kernel plays what found no place to its end
  std::vector<int> pairs(2 * static_cast<std::size_t>(n_left));
  G4GPU_CUDA_CHECK(cudaMemcpy(pairs.data(), view.bertini_left, pairs.size() * sizeof(int), cudaMemcpyDeviceToHost));
  struct Left { int idx, from, strides; };
  std::vector<Left> open, ended;
  for (int k = 0; k < n_left; ++k) { open.push_back({pairs[2 * k], pairs[2 * k + 1], 2}); }
  // The order in which threads reached the list is not the same in two runs. No number hangs on it; a profile would.
  std::sort(open.begin(), open.end(), [](const Left& a, const Left& b) { return a.idx < b.idx; });
  static int* d = nullptr;  // queue indices, first rounds and finds of one launch
  static int d_width = 0;
  if (d_width < width) {
    cudaFree(d);
    G4GPU_CUDA_CHECK(cudaMalloc(&d, 3 * sizeof(int) * static_cast<std::size_t>(width)));
    d_width = width;
  }
  // The pool as the interaction kernel has it, but with each reaction's last round given.
  static had::InteractionPool<double>* last = nullptr;
  if (last == nullptr) { G4GPU_CUDA_CHECK(cudaMalloc(&last, sizeof(*last))); }
  view.bertini_from = d + width;
  G4GPU_CUDA_CHECK(cudaMemcpy(last, &view, sizeof(view), cudaMemcpyHostToDevice));
  std::vector<int> h(2 * static_cast<std::size_t>(width)), found(width);
  const auto send = [&](const std::vector<Left>& v, int n) {
    for (int k = 0; k < n; ++k) { h[k] = v[k].idx; h[width + k] = v[k].from; }
    G4GPU_CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(int), cudaMemcpyHostToDevice));
  };
  while (!open.empty() || !ended.empty()) {
    if (!open.empty()) {
      const int n = std::min(static_cast<int>(open.size()), width), per = width / n;
      int strides = open[0].strides;
      for (int k = 1; k < n; ++k) { strides = std::min(strides, open[k].strides); }
      send(open, n);
      G4GPU_CUDA_CHECK(cudaMemset(d + 2 * width, 0x7f, sizeof(int) * static_cast<std::size_t>(n)));
      bertini_search<<<n * per, 1>>>(scene, items, d, d + width, n, per, strides, d + 2 * width, had, pool);
      ++stats.launches;
      G4GPU_CUDA_CHECK(cudaMemcpy(found.data(), d + 2 * width, sizeof(int) * static_cast<std::size_t>(n), cudaMemcpyDeviceToHost));
      std::vector<Left> rest;
      for (int k = 0; k < static_cast<int>(open.size()); ++k) {
        Left l = open[k];
        bool done = false;
        if (k < n) {
          l.from = bert::round_next(l.from + per * strides, found[k], done);
          l.strides = std::min(2 * strides, 32);  // the longer it takes, the longer a launch may
        }
        (done ? ended : rest).push_back(l);
      }
      open.swap(rest);
    }
    if (open.empty() || static_cast<int>(ended.size()) >= width) {
      const int n = std::min(static_cast<int>(ended.size()), width);
      if (n == 0) { continue; }
      send(ended, n);
      run_interaction<double, had::InteractionBucket::kBertini, StepTap<double>><<<n, 1>>>(scene, items, d, n - lose_one("rounds"), 0, out, batch, score, voxel_score, had,
                                                                                           last, traj, status_warn, sec, books, hook);
      ++stats.launches;
      G4GPU_CUDA_CHECK(cudaDeviceSynchronize());  // `d` is filled again
      for (int k = 0; k < n; ++k) { stats.last_round = std::max(stats.last_round, ended[k].from); }
      ended.erase(ended.begin(), ended.begin() + n);
    }
  }
  stats.reactions += n_left;
  return n_left;
}

}  // namespace g4gpu::host
