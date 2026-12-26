// The Binary cascade's heavy unit (docs/RISK.md V1018, V1025): `G4BinaryCascade::ApplyYourself` as data for the nuclei the flat unit
// has no room for, from gallium on. The kernels and the loop are host/flat_drain_kernels.cuh's, the physics is
// physics/hadronic/bic/flat/cascade_flat.cuh's, both the flat unit's own.
//
// WHY A UNIT OF ITS OWN. The flat unit keeps 16,384 cascades of up to 64 nucleons; as many of 240 would need 5 GB, and one record size
// for both would make water and bone pay for lead. A target of lead had one thread for its whole cascade until now.
//
// WHAT COMES HERE. The list of what the flat unit handed back, whole: it hands a heavy target back in `stage_model`, before the model's
// first draw. An entry is run from its key like everything handed back. What is not for this unit it hands on, by the entry alone.
//
// EVERY NUMBER IS THE THREAD PATH'S: no factory (its requests end at A = 64), so a nucleus is sampled from the cascade's own generator
// as `run_interaction<kBinary>` samples it, and whatever this unit hands on is an exact rerun.
#define G4GPU_ENGINE_KERNELS_ONLY
#ifdef G4GPU_HEAVY_UNIT_LEFT_OUT
// The stand-in for a build with too little memory (tools/heavy_room.bat, docs/RISK.md V1031): the functions, no kernels. The engine asks `flat_heavy_built` first.
#include "host/transport_run_impl.cuh"
#include "host/flat_drain.cuh"

namespace g4gpu::host {
bool flat_heavy_built() { return false; }
std::size_t flat_heavy_lane_bytes() { return 0; }
std::size_t flat_heavy_pool_bytes(int, int) { return 0; }
FlatPool flat_heavy_pool_build(int, int, int) { return FlatPool{}; }
void flat_heavy_pool_free(FlatPool&) {}
std::size_t flat_heavy_stack_bytes(const char**) { return 0; }
int flat_heavy_drain(FlatPool&, const Scene<double>&, const had::PendingInteraction<double>*, const int*, int n, int, TrackBuffer<double>, int, double*, double*,
                     const had::HadronicWiring<double>&, const had::InteractionPool<double>*, int, vis::TrajectoryBuffer, int*, SecondaryArena, EmitterBooks,
                     StepTap<double>, FlatStats&) {
  std::printf("\nFATAL: %d reactions were given to the unit for heavy targets, which this program was built without (docs/RISK.md V1031)\n", n);
  seats::leave(2);
}
}  // namespace g4gpu::host
#else
#include "host/flat_drain_kernels.cuh"

namespace g4gpu::host {

namespace {

/// Below this kinetic energy, MeV, a reaction goes on to the thread path. None does by default: 159 pions under 45 MeV held up the drains of a 24 s run
/// for 7.4 s there, one lane each for as long as the longest takes (docs/RISK.md V1025). A RULE OF SPEED, AND BY THE REACTION ALONE: the two paths draw the
/// same numbers, but on the card they round differently, so a choice by the width of the round would let the schedule into the dose.
/// G4GPU_CASCADE_FLAT_HEAVY_FROM=<MeV> moves it, for the comparison.
__device__ double heavy_from_mev = 0.0;

/// 240 nucleons hold every natural nuclide. A cascade on Pb-208 had up to 299 tracks and 388 collisions at 1 GeV, 352 and 585 at 3 GeV
/// (measured on the host, V1018); a longer one is handed to the thread path.
struct HeavyPolicy {
  static constexpr int kN = 240;
  static constexpr int kP = 384;
  static constexpr int kC = 2304;
  static_assert(kP <= 512, "a move item keeps the track in 9 bits");
  static constexpr int kItemsPerLane = 8;
  static constexpr int kNucleiPerTry = 1;
  [[maybe_unused]] static constexpr bool kPointCrew = true;
  [[maybe_unused]] static constexpr bool kHeavy = true;
  static constexpr int kLightNucleons = 64;  ///< what the flat unit takes (its `kN`)
  using Rec = bic::flat::FlatCascade<kN, kP, kC>;
  static constexpr had::InelasticModel kModel = had::InelasticModel::kBinary;
  __device__ static Rec& core(Rec& r) { return r; }
  __device__ static void start(Rec& r, int e, const physics::hadronic::HadProjectile<double>& p,
                               const Philox<double>& rng) {
    bic::flat::flat_start(r, e, p.pdg, p.kin_energy, 0, 0, rng);
  }
  __device__ static void model(Rec& r) {
    if (r.ta <= kLightNucleons || r.kin < heavy_from_mev) { return bic::flat::flat_hand_off(r, bic::flat::kHandRefused); }
    bic::flat::stage_model(r);
  }
  __device__ static void request(Rec&, const npool::FactoryLists&) {}
  template <typename Points = bic::flat::OneByOne>
  __device__ static void nucleus(Rec& r, const bic::flat::FlatEnv& env, bic::Nucleus3DScratch& nsc,
                                 bic::flat::FlatScratch<kN, kP>& scr, const Points& points = Points{}) {
    bic::flat::stage_nucleus(r, env, nsc, scr, points);
  }
  __device__ static bool pack(Rec& r, had::InteractionSlot<double>& s, const had::InteractionPool<double>& pool,
                              const data::LevelTable&, const preco::PrecoWorkspace& pws) {
    const bic::BicStorage store = had::bic_storage_of<double>(s, pool, pws);
    if (!bic::flat::flat_pack_nucleon(r, store.cascade, s.bic_fs)) { return false; }
    had::copy_final_state<double>(s.bic_fs, s.fs);
    return true;
  }

  /// The flat unit's tail entries: the workspace that binds is continued on a slot-sized one (`bf::TailFallback`).
  using TailCaps = deex::flat::BinaryTailCaps;
  using Tail = deex::flat::TailEntry<TailCaps, bic::BicFinalState>;
  static constexpr int kTailWidth = 1024;
  static constexpr int kTailEmitWidth = 128;
  static constexpr int kTailPoolMin = kTailWidth;
  static constexpr int kTailPoolBlock = 1;
  __device__ static int tail_bin(const Rec& c) { return deex::flat::tail_cost_bin(c); }
  __device__ static bool pack_entry(Rec& r, Tail& t, const had::InteractionPool<double>&, const data::LevelTable&,
                                    const preco::PrecoWorkspace&, const bic::flat::TailFallback*) {
    return bic::flat::flat_pack_nucleon(r, deex::flat::tail_cascade_view(t), t.model_fs);
  }
};

}  // namespace

bool flat_heavy_built() { return true; }

std::size_t flat_heavy_lane_bytes() { return flatk::lane_bytes<HeavyPolicy>(); }

std::size_t flat_heavy_pool_bytes(int lanes, int strag_capacity) { return flatk::pool_bytes<HeavyPolicy>(lanes, strag_capacity, 0); }

FlatPool flat_heavy_pool_build(int lanes, int k_steps, int strag_capacity) {
  if (const char* v = std::getenv("G4GPU_CASCADE_FLAT_HEAVY_FROM")) {
    const double from = std::atof(v);
    if (cudaMemcpyToSymbol(heavy_from_mev, &from, sizeof from) != cudaSuccess) {
      std::printf("G4GPU_CASCADE_FLAT_HEAVY_FROM=%s did not reach the card, the default stays\n", v);
    }
  }
  return flatk::pool_build<HeavyPolicy>(lanes, k_steps, strag_capacity);
}

void flat_heavy_pool_free(FlatPool& p) { flatk::pool_free(p); }

std::size_t flat_heavy_stack_bytes(const char** kernel) { return flatk::largest_stack<HeavyPolicy>(kernel); }

int flat_heavy_drain(FlatPool& pool, const Scene<double>& scene, const had::PendingInteraction<double>* items, const int* idx, int n,
                     int base, TrackBuffer<double> out, int batch, double* score, double* voxel_score,
                     const had::HadronicWiring<double>& had, const had::InteractionPool<double>* pool_ptr, int n_tail_slots,
                     vis::TrajectoryBuffer traj, int* status_warn, SecondaryArena sec, EmitterBooks books, StepTap<double> hook,
                     FlatStats& stats) {
  return flatk::drain<HeavyPolicy>(pool, scene, items, idx, n, base, out, batch, score, voxel_score, had, pool_ptr, n_tail_slots, traj,
                                   status_warn, sec, books, hook, stats);
}

}  // namespace g4gpu::host
#endif
