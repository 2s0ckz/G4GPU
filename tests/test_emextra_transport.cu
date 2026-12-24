// P19: the photon's, electron's, positron's and muon's nuclear interactions in the STEPPERS, on
// the device - the half `tests/test_emextra_wiring.cu` cannot reach, because `step_gamma` and
// `step_lepton` are device-only.
//
// Seven sections:
//
//  1. BIT-IDENTITY WHERE THE PROCESS IS UNREACHABLE. One step of 20,000 photons through
//     `step_gamma` against a step where photonNuclear is off or absent, every output field
//     compared with tolerance ZERO: below 2 m_e in all four of B1's materials against the call
//     with no wiring, and in water up to table 9's last 1.0 node (11.0799 MeV) - the 6 MeV gamma
//     gate's photons among them - against the wiring with photonNuclear off, since P21 took
//     Rayleigh out of the general process's sum from 2 m_e up. The general process OFF against
//     no wiring at every energy. The same for electrons and positrons in water below oxygen's
//     electro-nuclear 7.296 MeV. And the converse, so that the comparison is shown able to fail:
//     at 6 MeV in air, where argon is open from 0.5 MeV; at 11.49 MeV in water, table 9's edge;
//     the general process against no wiring above 2 m_e (Rayleigh); a 50 MeV electron in water.
//  2. THE PHOTON'S SLICE, AT ITS RATE, IN EACH ZONE. First (a): the four processes' cross
//     sections evaluated on the device equal the host's - the evaluation the host test holds
//     against Geant4 - to 1e-12, at 1,760 points. Then a million first interactions per cell in
//     a medium nothing leaves: in zone 2 the fraction queued as photo-nuclear against table 9's
//     1 - P9 (P21; docs/RISK.md V209), with every photon's step replayed on the host, and the
//     zero-store edge at 11.2 MeV in water counted as `kEmxTable9Edge`; at 100, 150 and 500 MeV
//     with the general process ON, NONE queued, the zone-3 hand-offs counted at sigN/(total +
//     sigN) instead and the conversions at (pair + sigN)/(total + sigN) (V207); with it OFF,
//     queued at sigN/(total + sigN); below 2 m_e, nothing.
//  3. THE LEPTON'S LENGTH, AT ITS RATE. Electrons and positrons of 1 GeV and 200 MeV followed in
//     bone until they stop or their step goes to the queue, the queued interactions counted
//     against the Poisson mean sum(L_i * sigma(E_pre,i)) over the realised path - P15's
//     section-3 method, with its V52 lesson kept: the cross section itself is tested against
//     Geant4's element oracles in the host test, and this asks only whether the LENGTH is drawn
//     from it. Every entry those tracks queued is checked field by field.
//  4. THE MUON draws on every step (the clamped Kokoulin table is never zero, docs/RISK.md V178)
//     and enqueues - the enqueue checked with a test-scaled table, because at a 13 km mean free
//     path a realistic muon never reaches it.
//  5. THE QUEUE ENTRY carries what `run_emextra_drain` reads: species, bucket, kind, the
//     pre-step energy (where a lepton's target is drawn), the pre-step point and direction, the
//     interaction point, the material, the score slot and the cross section. A sample of the
//     photon and lepton entries is then run through `had::run_emextra` on the HOST, keyed as the
//     drain keys it - the models' own device path is the engine build's and every B1 beam's,
//     because a model in a test kernel costs ptxas 6-20 GB (docs/RISK.md V189).
//  6. A FULL QUEUE is refused by name - `kInelasticQueueFull` and the `kPhotoNuclear` SIZE row -
//     with the conservative disposal, and nothing is lost silently.
//  7. P21: THE PORT AGAINST THE RUNNING GEANT4. A million first interactions a point through
//     `step_gamma`, counted by process against `ref/gammagp`'s count of the same in QBBC's
//     G4GammaGeneralProcess: no Rayleigh at 1.5 MeV in water and bone in either (forty million
//     photons on Geant4's side there); photonNuclear at 20, 22 and 60 MeV in both and at the
//     zero-store edge, 11.2 MeV in water; every process inside 3 sigma, and Geant4's counts
//     shown to part from P19's sigN/sum by far more.
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "core/rng.cuh"
#include "core/track_buffer.cuh"
#include "data/level_data.cuh"
#include "data/materials.cuh"
#include "data/photoelectric_data.cuh"
#include "data/rayleigh_data.cuh"
#include "host/element_selectors_upload.cuh"
#include "host/g4data.cuh"
#include "host/hadronic_upload.cuh"
#include "host/pe_upload.cuh"
#include "physics/em/gamma_processes.cuh"
#include "physics/em/hadron_range.cuh"
#include "physics/hadronic/interaction_apply.cuh"
#include "physics/scene.cuh"
#include "physics/stepper.cuh"
#include "render/trajectory.cuh"
#include "stop_report.cuh"

using real_t = double;
using namespace g4gpu;
namespace hp = g4gpu::physics::hadronic;
namespace hxs = g4gpu::hadronic::xs;

namespace {

int g_fails = 0;
void fail(const char* fmt, ...) {
  std::printf("  FAIL: ");
  va_list ap;
  va_start(ap, fmt);
  std::vprintf(fmt, ap);
  va_end(ap);
  std::printf("\n");
  ++g_fails;
}

constexpr int kMaxSec = 6;

/// Everything one step leaves behind, compared field by field in section 1.
struct Outcome {
  double x = 0, y = 0, z = 0, dx = 0, dy = 0, dz = 0, ekin = 0;
  int volume = 0;
  double length = 0, edep = 0;
  int process = 0, status = 0, alive = 0, queued = 0, n_sec = 0;
  int sec_type[kMaxSec] = {};
  double sec_ekin[kMaxSec] = {};
  double sec_dir[kMaxSec][3] = {};
};

/// Records what a step emits without transporting it. `last_secondary` because `step_hadron`
/// reads it and `books` because `step_lepton` does; the rest is `BufferEmitter`'s interface.
struct RecEmitter {
  Outcome* out = nullptr;
  Vec3<real_t> pos{};
  int volume = 0;
  int event = 0;
  unsigned int child_count = 0u;
  int last_secondary = -1;
  EmitterBooks books{};

  __host__ __device__ int push(ParticleType t, const Vec3<real_t>& dir, real_t ekin, int,
                               unsigned short = 0) {
    ++child_count;
    if (out != nullptr && out->n_sec < kMaxSec) {
      const int i = out->n_sec++;
      out->sec_type[i] = static_cast<int>(t);
      out->sec_ekin[i] = static_cast<double>(ekin);
      out->sec_dir[i][0] = dir.x;
      out->sec_dir[i][1] = dir.y;
      out->sec_dir[i][2] = dir.z;
    }
    return 0;
  }
  __host__ __device__ int push_nucleus(int z, int a, const Vec3<real_t>& dir, real_t ekin,
                                       int event_id) {
    return push(particle_type_of_nucleus(z, a), dir, ekin, event_id, ion_za_of(z, a));
  }
  real_t parent_time = 0;  // a decay at rest puts its delay here (V1075)
};

__device__ TrackState<real_t> fresh_track(ParticleType t, real_t e0, unsigned int key) {
  TrackState<real_t> p{};
  p.species = t;
  p.pos = Vec3<real_t>{0, 0, 0};
  p.dir = Vec3<real_t>{0, 0, 1};
  p.ekin = e0;
  p.volume = 0;
  p.event = 0;
  p.rng_key = key;
  p.step = 0u;
  p.begin(p.pos, p.dir, p.ekin, 0, p.rng_key, ProcessId::fNotDefined, real_t(0), real_t(1));
  return p;
}

__device__ void record(const TrackState<real_t>& p, const StepReport<real_t>& rep, real_t edep,
                       bool alive, bool queued, Outcome& o) {
  o.x = p.pos.x;
  o.y = p.pos.y;
  o.z = p.pos.z;
  o.dx = p.dir.x;
  o.dy = p.dir.y;
  o.dz = p.dir.z;
  o.ekin = p.ekin;
  o.volume = p.volume;
  o.length = rep.true_length;
  o.edep = edep;
  o.process = static_cast<int>(rep.process);
  o.status = static_cast<int>(rep.status);
  o.alive = alive ? 1 : 0;
  o.queued = queued ? 1 : 0;
}

/// One step of one photon, with (`use_had`) or without the wiring - the second is the call every
/// caller made before P19, and the one `b1_gpu_sched` still makes. The purpose is
/// `run_step_gamma`'s.
__global__ void k_gamma(Scene<real_t> s, had::HadronicWiring<real_t> had, bool use_had,
                        real_t e0, int n, unsigned int key0, Outcome* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) { return; }
  TrackState<real_t> p = fresh_track(ParticleType::kGamma, e0, key0 + static_cast<unsigned>(i));
  Outcome o{};
  RecEmitter em{&o, p.pos, p.volume, 0, 0u, -1, {}};
  Philox<real_t> rng(p.rng_key, p.step, 0u);
  real_t edep = 0;
  StepReport<real_t> rep{};
  bool queued = false;
  const bool alive = step_gamma(s, p, rng, em, edep, rep, vis::no_capture(),
                                use_had ? &had : nullptr, &queued);
  record(p, rep, edep, alive, queued, o);
  out[i] = o;
}

/// One step of one e- or e+, the same way, with `run_step_lepton`'s purpose.
template <bool kPositron>
__global__ void k_lepton(Scene<real_t> s, had::HadronicWiring<real_t> had, bool use_had,
                         real_t e0, int n, unsigned int key0, Outcome* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) { return; }
  TrackState<real_t> p = fresh_track(kPositron ? ParticleType::kPositron : ParticleType::kElectron,
                                     e0, key0 + static_cast<unsigned>(i));
  Outcome o{};
  RecEmitter em{&o, p.pos, p.volume, 0, 0u, -1, {}};
  Philox<real_t> rng(p.rng_key, p.step, 0x5A5Au);
  real_t edep = 0;
  StepReport<real_t> rep{};
  bool queued = false;
  const bool alive = step_lepton(s, p, kPositron, rng, em, edep, rep, vis::no_capture(),
                                 use_had ? &had : nullptr, &queued);
  record(p, rep, edep, alive, queued, o);
  out[i] = o;
}

/// A lepton followed until its step goes to the queue, it stops, or it has taken 20,000 steps:
/// the realised path's Poisson mean, sum(L_i * sigma(E_pre,i)), from the cross section the
/// stepper drew its length with.
struct Follow {
  double mu = 0;   ///< sum of L_i * sigma_i along the steps actually taken
  int queued = 0;  ///< 1 when the track's last step went to the queue
  int steps = 0;
};
template <bool kPositron>
__global__ void k_follow_lepton(Scene<real_t> s, had::HadronicWiring<real_t> had, int mat,
                                real_t e0, int n, unsigned int key0, Follow* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) { return; }
  TrackState<real_t> p = fresh_track(kPositron ? ParticleType::kPositron : ParticleType::kElectron,
                                     e0, key0 + static_cast<unsigned>(i));
  Follow f{};
  const had::EmExtraProcess proc =
      kPositron ? had::EmExtraProcess::kPositronNuclear : had::EmExtraProcess::kElectronNuclear;
  for (int k = 0; k < 20000; ++k) {
    hxs::MaterialXs<real_t> mx{};
    const real_t sig =
        had::emextra_xs_per_volume<real_t>(had.emextra, proc, mat, s.materials[mat], p.ekin, mx);
    RecEmitter em{nullptr, p.pos, p.volume, 0, 0u, -1, {}};
    Philox<real_t> rng(p.rng_key, p.step, 0x5A5Au);
    real_t edep = 0;
    StepReport<real_t> rep{};
    bool queued = false;
    const bool alive = step_lepton(s, p, kPositron, rng, em, edep, rep, vis::no_capture(), &had,
                                   &queued);
    ++f.steps;
    f.mu += static_cast<double>(rep.true_length) * static_cast<double>(sig);
    if (queued) {
      f.queued = 1;
      break;
    }
    ++p.step;
    if (!alive || p.volume == geom::kOutsideWorld) { break; }
  }
  out[i] = f;
}

/// One per-volume cross section of one process, evaluated on the device.
struct XsProbe {
  int process = 0;  ///< had::EmExtraProcess
  int mat = 0;
  double e = 0;
  double xs = -1;
};
__global__ void k_xs(had::EmExtraTables<real_t> t, const data::Material<real_t>* mats,
                     XsProbe* probes, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) { return; }
  XsProbe& pr = probes[i];
  const auto proc = static_cast<had::EmExtraProcess>(pr.process);
  hxs::MaterialXs<real_t> mx{};
  pr.xs = (proc == had::EmExtraProcess::kPhotonNuclear)
              ? had::photon_nuclear_xs<real_t>(t, had::GammaGeneralProcess::kOn, pr.mat,
                                               mats[pr.mat], pr.e)
              : had::emextra_xs_per_volume<real_t>(t, proc, pr.mat, mats[pr.mat], pr.e, mx);
}

/// One step of one mu- through `step_hadron`, with `run_step_hadron`'s purpose.
__global__ void k_muon(Scene<real_t> s, had::HadronicWiring<real_t> had, real_t e0, int n,
                       unsigned int key0, Outcome* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) { return; }
  TrackState<real_t> p =
      fresh_track(ParticleType::kMuonMinus, e0, key0 + static_cast<unsigned>(i));
  Outcome o{};
  RecEmitter em{&o, p.pos, p.volume, 0, 0u, -1, {}};
  Philox<real_t> rng(p.rng_key, p.step, 0xB19Du);
  real_t edep = 0;
  StepReport<real_t> rep{};
  bool queued = false;
  const bool alive = step_hadron(s, p, ParticleType::kMuonMinus, had, rng, em, edep, rep,
                                 vis::no_capture(), &queued);
  record(p, rep, edep, alive, queued, o);
  out[i] = o;
}

bool same(const Outcome& a, const Outcome& b) {
  if (a.x != b.x || a.y != b.y || a.z != b.z || a.dx != b.dx || a.dy != b.dy || a.dz != b.dz
      || a.ekin != b.ekin || a.volume != b.volume || a.length != b.length || a.edep != b.edep
      || a.process != b.process || a.status != b.status || a.alive != b.alive
      || a.queued != b.queued || a.n_sec != b.n_sec) {
    return false;
  }
  for (int k = 0; k < a.n_sec && k < kMaxSec; ++k) {
    if (a.sec_type[k] != b.sec_type[k] || a.sec_ekin[k] != b.sec_ekin[k]
        || a.sec_dir[k][0] != b.sec_dir[k][0] || a.sec_dir[k][1] != b.sec_dir[k][1]
        || a.sec_dir[k][2] != b.sec_dir[k][2]) {
      return false;
    }
  }
  return true;
}

const char* mat_name(int m) {
  switch (m) {
    case data::kAir: return "air";
    case data::kWater: return "water";
    case data::kA150Tissue: return "A-150";
    case data::kBoneCompact: return "bone";
    default: return "?";
  }
}

bool close_rel(double a, double b, double rel) {
  return std::fabs(a - b) <= rel * std::fmax(std::fabs(a), std::fabs(b));
}

}  // namespace

int main() {
  report_stops();  // a kernel that stops says why
  std::printf("== P19: photo- and lepto-nuclear interactions in the steppers ==\n");
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    std::printf("  no CUDA device\n");
    return 1;
  }
  // The stepping kernels' limit, which `TransportEngine::Upload` sets: their frames cannot be
  // sized by ptxas (docs/RISK.md V196), and the device default of 1,024 bytes faults.
  cudaDeviceSetLimit(cudaLimitStackSize, 16384);

  // ---------------------------------------------------------------- the tables
  static data::Material<real_t> mats[data::kNumMaterials];
  data::build_b1_materials<real_t>(mats);
  const std::vector<int> zs = {1, 6, 7, 8, 9, 12, 15, 16, 18, 20};
  static em::RangeTable<real_t> h_rt;
  const host::BremsUpload<real_t> brem = host::upload_brems_for<real_t>(
      host::default_sb_dir(), mats, data::kNumMaterials, h_rt, zs);
  em::RangeTable<real_t>* d_rt = nullptr;
  cudaMalloc(&d_rt, sizeof(h_rt));
  cudaMemcpy(d_rt, &h_rt, sizeof(h_rt), cudaMemcpyHostToDevice);
  auto* d_pe = host::upload_photoelectric_for<real_t>(host::default_phot_dir(), zs);
  auto* d_ray = host::upload_rayleigh<real_t>(host::default_rayl_dir(), zs.data(),
                                              static_cast<int>(zs.size()));
  auto* d_msc = host::upload_msc<real_t>(mats, data::kNumMaterials);
  auto* d_wv = host::upload_wv_lepton<real_t>(mats, data::kNumMaterials);
  auto* h_hrt = new em::HadronRangeTable<real_t>();
  {
    std::vector<real_t> cuts(data::kNumMaterials);
    for (int i = 0; i < data::kNumMaterials; ++i) { cuts[i] = mats[i].cut_electron; }
    static em::ShellTables<real_t> shell;
    em::build_shell_tables(shell);
    em::build_hadron_range_table<real_t>(mats, cuts.data(), *h_hrt, &shell,
                                         data::kNumMaterials);
  }
  em::HadronRangeTable<real_t>* d_hrt = nullptr;
  cudaMalloc(&d_hrt, sizeof(*h_hrt));
  cudaMemcpy(d_hrt, h_hrt, sizeof(*h_hrt), cudaMemcpyHostToDevice);
  data::Material<real_t>* d_mats = nullptr;
  cudaMalloc(&d_mats, sizeof(mats));
  cudaMemcpy(d_mats, mats, sizeof(mats), cudaMemcpyHostToDevice);
  em::EmElementSelectors<real_t>* d_elements =
      host::upload_element_selectors<real_t>(mats, data::kNumMaterials, real_t(0.7));

  // The photoelectric and Rayleigh tables on the HOST: the four EM cross sections exactly as
  // `step_gamma` computes them, for the replays, and - since P21 - what table 9 is built from.
  static data::PhotoElectricTable<real_t> pe{};
  static std::vector<real_t> pte, ptv;
  static data::RayleighTable<real_t> rt{};
  static std::vector<real_t> rte, rtv;
  {
    const bool pe_ok = data::load_photoelectric<real_t>(host::default_phot_dir(), zs.data(),
                                                        static_cast<int>(zs.size()), pe, pte, ptv);
    const bool ra_ok = data::load_rayleigh<real_t>(host::default_rayl_dir(), zs.data(),
                                                   static_cast<int>(zs.size()), rt, rte, rtv);
    if (!pe_ok || !ra_ok) {
      std::printf("  FAIL: could not load the photoelectric / Rayleigh tables on the host\n");
      return 1;
    }
    pe.table_e = pte.data();
    pe.table_v = ptv.data();
    rt.table_e = rte.data();
    rt.table_v = rtv.data();
  }

  // P26: sections 1-7 are the photon on P1's models and P21's table 9 - the comparison's other
  // side, which the general process's own tables replace by default since P26 - so their upload
  // is made with the tables switched off. Section 8 uploads again with them on.
  _putenv_s("G4GPU_GAMMA_GENERAL_TABLES", "0");
  host::EmExtraTableOwner<real_t> emx =
      host::upload_emextra_tables<real_t>(mats, data::kNumMaterials, true, &pe);
  _putenv_s("G4GPU_GAMMA_GENERAL_TABLES", "1");
  host::EmExtraTableOwner<real_t> emx_t =
      host::upload_emextra_tables<real_t>(mats, data::kNumMaterials, true, &pe);
  static host::EmExtraHostTables<real_t> hemx;
  host::build_emextra_host_tables<real_t>(hemx, mats, data::kNumMaterials, false, &pe);
  static host::EmExtraHostTables<real_t> hemx_t;
  host::build_emextra_host_tables<real_t>(hemx_t, mats, data::kNumMaterials, false, &pe, &rt,
                                          true);
  if (!hemx_t.gg_ok || emx_t.view.p9 == nullptr) {
    std::printf("  FAIL: the general process's tables were not built\n");
    return 1;
  }
  if (!emx.gamma_ok || !hemx.gamma_ok || emx.view.p9 == nullptr || !hemx.p9_ok) {
    std::printf("  FAIL: G4PARTICLEXS gamma data could not be resolved, or table 9 not built\n");
    return 1;
  }
  const had::EmExtraTables<real_t> htab = hemx.view();
  // Table 9 as the HOST reads it: the photo-nuclear share `step_gamma` applies in zone 2.
  auto p9_at = [&](int m, real_t e) { return had::gamma_general_p9<real_t>(*htab.p9, m, e); };

  // One box per material, 10 km of half-width: nothing leaves on a first step - a 17 MeV photon
  // in air has a 420 m mean free path - and every lepton followed in section 3 stops inside it.
  const real_t kHalf = 1e7;
  geom::Volume<real_t>* d_vols[data::kNumMaterials] = {};
  for (int m = 0; m < data::kNumMaterials; ++m) {
    const geom::Volume<real_t> v[1] = {{{geom::SolidType::kBox, {kHalf, kHalf, kHalf}},
                                        geom::make_translation<real_t>({0, 0, 0}), 0, m,
                                        /*score_index=*/0}};
    cudaMalloc(&d_vols[m], sizeof(v));
    cudaMemcpy(d_vols[m], v, sizeof(v), cudaMemcpyHostToDevice);
  }
  auto scene_for = [&](int m) {
    Scene<real_t> s{};
    s.geometry = geom::Geometry<real_t>{d_vols[m], 1, 0};
    s.materials = d_mats;
    s.elements = d_elements;
    s.range_table = d_rt;
    s.photoelectric = d_pe;
    s.brems = brem.table;
    s.sb = brem.sb;
    s.rayleigh = d_ray;
    s.msc = d_msc;
    s.wv_lepton = d_wv;
    s.hadron_range = d_hrt;
    s.range_cut = real_t(0.7);
    s.scoring_volume = 0;
    return s;
  };

  // The wiring: the P19 fields as QBBC has them, a queue as deep as any section needs, the
  // refusal ledger and the three counters.
  constexpr int kQueueCap = 1 << 18;
  had::PendingInteraction<real_t>* d_q = nullptr;
  int* d_qc = nullptr;
  cudaMalloc(&d_q, sizeof(had::PendingInteraction<real_t>) * kQueueCap);
  cudaMalloc(&d_qc, sizeof(int));
  constexpr int kNR = static_cast<int>(had::HadronicRefusal::kNumHadronicRefusals);
  int* d_rn = nullptr;
  double* d_re = nullptr;
  unsigned long long* d_stats = nullptr;
  cudaMalloc(&d_rn, sizeof(int) * kNR);
  cudaMalloc(&d_re, sizeof(double) * kNR);
  cudaMalloc(&d_stats, sizeof(unsigned long long) * had::kNumEmxStats);
  had::HadronicWiring<real_t> had{};
  had.stage = had::HadronicStage::kFinal;
  had.emextra = emx.view;
  had.emx_queue.items = d_q;
  had.emx_queue.cursor = d_qc;
  had.emx_queue.capacity = kQueueCap;
  had.books.count = d_rn;
  had.books.energy = d_re;
  had.emx_stats = d_stats;
  auto reset = [&]() {
    cudaMemset(d_qc, 0, sizeof(int));
    cudaMemset(d_rn, 0, sizeof(int) * kNR);
    cudaMemset(d_re, 0, sizeof(double) * kNR);
    cudaMemset(d_stats, 0, sizeof(unsigned long long) * had::kNumEmxStats);
  };
  auto cursor = [&]() {
    int c = 0;
    cudaMemcpy(&c, d_qc, sizeof(int), cudaMemcpyDeviceToHost);
    return c;
  };
  auto entries = [&](int n) {
    std::vector<had::PendingInteraction<real_t>> v(static_cast<std::size_t>(std::max(n, 0)));
    if (n > 0) { cudaMemcpy(v.data(), d_q, sizeof(v[0]) * n, cudaMemcpyDeviceToHost); }
    return v;
  };

  constexpr int kMaxOut = 200000;
  Outcome* d_out = nullptr;
  cudaMalloc(&d_out, sizeof(Outcome) * kMaxOut);
  std::vector<Outcome> a(kMaxOut), b(kMaxOut);
  auto get = [&](std::vector<Outcome>& v, int n) {
    const cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
      fail("kernel: %s", cudaGetErrorString(err));
      return false;
    }
    cudaMemcpy(v.data(), d_out, sizeof(Outcome) * n, cudaMemcpyDeviceToHost);
    return true;
  };
  const int kT = 64;
  auto blocks = [&](int n) { return (n + kT - 1) / kT; };

  // ============================================================================================
  // 1. Bit-identity where the process is unreachable, and its converse
  // ============================================================================================
  //
  // WHAT A PHOTON STEP IS COMPARED WITH CHANGED IN P21. Until then the general process changed a
  // photon's step only through photonNuclear, so "the wiring against no wiring" isolated
  // photonNuclear at every energy. Since P21 the general process also takes Rayleigh out of the
  // sum from 2 m_e up (docs/RISK.md V208), so a photon above 2 m_e with the wiring is a different
  // step from one without it whether a nucleus is reachable or not. The photo-nuclear identity
  // is therefore taken AT FIXED GENERAL-PROCESS STATE - the wiring with photonNuclear on against
  // the same wiring with it off (`vs`) - and two identities take its place:
  //   * the general process OFF and photonNuclear off is the pre-P19 photon, the no-wiring call
  //     `b1_gpu_sched` makes, to the bit, at every energy (`vs = kNoGeneral`);
  //   * below 2 m_e the general process ON is that photon too (zones 0 and 1 have Rayleigh).
  // And the converse that shows the Rayleigh change acts: the general process on against the
  // no-wiring call at 1.5 and 6 MeV in water must differ - in EVERY step, since the total each
  // length is drawn from has lost a term.
  std::printf("-- 1. one step with the wiring against one without, tolerance zero --\n");
  {
    constexpr int kN = 20000;
    // What the first pass (always the wiring as QBBC has it, unless `kNoGeneral`) is compared
    // with in the second.
    enum Vs { kNoWiring, kNuclearOff, kNoGeneral };
    struct Cell { int kind; int m; real_t e; Vs vs; bool must_match; const char* why; };
    // kind: 0 gamma, 1 e-, 2 e+
    const Cell cells[] = {
        // Air at 0.8 MeV is the sharp one: argon's cross section is POSITIVE from 0.5 MeV, so
        // only the general process's zones - no photo-nuclear term below 2 m_e - keep it off.
        {0, data::kAir, 0.8, kNoWiring, true,
         "below 2 m_e, above argon's 0.5: zones 0-1 sum no sigN and keep Rayleigh"},
        {0, data::kWater, 1.0, kNoWiring, true, "below 2 m_e"},
        {0, data::kA150Tissue, 0.9, kNoWiring, true, "below 2 m_e"},
        {0, data::kBoneCompact, 1.02, kNoWiring, true, "below 2 m_e"},
        {0, data::kWater, 1.5, kNuclearOff, true, "zone 2, table 9 exactly 1 to 11.0799 MeV"},
        {0, data::kWater, 6.0, kNuclearOff, true, "the gamma gate's energy, table 9 is 1"},
        {0, data::kWater, 11.07, kNuclearOff, true, "a hair under table 9's last 1.0 node"},
        {0, data::kWater, 1.5, kNoGeneral, true, "general process off = the no-wiring photon"},
        {0, data::kWater, 6.0, kNoGeneral, true, "general process off = the no-wiring photon"},
        {0, data::kBoneCompact, 22.0, kNoGeneral, true, "... with photonNuclear off, at 22 MeV"},
        {1, data::kWater, 5.0, kNoWiring, true, "below oxygen's electro-nuclear 7.296 MeV"},
        {2, data::kWater, 7.2, kNoWiring, true, "below 7.296"},
        {0, data::kAir, 6.0, kNuclearOff, false,
         "argon is open from 0.5 MeV, so the steps MUST differ"},
        // Table 9's edge: oxygen's store is still exactly 0 at 11.49 MeV, but the general
        // process's linear table is below 1 from 11.0799, so the total - and every step - moves.
        {0, data::kWater, 11.49, kNuclearOff, false,
         "table 9's edge: store 0, table below 1, every step MUST differ"},
        {0, data::kWater, 1.5, kNoWiring, false,
         "Rayleigh left the sum at 2 m_e: every step MUST differ"},
        {0, data::kWater, 6.0, kNoWiring, false,
         "Rayleigh left the sum at 2 m_e: every step MUST differ"},
        {1, data::kWater, 50.0, kNoWiring, false, "open, so the extra uniform MUST move the steps"},
    };
    for (const Cell& c : cells) {
      const Scene<real_t> s = scene_for(c.m);
      const unsigned int key0 = 0xC0FFEEu + 977u * static_cast<unsigned>(c.m);
      had::HadronicWiring<real_t> second = had;
      if (c.vs == kNuclearOff) { second.photon_nuclear = false; }
      for (int pass = 0; pass < 2; ++pass) {
        reset();
        // `kNoGeneral`: the FIRST pass is the wiring with the general process and photonNuclear
        // off, the second the no-wiring call.
        had::HadronicWiring<real_t> first = had;
        if (c.vs == kNoGeneral) {
          first.gamma_general = had::GammaGeneralProcess::kOff;
          first.photon_nuclear = false;
        }
        const bool use = (pass == 0) || (c.vs == kNuclearOff);
        const had::HadronicWiring<real_t>& w = (pass == 0) ? first : second;
        if (c.kind == 0) {
          k_gamma<<<blocks(kN), kT>>>(s, w, use, c.e, kN, key0, d_out);
        } else if (c.kind == 1) {
          k_lepton<false><<<blocks(kN), kT>>>(s, w, use, c.e, kN, key0, d_out);
        } else {
          k_lepton<true><<<blocks(kN), kT>>>(s, w, use, c.e, kN, key0, d_out);
        }
        if (!get(pass == 0 ? a : b, kN)) { return 1; }
      }
      int differ = 0, queued = 0;
      for (int i = 0; i < kN; ++i) {
        if (!same(a[i], b[i])) { ++differ; }
        queued += a[i].queued;
      }
      const char* vs_name = (c.vs == kNoWiring)     ? "wiring vs none"
                            : (c.vs == kNuclearOff) ? "photonNuclear on vs off"
                                                    : "general off vs none";
      std::printf("   %-2s %-6s %6.2f MeV  %-23s %5d of %d steps differ, %3d queued  (%s)\n",
                  c.kind == 0 ? "g" : (c.kind == 1 ? "e-" : "e+"), mat_name(c.m), c.e, vs_name,
                  differ, kN, queued, c.why);
      if (c.must_match && differ != 0) {
        fail("%s %.2f MeV: %d steps differ where the process is unreachable", mat_name(c.m), c.e,
             differ);
      }
      if (!c.must_match && differ < kN / 2) {
        fail("%s %.2f MeV: only %d steps differ, so the identity cells above could have passed "
             "blind", mat_name(c.m), c.e, differ);
      }
      // The air cell is sharp only if argon really is open there: with the general process off
      // - no zones - the same photon has a photo-nuclear term.
      if (c.kind == 0 && c.m == data::kAir && c.must_match) {
        const real_t off = had::photon_nuclear_xs<real_t>(htab, had::GammaGeneralProcess::kOff,
                                                          c.m, mats[c.m], c.e);
        std::printf("      air %.2f MeV with the general process off: sigN = %.4g /mm\n", c.e,
                    off);
        if (!(off > 0)) { fail("air at %.2f MeV is not open, so its cell tests no zone", c.e); }
      }
    }
  }

  // ============================================================================================
  // 2. The photon's slice at its rate, zone by zone, in both configurations
  // ============================================================================================
  std::printf("-- 2. the photo-nuclear slice of the selection uniform --\n");
  {
    // (a) THE DEVICE'S CROSS SECTIONS ARE THE HOST'S. The host evaluation is the one
    // `tests/test_emextra_wiring.cu` compares with Geant4's element oracles; the stepper draws
    // from the device evaluation of the same functions on uploaded copies of the same tables.
    // Four processes, four materials, 97 log-spaced energies from 0.5 MeV to 100 GeV and the
    // edges the functions branch on: 2 m_e, oxygen's photo-nuclear threshold, the zone-3 edge,
    // the G4PARTICLEXS gamma data's 130 MeV top and its 150 MeV hand-over to CHIPS.
    {
      std::vector<XsProbe> probes;
      const had::EmExtraProcess procs[4] = {
          had::EmExtraProcess::kPhotonNuclear, had::EmExtraProcess::kElectronNuclear,
          had::EmExtraProcess::kPositronNuclear, had::EmExtraProcess::kMuonNuclear};
      std::vector<double> es;
      for (int k = 0; k <= 96; ++k) { es.push_back(0.5 * std::pow(10.0, k / 16.0)); }
      for (const double e : {1.0219978, 1.022, 11.499, 11.5, 99.999999, 100.0, 130.0, 149.9999,
                             150.0, 150.0001, 199.0, 200.0, 3000.0}) {
        es.push_back(e);
      }
      for (const auto p : procs) {
        for (int m = 0; m < data::kNumMaterials; ++m) {
          for (const double e : es) { probes.push_back({static_cast<int>(p), m, e, -1.0}); }
        }
      }
      const int np = static_cast<int>(probes.size());
      XsProbe* d_probes = nullptr;
      cudaMalloc(&d_probes, sizeof(XsProbe) * np);
      cudaMemcpy(d_probes, probes.data(), sizeof(XsProbe) * np, cudaMemcpyHostToDevice);
      k_xs<<<blocks(np), kT>>>(had.emextra, d_mats, d_probes, np);
      if (cudaDeviceSynchronize() != cudaSuccess) {
        fail("k_xs failed");
        return 1;
      }
      cudaMemcpy(probes.data(), d_probes, sizeof(XsProbe) * np, cudaMemcpyDeviceToHost);
      cudaFree(d_probes);
      int mismatch = 0, positive = 0;
      double worst = 0;
      for (const XsProbe& pr : probes) {
        const auto proc = static_cast<had::EmExtraProcess>(pr.process);
        hxs::MaterialXs<real_t> mx{};
        const double h =
            (proc == had::EmExtraProcess::kPhotonNuclear)
                ? had::photon_nuclear_xs<real_t>(htab, had::GammaGeneralProcess::kOn, pr.mat,
                                                 mats[pr.mat], pr.e)
                : had::emextra_xs_per_volume<real_t>(htab, proc, pr.mat, mats[pr.mat], pr.e, mx);
        if (h > 0) { ++positive; }
        const bool both_zero = (h == 0 && pr.xs == 0);
        const double rel = both_zero ? 0.0
                                     : std::fabs(h - pr.xs) / std::fmax(std::fabs(h),
                                                                        std::fabs(pr.xs));
        if (rel > worst) { worst = rel; }
        if (!(rel <= 1e-12)) {
          if (mismatch < 5) {
            std::printf("     %s in %s at %.7g MeV: host %.17g device %.17g\n",
                        had::emextra_process_name(proc), mat_name(pr.mat), pr.e, h, pr.xs);
          }
          ++mismatch;
        }
      }
      std::printf("   (a) %d device evaluations against the host's, %d positive: %d differ by "
                  "more than 1e-12, worst %.3g\n", np, positive, mismatch, worst);
      if (mismatch != 0) { fail("the device's cross sections are not the host's"); }
      if (positive < np / 2) { fail("too few positive cross sections for (a) to test anything"); }
    }

    // ZONE 2 WITH THE GENERAL PROCESS ON IS TABLE 9 SINCE P21. There the slice is `q > P9(E)`
    // and the length is drawn over `xs.total / P9` (stepper.cuh's note); everywhere else - zone 3,
    // and every energy with the general process off - it is P19's `u2 * (total + sigN) >= total`
    // with sigN from the store. Two zone-2 cells are on the table's edge in water: at 11.2 MeV the
    // store is exactly 0 and table 9 is not, so every photon queued there is one Geant4 also puts
    // on a nucleus with no cross section (126 of a million, counted), and every one is counted as
    // `kEmxTable9Edge`; at 11.55 MeV, just above oxygen's 11.499, the store is open and the table
    // still reads off its edge bin.
    struct Cell { int m; real_t e; bool general_on; };
    const Cell cells[] = {{data::kWater, 20.0, true},        {data::kBoneCompact, 22.0, true},
                          {data::kAir, 17.0, true},          {data::kA150Tissue, 60.0, true},
                          {data::kWater, 11.2, true},        {data::kWater, 11.55, true},
                          {data::kWater, 100.0, true},       {data::kWater, 150.0, true},
                          {data::kBoneCompact, 500.0, true}, {data::kWater, 100.0, false},
                          {data::kWater, 150.0, false},      {data::kBoneCompact, 500.0, false},
                          {data::kWater, 20.0, false},       {data::kAir, 0.8, true}};
    // A million photons a cell, in five launches of 200,000 with their own keys.
    constexpr int kN2 = 200000;
    constexpr int kBatches2 = 5;
    for (const Cell& c : cells) {
      const Scene<real_t> s = scene_for(c.m);
      had::HadronicWiring<real_t> h2 = had;
      h2.gamma_general =
          c.general_on ? had::GammaGeneralProcess::kOn : had::GammaGeneralProcess::kOff;
      reset();
      // The EM sum exactly as `step_gamma` forms it: with the general process on, no Rayleigh
      // from 2 m_e up (P21).
      const auto xs =
          em::gamma_macroscopic_xs<real_t>(mats[c.m], c.e, &pe, &rt, true, true, c.general_on);
      const bool zone2_on = c.general_on && c.e >= 1.0219978 && c.e < 100.0;
      const bool zone3_on = c.general_on && c.e >= 100.0;
      // The term `step_gamma` adds: table 9's in zone 2 (general on), the store's elsewhere.
      const real_t p9 = (zone2_on && c.e > htab.p9->threshold[c.m]) ? p9_at(c.m, c.e) : real_t(1);
      const real_t sn = zone2_on ? real_t(0)
                                 : had::photon_nuclear_xs<real_t>(htab, h2.gamma_general, c.m,
                                                                  mats[c.m], c.e);
      const real_t store = had::photon_nuclear_xs<real_t>(htab, had::GammaGeneralProcess::kOff,
                                                          c.m, mats[c.m], c.e);
      const real_t xs_total = (p9 < real_t(1)) ? xs.total / p9
                              : (sn > real_t(0)) ? xs.total + sn
                                                 : xs.total;
      // THE SELECTION REPLAYED, PHOTON BY PHOTON. Each photon's two uniforms are drawn again on
      // the host from its own key, and its step must be the one `G4GammaGeneralProcess` makes
      // of them: the length `-log(u1)` over the SUMMED total, and the photo-nuclear branch
      // exactly when the second uniform lands in the top slice - queued in zone 2 and with the
      // general process off, a conversion in zone 3. A binomial count cannot tell the top slice
      // from the bottom one, or the second uniform from a third; this can, with no statistics.
      int q = 0, conv = 0, boundary = 0;
      long long in_slice = 0, wrong_branch = 0, wrong_length = 0;
      for (int batch = 0; batch < kBatches2; ++batch) {
        const unsigned int key0 = 0xABCD000u + 0x100000u * static_cast<unsigned>(c.m)
                                  + static_cast<unsigned>(batch * kN2)
                                  + (c.general_on ? 0u : 0x8000000u);
        k_gamma<<<blocks(kN2), kT>>>(s, h2, true, c.e, kN2, key0, d_out);
        if (!get(a, kN2)) { return 1; }
        for (int i = 0; i < kN2; ++i) {
          q += a[i].queued;
          const bool is_conv = a[i].process == static_cast<int>(ProcessId::fGammaConversion);
          if (is_conv) { ++conv; }
          if (a[i].status == static_cast<int>(StepStatus::fGeomBoundary)) { ++boundary; }
          Philox<real_t> rng(key0 + static_cast<unsigned>(i), 0u, 0u);
          const real_t u1 = rng.uniform();
          const real_t u2 = rng.uniform();
          const bool top = (p9 < real_t(1)) ? (u2 > p9)
                                            : ((sn > real_t(0)) && (u2 * xs_total >= xs.total));
          if (top) { ++in_slice; }
          const bool branch_ok = zone3_on ? (!a[i].queued && (!top || is_conv))
                                          : ((a[i].queued != 0) == top);
          if (!branch_ok) { ++wrong_branch; }
          if (!close_rel(a[i].length, double(-log(u1) / xs_total), 1e-13)) { ++wrong_length; }
        }
      }
      unsigned long long st[had::kNumEmxStats] = {};
      cudaMemcpy(st, d_stats, sizeof(st), cudaMemcpyDeviceToHost);
      const double tot = double(xs_total);
      const double pn = (p9 < real_t(1)) ? 1.0 - double(p9) : double(sn) / tot;
      std::printf("   %-6s %7.2f MeV general %-3s replayed: %lld in the top slice, %lld steps on "
                  "the wrong branch, %lld with a length not drawn from the summed total\n",
                  mat_name(c.m), c.e, c.general_on ? "on" : "off", in_slice, wrong_branch,
                  wrong_length);
      if (wrong_branch != 0 || wrong_length != 0) {
        fail("%s %.2f MeV: the device's selection is not the top slice of the second uniform "
             "over the summed total", mat_name(c.m), c.e);
      }
      if (zone3_on && static_cast<long long>(st[had::kEmxZone3Conversion]) != in_slice) {
        fail("%s %.1f MeV: %llu zone-3 hand-offs counted for %lld photons in the slice",
             mat_name(c.m), c.e, st[had::kEmxZone3Conversion], in_slice);
      }
      // Table 9's edge, counted: every queued photon whose store is exactly zero, and no other.
      const long long want_edge = (zone2_on && !(store > real_t(0))) ? q : 0;
      if (static_cast<long long>(st[had::kEmxTable9Edge]) != want_edge) {
        fail("%s %.2f MeV: %llu table-9 edge interactions counted for %lld", mat_name(c.m), c.e,
             st[had::kEmxTable9Edge], want_edge);
      }
      // Conditioned on an interaction inside the box, which is every photon here: the selection
      // uniform is independent of the length uniform, so the condition does not bias it.
      const double n = double(kBatches2 * kN2 - boundary);
      auto zscore = [&](double k, double p) {
        const double se = std::sqrt(std::fmax(n * p * (1 - p), 1.0));
        return (k - n * p) / se;
      };
      const double z_q = zscore(q, zone3_on ? 0.0 : pn);
      const double z_h = zscore(double(st[had::kEmxZone3Conversion]), zone3_on ? pn : 0.0);
      // Conversion's share: its own cross section of the EM total, times the EM share - P9 in
      // zone 2, the rest of the summed total elsewhere - plus the photo-nuclear slice in zone 3.
      const double p_conv = (p9 < real_t(1))
                                ? double(xs.pair) / double(xs.total) * double(p9)
                                : (double(xs.pair) + (zone3_on ? double(sn) : 0.0)) / tot;
      const double z_c = zscore(conv, p_conv);
      std::printf("   %-6s %7.2f MeV general %-3s %s %.4e | queued %5d (z %+5.2f) | "
                  "zone-3 hand-offs %5llu (z %+5.2f) | conversions %6d (z %+5.2f) | edge %llu\n",
                  mat_name(c.m), c.e, c.general_on ? "on" : "off",
                  (p9 < real_t(1)) ? "1-P9    " : "sigN/tot", pn, q, z_q,
                  st[had::kEmxZone3Conversion], z_h, conv, z_c, st[had::kEmxTable9Edge]);
      if (boundary > kBatches2 * kN2 / 100) {
        fail("%d first steps reached the boundary; the box is meant to hold them", boundary);
      }
      if (std::fabs(z_q) > 5 || std::fabs(z_h) > 5 || std::fabs(z_c) > 5) {
        fail("the photo-nuclear slice is not at its rate at %.2f MeV in %s (general %s)", c.e,
             mat_name(c.m), c.general_on ? "on" : "off");
      }
      if (zone3_on && q != 0) { fail("zone 3 queued %d photo-nuclear interactions", q); }
      if (c.e < 1.022 && (q != 0 || sn != 0 || p9 != 1)) {
        fail("a photon below 2 m_e has a photo-nuclear term");
      }
      if (c.e > 1.022 && !(pn > 1e-4)) {
        fail("%s %.1f MeV: the photo-nuclear share %.3g is too small for this cell to test "
             "anything", mat_name(c.m), c.e, pn);
      }
      if (c.e == real_t(11.2) && !(store == 0 && p9 < 1 && q > 0)) {
        fail("water 11.2 MeV is meant to be table 9's edge: a zero store, P9 below 1, queued");
      }
    }
  }

  // ============================================================================================
  // 3. The lepton's length, at its rate
  // ============================================================================================
  std::printf("-- 3. electro-nuclear interactions along the realised path, in bone --\n");
  std::vector<had::PendingInteraction<real_t>> lepton_q;
  {
    constexpr int kNF = 100000;
    Follow* d_f = nullptr;
    cudaMalloc(&d_f, sizeof(Follow) * kNF);
    std::vector<Follow> f(kNF);
    const int m = data::kBoneCompact;
    const Scene<real_t> s = scene_for(m);
    for (int pos = 0; pos < 2; ++pos) {
      for (const real_t e0 : {real_t(1000), real_t(200)}) {
        reset();
        if (pos) {
          k_follow_lepton<true><<<blocks(kNF), kT>>>(s, had, m, e0, kNF, 0x3000u, d_f);
        } else {
          k_follow_lepton<false><<<blocks(kNF), kT>>>(s, had, m, e0, kNF, 0x3000u, d_f);
        }
        const cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
          fail("kernel: %s", cudaGetErrorString(err));
          return 1;
        }
        cudaMemcpy(f.data(), d_f, sizeof(Follow) * kNF, cudaMemcpyDeviceToHost);
        double mu = 0;
        long long k = 0, steps = 0;
        int capped = 0;
        for (int i = 0; i < kNF; ++i) {
          mu += f[i].mu;
          k += f[i].queued;
          steps += f[i].steps;
          if (f[i].steps >= 20000) { ++capped; }
        }
        const double z = (double(k) - mu) / std::sqrt(std::fmax(mu, 1.0));
        std::printf("   %s %5.0f MeV: %lld queued against a Poisson mean of %.1f over %lld steps"
                    ", z %+.2f\n", pos ? "e+" : "e-", e0, k, mu, steps, z);
        if (std::fabs(z) > 5) { fail("the lepto-nuclear rate is off its cross section"); }
        if (mu < 20) { fail("too few expected interactions (%.1f) to test the rate", mu); }
        if (capped != 0) { fail("%d tracks hit the 20,000-step guard", capped); }
        const int nq = cursor();
        if (nq != k) { fail("the queue holds %d entries for %lld queued steps", nq, k); }
        // Every entry, field by field: what `run_emextra_drain` reads off it.
        const ParticleType want = pos ? ParticleType::kPositron : ParticleType::kElectron;
        const had::EmExtraProcess proc = had::emextra_process_of(want);
        int bad = 0, lost = 0;
        for (const auto& e : entries(std::min(nq, kQueueCap))) {
          hxs::MaterialXs<real_t> mx{};
          const double want_xs =
              had::emextra_xs_per_volume<real_t>(htab, proc, m, mats[m], e.ekin_pre, mx);
          // The track is the POST-step lepton (see the muon's note in section 4).
          if (e.track.ekin < e.ekin_pre) { ++lost; }
          const double dir_norm = std::sqrt(e.dir_pre.x * e.dir_pre.x + e.dir_pre.y * e.dir_pre.y
                                            + e.dir_pre.z * e.dir_pre.z);
          const bool ok = e.species == want && e.track.species == want
                          && e.kind == had::InteractionKind::kInelastic
                          && e.bucket == had::InteractionBucket::kLeptoNuclear
                          && e.model == had::InelasticModel::kNone && e.material == m
                          && e.score_slot == 0 && e.volume_pre == 0
                          && e.status == StepStatus::fPostStepDoItProc && e.true_length > 0
                          && e.ekin_pre <= e0 && e.track.ekin > 0 && e.track.ekin <= e.ekin_pre
                          && e.xs_at_step_start > 0
                          && close_rel(double(e.xs_at_step_start), want_xs, 1e-12)
                          && std::fabs(dir_norm - 1.0) < 1e-9;
          if (!ok) { ++bad; }
          lepton_q.push_back(e);
        }
        if (bad != 0) { fail("%d lepto-nuclear entries do not carry what the drain reads", bad); }
        if (lost < nq * 9 / 10) { fail("the lepton entries are not the post-step state"); }
      }
    }
    cudaFree(d_f);
  }

  // ============================================================================================
  // 4. The muon: a draw every step, and the enqueue
  // ============================================================================================
  std::printf("-- 4. muonNuclear in step_hadron --\n");
  {
    constexpr int kN = 20000;
    const Scene<real_t> s = scene_for(data::kWater);
    // With muonNuclear off the muon's step is the pre-P19 step; with it on every step draws one
    // uniform more, so the two MUST differ - the clamp makes the cross section positive at
    // 300 MeV, a third of the table's lowest node.
    had::HadronicWiring<real_t> off = had;
    off.muon_nuclear = false;
    reset();
    k_muon<<<blocks(kN), kT>>>(s, off, 300, kN, 0x5000u, d_out);
    if (!get(a, kN)) { return 1; }
    reset();
    k_muon<<<blocks(kN), kT>>>(s, had, 300, kN, 0x5000u, d_out);
    if (!get(b, kN)) { return 1; }
    int differ = 0, q_real = 0;
    for (int i = 0; i < kN; ++i) {
      differ += same(a[i], b[i]) ? 0 : 1;
      q_real += b[i].queued;
    }
    std::printf("   300 MeV mu- in water, muonNuclear off against on: %d of %d steps differ, "
                "%d queued\n", differ, kN, q_real);
    if (differ < kN / 2) {
      fail("muonNuclear on moved only %d muon steps - it drew nothing", differ);
    }
    // The enqueue, with the Kokoulin table scaled by 1e8 so that a step reaches it - a 0.13 mm
    // mean free path in place of 13 km. A MECHANISM check and nothing else: the table is the
    // test's own, uploaded beside the real one.
    auto* scaled = new hxs::kokoulin::KokoulinTable<real_t>(*hemx.kokoulin);
    for (int z = 0; z < hxs::kokoulin::kMaxZ; ++z) {
      for (int k = 0; k < hxs::kokoulin::kNodes; ++k) { scaled->value[z][k] *= 1e8; }
    }
    hxs::kokoulin::KokoulinTable<real_t>* d_scaled = nullptr;
    cudaMalloc(&d_scaled, sizeof(*scaled));
    cudaMemcpy(d_scaled, scaled, sizeof(*scaled), cudaMemcpyHostToDevice);
    had::HadronicWiring<real_t> boosted = had;
    boosted.emextra.kokoulin = d_scaled;
    reset();
    k_muon<<<blocks(kN), kT>>>(s, boosted, 2000, kN, 0x6000u, d_out);
    if (!get(a, kN)) { return 1; }
    int q = 0, named = 0;
    for (int i = 0; i < kN; ++i) {
      q += a[i].queued;
      if (a[i].queued && a[i].process == static_cast<int>(ProcessId::fMuonNuclear)) { ++named; }
    }
    int bad = 0, lost = 0;
    const int nq = cursor();
    for (const auto& e : entries(std::min(nq, kQueueCap))) {
      if (e.species != ParticleType::kMuonMinus
          || e.bucket != had::InteractionBucket::kLeptoNuclear
          || e.kind != had::InteractionKind::kInelastic || e.ekin_pre != real_t(2000)
          || !(e.xs_at_step_start > 0) || e.material != data::kWater
          || !(e.track.ekin <= e.ekin_pre) || e.status != StepStatus::fPostStepDoItProc) {
        ++bad;
      }
      // The entry is the POST-step muon, its continuous loss applied. Not every one has lost
      // energy - at a 0.13 mm mean free path the Urban fluctuation model gives a step with no
      // collision about one time in 180 (111 of 19,967 on the first run) - but a queue that
      // held the PRE-step state would show none that had.
      if (e.track.ekin < e.ekin_pre) { ++lost; }
    }
    std::printf("   2 GeV mu- in water with the table x1e8: %d of %d steps queued (%d named "
                "fMuonNuclear), %d of %d entries malformed, %d past their continuous loss\n", q,
                kN, named, bad, nq, lost);
    if (q < kN / 2) { fail("a muon step reached the lepto-nuclear queue only %d times", q); }
    if (named != q || nq != q) {
      fail("queued muon steps are not all fMuonNuclear queue entries");
    }
    if (bad != 0) { fail("muon queue entries do not carry what the drain reads"); }
    if (lost < nq * 9 / 10) { fail("the muon entries are not the post-step state"); }
    cudaFree(d_scaled);
    delete scaled;
  }

  // ============================================================================================
  // 5. The photon's queue entry, and the host run of a sample of photon and lepton entries
  // ============================================================================================
  std::printf("-- 5. queue entries through run_emextra, keyed as the drain keys them --\n");
  {
    constexpr int kN5 = 200000;
    const int m = data::kBoneCompact;
    const real_t e0 = 20.0;
    const Scene<real_t> s = scene_for(m);
    reset();
    k_gamma<<<blocks(kN5), kT>>>(s, had, true, e0, kN5, 0x7000u, d_out);
    if (!get(a, kN5)) { return 1; }
    const int nq = cursor();
    std::vector<had::PendingInteraction<real_t>> photon_q = entries(std::min(nq, kQueueCap));
    // The entry's cross section is the photo-nuclear part of the total its length was drawn from:
    // in zone 2 since P21 the one table 9 implies, `xs.total/P9 - xs.total`.
    const auto xs20 = em::gamma_macroscopic_xs<real_t>(mats[m], e0, &pe, &rt, true, true, true);
    const real_t p9_20 = p9_at(m, e0);
    const double want_xs = double(xs20.total / p9_20 - xs20.total);
    int bad = 0;
    for (const auto& e : photon_q) {
      // A photon has no along-step physics: the entry is the pre-step photon moved to the
      // interaction point, (0,0,0) + L * (0,0,1).
      const bool ok = e.species == ParticleType::kGamma && e.track.species == ParticleType::kGamma
                      && e.kind == had::InteractionKind::kInelastic
                      && e.bucket == had::InteractionBucket::kPhotoNuclear
                      && e.model == had::InelasticModel::kNone && e.ekin_pre == e0
                      && e.track.ekin == e0 && e.pos_pre.x == 0 && e.pos_pre.y == 0
                      && e.pos_pre.z == 0 && e.dir_pre.z == 1 && e.track.pos.z == e.true_length
                      && e.true_length > 0 && e.material == m && e.score_slot == 0
                      && e.volume_pre == 0 && e.edep == 0 && e.child_count == 0
                      && e.status == StepStatus::fPostStepDoItProc
                      && close_rel(double(e.xs_at_step_start), want_xs, 1e-12);
      if (!ok) { ++bad; }
    }
    std::printf("   g 20 MeV bone: %d queued, %d malformed\n", nq, bad);
    if (nq == 0) { fail("no photo-nuclear entry to check"); }
    if (bad != 0) { fail("%d photo-nuclear entries do not carry what the drain reads", bad); }

    // P21: TABLE 9's EDGE, queued by the device and run as the drain runs it. A million photons
    // of 11.2 MeV in water, where the store is exactly 0 and the table is not; each entry the
    // stepper queued goes through `run_emextra` with the general process on, and every one must
    // RUN - on water's first element, as Geant4's all-zero `SampleZandA` leaves it - and not trip
    // `kEmExtraRefused`, which is what P19's drain would have booked.
    {
      long long edge_q = 0;
      std::vector<had::PendingInteraction<real_t>> edge_entries;
      const Scene<real_t> sw = scene_for(data::kWater);
      for (int batch = 0; batch < 5; ++batch) {
        reset();
        k_gamma<<<blocks(kN5), kT>>>(sw, had, true, 11.2, kN5,
                                     0x7800000u + static_cast<unsigned>(batch * kN5), d_out);
        if (!get(a, kN5)) { return 1; }
        const int n = cursor();
        edge_q += n;
        for (const auto& e : entries(std::min(n, kQueueCap))) { edge_entries.push_back(e); }
      }
      std::printf("   g 11.2 MeV water (table 9's edge): %lld queued of 1,000,000\n", edge_q);
      if (edge_q == 0) { fail("table 9's edge queued nothing at 11.2 MeV in water"); }
      for (const auto& e : edge_entries) {
        if (e.bucket != had::InteractionBucket::kPhotoNuclear || e.material != data::kWater
            || !(e.xs_at_step_start > 0)) {
          fail("an edge entry does not carry what the drain reads");
          break;
        }
      }
      photon_q.insert(photon_q.end(), edge_entries.begin(), edge_entries.end());
    }

    const std::string pe_dir = host::g4photon_evaporation_dir();
    if (pe_dir.empty()) {
      fail("PhotonEvaporation not found");
    } else {
      static data::LevelTableStorage lts;
      data::read_all_level_data(
          lts, pe_dir, data::kLevelZMax, [](int Z, int A) { return deex::shell_correction(A, Z); },
          [](int Z, int A) { return deex::level_manager_level_density(Z, A); });
      const data::LevelTable lt = lts.view();
      static deex::FermiPoolStorage fps;
      deex::build_fermi_pool(fps, lt);
      const deex::FermiPool fpool = fps.view();
      auto* slot = new had::InteractionSlot<real_t>();
      struct Tally {
        int tried = 0, ran = 0, tripwire = 0, refused = 0, unbalanced = 0;
        int edge = 0, edge_first = 0;  ///< P21: zero-store entries, and those on element 0
      };
      auto run_one = [&](const had::PendingInteraction<real_t>& e, Tally& t) {
        ++t.tried;
        hp::HadProjectile<real_t> proj;
        proj.pdg = pdg_code(e.species);
        proj.charge = particle_def<real_t>(e.species).charge;
        proj.mass = particle_def<real_t>(e.species).mass;
        proj.kin_energy = e.track.ekin;
        proj.baryon_number = 0;
        // `run_emextra_drain`'s key: the queued track's own, and the interaction purpose.
        Philox<real_t> rng(e.track.rng_key, e.track.step, had::kInteractionRngPurpose);
        had::EmExtraDiag dg;
        had::InteractionOutcome o;
        if (e.bucket == had::InteractionBucket::kPhotoNuclear) {
          o = had::run_emextra<real_t, had::InteractionBucket::kPhotoNuclear>(
              proj, e.species, mats[e.material], e.material, htab, e.ekin_pre, *slot, lt, fpool,
              rng, &dg);
        } else {
          o = had::run_emextra<real_t, had::InteractionBucket::kLeptoNuclear>(
              proj, e.species, mats[e.material], e.material, htab, e.ekin_pre, *slot, lt, fpool,
              rng, &dg);
        }
        if (!o.ran) {
          // The tripwire is the store finding no cross section where the stepper drew one: the
          // refusal `run_emextra` books before it calls any model.
          if (o.refusal == had::HadronicRefusal::kEmExtraRefused && dg.emextra_refusal == 0) {
            ++t.tripwire;
          } else {
            ++t.refused;
          }
          return;
        }
        ++t.ran;
        if (dg.zero_store_edge) {
          ++t.edge;
          if (o.target_z == static_cast<int>(mats[e.material].z[0] + 0.5)) { ++t.edge_first; }
        }
        had::fill_result_into<real_t, had::kInteractionSecondaryCap,
                              had::kInteractionSecondaryCap>(
            slot->fs, e.track.dir, real_t(0), real_t(1), had::emextra_has_at_rest(e.species),
            slot->pdg_mass, slot->filled);
        const auto& fr = slot->filled;
        int bsum = 0, qsum = 0;
        for (int i = 0; i < fr.n_secondaries; ++i) {
          const auto& sj = fr.secondaries[i];
          if (sj.a > 0) {
            bsum += sj.a;
            qsum += sj.z;
          } else if (sj.pdg != 11) {
            const ParticleType st = particle_type_of_pdg(sj.pdg);
            if (st != ParticleType::kNumTypes) {
              bsum += had::baryon_number_of(st, 0);
              qsum += static_cast<int>(std::lrint(particle_def<real_t>(st).charge));
            }
          }
        }
        const bool survives = fr.status != hp::TrackStatusChange::kStopAndKill;
        if (survives) { qsum += static_cast<int>(std::lrint(double(proj.charge))); }
        const bool untouched = survives && fr.n_secondaries == 0;
        const int want_q = static_cast<int>(std::lrint(double(proj.charge))) + o.target_z;
        if (!untouched && (bsum != o.target_a || qsum != want_q)) { ++t.unbalanced; }
      };
      Tally tp, tl;
      // The first 60 photon entries (bone, 20 MeV) and every one of table 9's edge (water,
      // 11.2 MeV), which `photon_q` carries after them.
      int edge_entries = 0;
      for (std::size_t k = 0; k < photon_q.size(); ++k) {
        const bool is_edge = photon_q[k].material == data::kWater;
        if (is_edge) { ++edge_entries; }
        if (is_edge || k < 60) { run_one(photon_q[k], tp); }
      }
      for (std::size_t k = 0; k < lepton_q.size() && k < 60; ++k) { run_one(lepton_q[k], tl); }
      std::printf("   photon entries: %d run, %d ran, %d refused by name, %d tripwires, %d "
                  "unbalanced; table 9's edge: %d of %d ran on a zero store, %d of them on water's "
                  "first element\n", tp.tried, tp.ran, tp.refused, tp.tripwire, tp.unbalanced,
                  tp.edge, edge_entries, tp.edge_first);
      if (tp.edge != edge_entries || tp.edge_first != edge_entries || edge_entries == 0) {
        fail("table 9's edge entries did not all run on the first element as Geant4 runs them");
      }
      std::printf("   lepton entries: %d run, %d ran, %d refused by name, %d tripwires, %d "
                  "unbalanced\n", tl.tried, tl.ran, tl.refused, tl.tripwire, tl.unbalanced);
      if (tp.tried == 0 || tl.tried == 0) { fail("no entries to run"); }
      if (tp.tripwire + tl.tripwire != 0) {
        fail("an entry's pre-step energy and material give the drain no cross section");
      }
      if (tp.ran != tp.tried || tl.ran != tl.tried) {
        fail("an entry below the FTF and QGS arms did not run");
      }
      if (tp.unbalanced + tl.unbalanced != 0) { fail("baryon number or charge not conserved"); }
      delete slot;
    }
  }

  // ============================================================================================
  // 6. A full queue: refused by name, disposed of conservatively
  // ============================================================================================
  std::printf("-- 6. a queue of four entries --\n");
  {
    constexpr int kN6 = 200000;
    const real_t e0 = 22.0;
    const Scene<real_t> s = scene_for(data::kWater);
    had::HadronicWiring<real_t> small = had;
    small.emx_queue.capacity = 4;
    reset();
    k_gamma<<<blocks(kN6), kT>>>(s, small, true, e0, kN6, 0x8000u, d_out);
    if (!get(a, kN6)) { return 1; }
    std::vector<int> rn(kNR);
    std::vector<double> re(kNR);
    cudaMemcpy(rn.data(), d_rn, sizeof(int) * kNR, cudaMemcpyDeviceToHost);
    cudaMemcpy(re.data(), d_re, sizeof(double) * kNR, cudaMemcpyDeviceToHost);
    int q = 0, disposed = 0, pn_steps = 0;
    for (int i = 0; i < kN6; ++i) {
      q += a[i].queued;
      if (a[i].process == static_cast<int>(ProcessId::fPhotoNuclear)) {
        ++pn_steps;
        if (!a[i].queued && a[i].status == static_cast<int>(StepStatus::fPostStepDoItProc)
            && a[i].edep == e0 && a[i].ekin == 0.0 && a[i].alive == 0) {
          ++disposed;
        }
      }
    }
    const int full = rn[static_cast<int>(had::HadronicRefusal::kInelasticQueueFull)];
    const int size = rn[static_cast<int>(had::HadronicRefusal::kPhotoNuclear)];
    std::printf("   22 MeV photons in water: %d photo-nuclear steps, %d queued, %d refused as "
                "kInelasticQueueFull, %d in the kPhotoNuclear SIZE row, %d killed with their "
                "energy deposited\n", pn_steps, q, full, size, disposed);
    if (q != 4) { fail("a four-entry queue took %d entries", q); }
    if (full == 0 || full != size || full != disposed || full + q != pn_steps) {
      fail("the full queue's refusals are not booked in both groups and disposed of");
    }
    if (std::fabs(re[static_cast<int>(had::HadronicRefusal::kPhotoNuclear)] - e0 * size) > 1e-6
        || std::fabs(re[static_cast<int>(had::HadronicRefusal::kInelasticQueueFull)]
                     - e0 * full) > 1e-6) {
      fail("the refusal rows' energy is not the refused photons' energy");
    }
  }

  // ============================================================================================
  // 7. P21: the port's first interactions against the running Geant4's
  // ============================================================================================
  //
  // `ref/gammagp/gammagp.cc` counts which sub-process of QBBC's G4GammaGeneralProcess takes the
  // first interaction of a million photons a point (`gammagp_counts.csv`) - forty million at
  // 1.5 MeV, so that Geant4's side of the Rayleigh comparison is not its own noise (docs/RISK.md
  // V223) - and here the port's stepper does the same with a million first steps, general
  // process on, in a box nothing leaves; each process's count is compared with Geant4's as two
  // binomial samples. Rayleigh above 2 m_e is not a rate: it is zero, in both, and asserted so.
  // Everything else is asserted inside 3 sigma (every z is printed; docs/RISK.md has them).
  std::printf("-- 7. first interactions against the running G4GammaGeneralProcess --\n");
  {
    struct G4Count { int mat; double e; long long n; std::string process; long long count; };
    std::vector<G4Count> g4;
    {
      const char* env = std::getenv("G4GPU_ORACLE");
      const std::string path =
          std::string((env != nullptr && env[0] != '\0') ? env : "ref/oracle") +
          "/gammagp_counts.csv";
      FILE* f = std::fopen(path.c_str(), "r");
      if (f == nullptr) {
        fail("cannot read %s - run ref/oracle/run.bat", path.c_str());
      } else {
        static char line[4096];
        const char* g4mat[data::kNumMaterials] = {"G4_AIR", "G4_WATER", "G4_A-150_TISSUE",
                                                  "G4_BONE_COMPACT_ICRU"};
        while (std::fgets(line, sizeof line, f) != nullptr) {
          char mname[64] = {}, proc[64] = {};
          double e = 0;
          long long n = 0, k = 0;
          if (std::sscanf(line, "%63[^,],%lf,%lld,%63[^,],%lld,", mname, &e, &n, proc, &k) != 5) {
            continue;
          }
          for (int m = 0; m < data::kNumMaterials; ++m) {
            if (std::string(mname) == g4mat[m]) { g4.push_back({m, e, n, proc, k}); }
          }
        }
        std::fclose(f);
      }
    }
    auto g4_count = [&](int m, double e, const char* process, long long& n) -> long long {
      for (const G4Count& c : g4) {
        if (c.mat == m && std::fabs(c.e - e) < 1e-9 && c.process == process) {
          n = c.n;
          return c.count;
        }
      }
      n = -1;
      return -1;
    };
    struct Point { int m; real_t e; };
    // No Rayleigh from 2 m_e up, in water and in bone (docs/RISK.md V208); table 9 at V209's
    // points across the giant resonance; and its zero-store edge at 11.2 MeV in water.
    const Point points[] = {{data::kWater, 1.5},         {data::kBoneCompact, 1.5},
                            {data::kWater, 11.2},        {data::kWater, 20.0},
                            {data::kWater, 22.0},        {data::kWater, 60.0},
                            {data::kBoneCompact, 20.0},  {data::kBoneCompact, 22.0},
                            {data::kBoneCompact, 60.0},  {data::kWater, 99.9},
                            {data::kBoneCompact, 99.9},  {data::kAir, 17.0},
                            {data::kAir, 6.0},           {data::kA150Tissue, 60.0}};
    // THE COMPARISON CAN TELL THE TABLE FROM THE CROSS SECTION: Geant4's photonNuclear count
    // against what P19's rule, sigN/(total + sigN), would have made of it. Collected over the
    // points and required to fail somewhere by far - V209 measured -35 sigma at 22 MeV in bone.
    double worst_old_rule = 0;
    const char* procs[5] = {"compt", "conv", "phot", "Rayl", "photonNuclear"};
    constexpr int kN7 = 200000;
    constexpr int kBatches7 = 5;
    for (const Point& pt : points) {
      const Scene<real_t> s = scene_for(pt.m);
      long long port[5] = {}, boundary = 0;
      for (int batch = 0; batch < kBatches7; ++batch) {
        reset();
        const unsigned int key0 = 0x2100000u + 0x10000000u * static_cast<unsigned>(pt.m)
                                  + static_cast<unsigned>(batch * kN7);
        k_gamma<<<blocks(kN7), kT>>>(s, had, true, pt.e, kN7, key0, d_out);
        if (!get(a, kN7)) { return 1; }
        for (int i = 0; i < kN7; ++i) {
          if (a[i].status == static_cast<int>(StepStatus::fGeomBoundary)) { ++boundary; }
          if (a[i].queued || a[i].process == static_cast<int>(ProcessId::fPhotoNuclear)) {
            ++port[4];
          } else if (a[i].process == static_cast<int>(ProcessId::fCompton)) {
            ++port[0];
          } else if (a[i].process == static_cast<int>(ProcessId::fGammaConversion)) {
            ++port[1];
          } else if (a[i].process == static_cast<int>(ProcessId::fPhotoelectric)) {
            ++port[2];
          } else if (a[i].process == static_cast<int>(ProcessId::fRayleigh)) {
            ++port[3];
          }
        }
      }
      const long long n_port = static_cast<long long>(kN7) * kBatches7 - boundary;
      long long n_g4_point = 0;
      g4_count(pt.m, pt.e, "compt", n_g4_point);
      std::printf("   %-6s %6.2f MeV, %lld photons here and %lld in Geant4:", mat_name(pt.m), pt.e,
                  n_port, n_g4_point);
      for (int k = 0; k < 5; ++k) {
        long long n_g4 = 0;
        const long long k_g4 = g4_count(pt.m, pt.e, procs[k], n_g4);
        if (k_g4 < 0) {
          fail("%s %.2f MeV: no Geant4 count for %s in gammagp_counts.csv", mat_name(pt.m),
               pt.e, procs[k]);
          continue;
        }
        // Two binomial samples of one probability: the pooled estimate's standard error.
        const double p = double(port[k] + k_g4) / double(n_port + n_g4);
        const double se = std::sqrt(std::fmax(p * (1 - p) * (1.0 / n_port + 1.0 / n_g4), 1e-300));
        const double z = (double(port[k]) / n_port - double(k_g4) / n_g4) / se;
        std::printf("  %s %lld/%lld", procs[k], port[k], k_g4);
        if (port[k] + k_g4 >= 20) { std::printf(" (z %+.2f)", z); }
        if (k == 3) {
          if (pt.e >= double(had::gamma_general_min_ee<real_t>()) && (port[k] != 0 || k_g4 != 0)) {
            fail("%s %.2f MeV: a Rayleigh scatter above 2 m_e (port %lld, Geant4 %lld)",
                 mat_name(pt.m), pt.e, port[k], k_g4);
          }
        } else if (port[k] + k_g4 >= 20 && std::fabs(z) > 3.0) {
          fail("%s %.2f MeV: %s is %.2f sigma from Geant4's count", mat_name(pt.m), pt.e,
               procs[k], z);
        }
      }
      std::printf("\n");
      if (boundary != 0) { fail("%lld first steps reached the boundary", boundary); }
      {
        long long n_g4 = 0;
        const long long k_g4 = g4_count(pt.m, pt.e, "photonNuclear", n_g4);
        const auto xs = em::gamma_macroscopic_xs<real_t>(mats[pt.m], pt.e, &pe, &rt, true, true,
                                                         true);
        const double sn = double(had::photon_nuclear_xs<real_t>(
            htab, had::GammaGeneralProcess::kOff, pt.m, mats[pt.m], pt.e));
        const double p_old = sn / (double(xs.total) + sn);
        if (k_g4 >= 0 && p_old > 0) {
          const double z_old = (double(k_g4) - n_g4 * p_old) / std::sqrt(n_g4 * p_old * (1 - p_old));
          const double p_new = 1.0 - double(p9_at(pt.m, pt.e));
          const double z_new = (double(k_g4) - n_g4 * p_new) / std::sqrt(n_g4 * p_new * (1 - p_new));
          std::printf("      Geant4's photonNuclear %lld against table 9's 1 - P9 = %.4e: z %+.2f;"
                      " against P19's sigN/(total + sigN) = %.4e: z %+.2f\n", k_g4, p_new, z_new,
                      p_old, z_old);
          if (std::fabs(z_old) > worst_old_rule) { worst_old_rule = std::fabs(z_old); }
        }
      }
    }
    if (worst_old_rule < 10.0) {
      fail("Geant4's photo-nuclear counts never part from sigN/sum by 10 sigma - section 7 "
           "could not tell table 9 from the cross section");
    }
    // The converse, so that the zero above is shown able to be anything else: the general process
    // OFF scatters by Rayleigh at 1.5 MeV in water, at its share of the summed cross section.
    {
      had::HadronicWiring<real_t> off = had;
      off.gamma_general = had::GammaGeneralProcess::kOff;
      const Scene<real_t> s = scene_for(data::kWater);
      long long rayl = 0;
      for (int batch = 0; batch < kBatches7; ++batch) {
        reset();
        k_gamma<<<blocks(kN7), kT>>>(s, off, true, 1.5, kN7,
                                     0x2700000u + static_cast<unsigned>(batch * kN7), d_out);
        if (!get(a, kN7)) { return 1; }
        for (int i = 0; i < kN7; ++i) {
          if (a[i].process == static_cast<int>(ProcessId::fRayleigh)) { ++rayl; }
        }
      }
      const auto xs = em::gamma_macroscopic_xs<real_t>(mats[data::kWater], 1.5, &pe, &rt);
      const double share = double(xs.rayleigh) / double(xs.total);
      const double n = double(kN7) * kBatches7;
      const double z = (double(rayl) - n * share) / std::sqrt(n * share * (1 - share));
      std::printf("   water   1.50 MeV, general process OFF: %lld Rayleigh scatters against its "
                  "share %.4e (z %+.2f)\n", rayl, share, z);
      if (rayl == 0 || std::fabs(z) > 5) {
        fail("with the general process off Rayleigh is not at its share - the zero above "
             "would be blind");
      }
    }
  }

  // ============================================================================================
  // 8. P26: the photon on G4GammaGeneralProcess's own tables
  // ============================================================================================
  // `step_gamma` with the tables uploaded and read: the length over the zone's total
  // (LambdaGeneral0 + the photoelectric model in zone 0, 2, 6, 10) and the process from the zone's
  // walk on the second uniform (`had::gamma_general_select`). Replayed photon by photon on the host
  // from each photon's own key against `hemx_t`'s tables - which tests/test_gamma_general_tables.cu
  // holds to Geant4's to 6e-16 - in all four zones; then section 7's first interactions against
  // Geant4's forty million.
  std::printf("-- 8. P26: the photon on the general process's own tables --\n");
  {
    had::HadronicWiring<real_t> had_t = had;
    had_t.emextra = emx_t.view;
    const had::EmExtraTables<real_t> ht8 = hemx_t.view();
    struct Cell8 { int m; real_t e; };
    const Cell8 cells8[] = {{data::kWater, 0.03},       {data::kBoneCompact, 0.05},
                            {data::kAir, 0.12},         {data::kWater, 0.5},
                            {data::kAir, 0.8},          {data::kWater, 1.2},
                            {data::kBoneCompact, 1.5},  {data::kWater, 6.0},
                            {data::kWater, 11.2},       {data::kWater, 22.0},
                            {data::kBoneCompact, 22.0}, {data::kAir, 17.0},
                            {data::kWater, 150.0},      {data::kBoneCompact, 500.0},
                            {data::kWater, 1.0e5}};
    constexpr int kN8 = 200000;
    constexpr int kBatches8 = 5;
    long long total_wrong = 0;
    double worst_total_shift = 0;
    for (const Cell8& c : cells8) {
      const Scene<real_t> s = scene_for(c.m);
      reset();
      const int zone = had::gamma_general_zone<real_t>(c.e);
      const had::GammaGeneralRead<real_t> rd =
          had::gamma_general_read<real_t>(*ht8.p9, zone, c.m, c.e);
      const auto xs =
          em::gamma_macroscopic_xs<real_t>(mats[c.m], c.e, &pe, &rt, true, true, true);
      const real_t lam = (zone == 0) ? rd.lambda + xs.photoelectric : rd.lambda;
      const real_t store = had::photon_nuclear_xs<real_t>(htab, had::GammaGeneralProcess::kOff,
                                                          c.m, mats[c.m], c.e);
      // What P26 changes here: the models' total (P21's, with table 9 in zone 2) against the table's.
      const real_t p9m = (zone == 2 && c.e > htab.p9->threshold[c.m]) ? p9_at(c.m, c.e) : 1;
      const double model_total = (zone == 2) ? double(xs.total / p9m)
                                 : (zone == 3) ? double(xs.total + store) : double(xs.total);
      const double shift = double(lam) / model_total - 1.0;
      if (std::fabs(shift) > worst_total_shift) { worst_total_shift = std::fabs(shift); }
      long long wrong_proc = 0, wrong_len = 0, slice = 0, nq = 0, counts[6] = {};
      for (int batch = 0; batch < kBatches8; ++batch) {
        const unsigned int key0 = 0x2600000u + 0x1000000u * static_cast<unsigned>(c.m)
                                  + static_cast<unsigned>(batch * kN8);
        k_gamma<<<blocks(kN8), kT>>>(s, had_t, true, c.e, kN8, key0, d_out);
        if (!get(a, kN8)) { return 1; }
        for (int i = 0; i < kN8; ++i) {
          Philox<real_t> rng(key0 + static_cast<unsigned>(i), 0u, 0u);
          const real_t u1 = rng.uniform();
          const real_t u2 = rng.uniform();
          bool nuc = false, sl = false;
          const em::GammaProcess want =
              had::gamma_general_select<real_t>(rd, zone, lam, xs.photoelectric, u2, true, nuc, sl);
          int want_pid = -1;
          if (nuc) {
            want_pid = static_cast<int>(ProcessId::fPhotoNuclear);
          } else if (want == em::GammaProcess::kCompton) {
            want_pid = static_cast<int>(ProcessId::fCompton);
          } else if (want == em::GammaProcess::kPair) {
            want_pid = static_cast<int>(ProcessId::fGammaConversion);
          } else if (want == em::GammaProcess::kPhotoelectric) {
            want_pid = static_cast<int>(ProcessId::fPhotoelectric);
          } else if (want == em::GammaProcess::kRayleigh) {
            want_pid = static_cast<int>(ProcessId::fRayleigh);
          }
          const int got_pid = a[i].queued ? static_cast<int>(ProcessId::fPhotoNuclear)
                                          : a[i].process;
          if (got_pid != want_pid) { ++wrong_proc; }
          if (!close_rel(a[i].length, double(-log(u1) / lam), 1e-13)) { ++wrong_len; }
          if (sl) { ++slice; }
          nq += a[i].queued;
          counts[nuc ? 5 : static_cast<int>(want)] += 1;
        }
      }
      unsigned long long st[had::kNumEmxStats] = {};
      cudaMemcpy(st, d_stats, sizeof(st), cudaMemcpyDeviceToHost);
      std::printf("   %-6s %9.4g MeV zone %d: total %+.3f%% off the models'; replayed: %lld on the "
                  "wrong process, %lld on the wrong length; compt %lld conv %lld phot %lld Rayl "
                  "%lld nuc %lld; zone-3 slice %lld (counted %llu), edge %llu\n",
                  mat_name(c.m), double(c.e), zone, 100.0 * shift, wrong_proc, wrong_len,
                  counts[1], counts[2], counts[3], counts[4], counts[5], slice,
                  st[had::kEmxZone3Conversion], st[had::kEmxTable9Edge]);
      total_wrong += wrong_proc + wrong_len;
      if (wrong_proc != 0 || wrong_len != 0) {
        fail("%s %.4g MeV: the device's step is not the general process's tables'",
             mat_name(c.m), double(c.e));
      }
      if (static_cast<long long>(st[had::kEmxZone3Conversion]) != slice) {
        fail("%s %.4g MeV: %llu zone-3 hand-offs counted for %lld in the slice", mat_name(c.m),
             double(c.e), st[had::kEmxZone3Conversion], slice);
      }
      const long long want_edge = (zone == 2 && !(store > real_t(0))) ? nq : 0;
      if (static_cast<long long>(st[had::kEmxTable9Edge]) != want_edge) {
        fail("%s %.4g MeV: %llu table-9 edge interactions counted for %lld", mat_name(c.m),
             double(c.e), st[had::kEmxTable9Edge], want_edge);
      }
      if (c.e == real_t(11.2) && c.m == data::kWater && !(nq > 0 && store == 0)) {
        fail("water 11.2 MeV is table 9's edge and queued nothing on the tables");
      }
    }
    std::printf("   the replay can tell the tables from the models: the largest total shift is "
                "%.3f%%\n", 100.0 * worst_total_shift);
    if (worst_total_shift < 3e-3) {
      fail("no cell's table total is 0.3%% off its models' - the replay could not tell them apart");
    }

    // Section 7's first interactions against Geant4's forty million, on the tables.
    struct G4Count { int mat; double e; long long n; std::string process; long long count; };
    std::vector<G4Count> g4;
    {
      const char* env = std::getenv("G4GPU_ORACLE");
      const std::string path =
          std::string((env != nullptr && env[0] != '\0') ? env : "ref/oracle") +
          "/gammagp_counts.csv";
      FILE* f = std::fopen(path.c_str(), "r");
      if (f == nullptr) {
        fail("cannot read %s", path.c_str());
      } else {
        static char line[4096];
        const char* g4mat[data::kNumMaterials] = {"G4_AIR", "G4_WATER", "G4_A-150_TISSUE",
                                                  "G4_BONE_COMPACT_ICRU"};
        while (std::fgets(line, sizeof line, f) != nullptr) {
          char mname[64] = {}, proc[64] = {};
          double e = 0;
          long long n = 0, k = 0;
          if (std::sscanf(line, "%63[^,],%lf,%lld,%63[^,],%lld,", mname, &e, &n, proc, &k) != 5) {
            continue;
          }
          for (int m = 0; m < data::kNumMaterials; ++m) {
            if (std::string(mname) == g4mat[m]) { g4.push_back({m, e, n, proc, k}); }
          }
        }
        std::fclose(f);
      }
    }
    struct Pt { int m; real_t e; };
    const Pt pts[] = {{data::kWater, 1.5},  {data::kBoneCompact, 1.5}, {data::kWater, 11.2},
                      {data::kWater, 20.0}, {data::kWater, 22.0},      {data::kWater, 60.0},
                      {data::kBoneCompact, 20.0}, {data::kBoneCompact, 22.0},
                      {data::kBoneCompact, 60.0}, {data::kWater, 99.9},
                      {data::kBoneCompact, 99.9}, {data::kAir, 17.0}, {data::kAir, 6.0},
                      {data::kA150Tissue, 60.0}};
    const char* procs[5] = {"compt", "conv", "phot", "Rayl", "photonNuclear"};
    double chi2 = 0;
    int dof = 0;
    for (const Pt& pt : pts) {
      const Scene<real_t> s = scene_for(pt.m);
      long long port[5] = {};
      long long n_port = 0;
      for (int batch = 0; batch < kBatches8; ++batch) {
        reset();
        const unsigned int key0 = 0x2800000u + 0x1000000u * static_cast<unsigned>(pt.m)
                                  + static_cast<unsigned>(batch * kN8);
        k_gamma<<<blocks(kN8), kT>>>(s, had_t, true, pt.e, kN8, key0, d_out);
        if (!get(a, kN8)) { return 1; }
        for (int i = 0; i < kN8; ++i) {
          if (a[i].status == static_cast<int>(StepStatus::fGeomBoundary)) { continue; }
          ++n_port;
          if (a[i].queued || a[i].process == static_cast<int>(ProcessId::fPhotoNuclear)) {
            ++port[4];
          } else if (a[i].process == static_cast<int>(ProcessId::fCompton)) {
            ++port[0];
          } else if (a[i].process == static_cast<int>(ProcessId::fGammaConversion)) {
            ++port[1];
          } else if (a[i].process == static_cast<int>(ProcessId::fPhotoelectric)) {
            ++port[2];
          } else if (a[i].process == static_cast<int>(ProcessId::fRayleigh)) {
            ++port[3];
          }
        }
      }
      std::printf("   %-6s %6.2f MeV, tables:", mat_name(pt.m), double(pt.e));
      for (int k = 0; k < 5; ++k) {
        long long n_g4 = -1, k_g4 = -1;
        for (const G4Count& gc : g4) {
          if (gc.mat == pt.m && std::fabs(gc.e - double(pt.e)) < 1e-9 && gc.process == procs[k]) {
            n_g4 = gc.n;
            k_g4 = gc.count;
          }
        }
        if (k_g4 < 0) {
          fail("no Geant4 count for %s at %.2f MeV in %s", procs[k], double(pt.e),
               mat_name(pt.m));
          continue;
        }
        const double p = double(port[k] + k_g4) / double(n_port + n_g4);
        const double se = std::sqrt(std::fmax(p * (1 - p) * (1.0 / n_port + 1.0 / n_g4), 1e-300));
        const double z = (double(port[k]) / n_port - double(k_g4) / n_g4) / se;
        std::printf("  %s %lld/%lld", procs[k], port[k], k_g4);
        if (port[k] + k_g4 >= 20) {
          std::printf(" (z %+.2f)", z);
          chi2 += z * z;
          ++dof;
          if (std::fabs(z) > 3.5) {
            fail("%s %.2f MeV on the tables: %s is %.2f sigma from Geant4's count",
                 mat_name(pt.m), double(pt.e), procs[k], z);
          }
        }
        if (k == 3 && (port[k] != 0 || k_g4 != 0)) {
          fail("%s %.2f MeV: a Rayleigh scatter above 2 m_e on the tables", mat_name(pt.m),
               double(pt.e));
        }
      }
      std::printf("\n");
    }
    std::printf("   on the tables against Geant4's counts: chi2 %.1f for %d binomials\n", chi2, dof);
    (void)total_wrong;
  }

  if (g_fails == 0) {
    std::printf("test_emextra_transport: ALL OK\n");
    return 0;
  }
  std::printf("test_emextra_transport: %d FAILURE(S)\n", g_fails);
  return 1;
}
