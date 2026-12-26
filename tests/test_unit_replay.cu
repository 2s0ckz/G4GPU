// The interaction units as they are linked: 1,000 reactions of each on the card against the same functions on the host.
//
// WHAT IS UNDER TEST IS THE OBJECT, not the physics: how ptxas and nvlink were run on transport_run_int_*.cu. ptxas 12.9 needs hours and
// 21 GB for the largest unit as it stands, and the ways round it have their own faults: compiled in parts, nvlink joined the
// jump tables of int_atrest wrongly, and the unit went on with other branches or never came back. A dose cannot be trusted to show that.
//
// Each reaction is one entry of the engine's queue, run by the unit's own kernel with the random stream the entry's key gives. The host runs
// had::run_inelastic<model>, run_at_rest or run_emextra and fill_result with the same stream; those are held against Geant4, call by call, by
// test_bert_calls, test_bic_calls, test_ftfp_calls. What fill_result left in the slot is compared: the particles in their order, their energies and momenta.
//
// The flat units (binary_flat, lightion_flat) have no host side: their tracks are held against those of the plain kernels, to 1e-9. By default a flat
// path takes its nuclei from the factory, whose streams are its own, and every reaction is another one (docs/RISK.md V319); this test switches that off.
//
//   test_unit_replay.exe [-to file | -from file | -host-to file] [-list] <units>
//
// -fault <flat unit>: a fault on the card in that unit's drain, which must end the program with code 1; the test runs itself so for both.
//
// Bertini's kernel plays 8 rounds of a reaction and puts one that needs more on a list, which `bertini_rounds_drain` plays with all slots (docs/RISK.md V1183): 4 of 10
// pi+ of 1 GeV on aluminium. Such a reaction has written nothing to its slot, and this test took the slot's earlier contents for its answer (V1293). So the unit runs
// twice: with all rounds in the first kernel, whose slots are held against the host, and as the engine runs it, whose tracks must be those of the first to the last bit.
//
// Units: bertini binary ftfp lightion atrest photonuclear leptonuclear binary_flat lightion_flat binary_heavy; none named: all. -to runs the card alone and keeps its
// results, -from compares them without a card, -host-to keeps the host's own, -list prints the first difference of each other event. The last three see no
// card at all: the driver would otherwise open a context on the first one, which may be somebody's desktop.
//
// THE RULE, written when a first run of an older build had shown these counts, and before the run of the units it judges. Card and host never round alike (the card fuses multiply and add), and where a comparison falls the
// other way the reaction is another one from there on. So the measure is what the host does to itself when it rounds otherwise: `kUnits` has the counts of
// this test's own reactions, host against the host built with -Xcompiler /arch:AVX2 -Xcompiler /fp:fast (-host-to there, -from here). A unit passes when
//   1. every entry the host fills is filled, and none has a secondary too many for the list;
//   2. every event has the host's sum of charge and of baryon number, and its energy balance lies in the range of the host's events of that case;
//   3. the card's other events, by digits and by particles, are at most the host's own number and three standard deviations.
// Rule 3 alone could not see a rare fault below that number; for a unit that fails, the clean proof is the unit built once with -fmad=false: int_binary
// had 8 other events of 1,024 with fused arithmetic and none without (docs/RISK.md V1128).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#define G4GPU_DEFINES_LAYOUT  // linked without transport_run.cu (core/layout_tag.cuh)
#define G4GPU_ENGINE_KERNELS_ONLY  // the kernels' declarations, no engine
#include "host/transport_run_impl.cuh"
#include "host/bertini_rounds.cuh"
#include "host/flat_drain.cuh"
#include "host/hadronic_upload.cuh"
#include "host/interaction_pool_build.cuh"
#include "host/level_upload.cuh"
#include "host/neutron_upload.cuh"
#include "physics/hadronic/interaction_apply.cuh"
#include "stop_report.cuh"

using namespace g4gpu;
using real_t = double;
namespace hp = g4gpu::physics::hadronic;
namespace hxs = g4gpu::hadronic::xs;
using Bucket = had::InteractionBucket;
using Entry = had::PendingInteraction<real_t>;
using Filled = hp::HadronicStepResult<real_t, had::kInteractionSecondaryCap>;
using Slot = had::InteractionSlot<real_t>;

namespace g4gpu::had {
template InteractionPoolOwner<double> build_interaction_pool<double>(int, const data::LevelTable&, bool);
template void free_interaction_pool<double>(InteractionPoolOwner<double>&);
}  // namespace g4gpu::had

namespace {

/// What the host does to itself; see THE RULE. `digits`: beyond 1e-9 of the beam's energy; `particles`: another list of particles.
struct Unit { const char* name; int digits, particles; };
const Unit kUnits[] = {{"bertini", 3, 0}, {"binary", 4, 4}, {"ftfp", 877, 116}, {"lightion", 17, 17}, {"atrest", 204, 1}, {"photonuclear", 210, 0}, {"leptonuclear", 160, 0}};

double limit(int n) { return n + 3.0 * std::sqrt(2.0 * std::max(n, 1) * (1.0 - double(n) / (8 * 128))); }

int fails = 0;
const char *to = nullptr, *from = nullptr, *host_to = nullptr, *fault = nullptr;
bool list = false;
void check(bool ok, const char* what) {
  if (!ok) { ++fails; }
  std::printf("  %s  %s\n", ok ? "ok  " : "FAIL", what);
}

struct Case { ParticleType t; int z, a; double e; int target; };  // MeV; for ions MeV per nucleon
using P = ParticleType;
const Case kBertini[] = {{P::kProton, 0, 0, 1500, 1}, {P::kProton, 0, 0, 3000, 82}, {P::kNeutron, 0, 0, 2000, 26}, {P::kNeutron, 0, 0, 5000, 8},
                         {P::kPionMinus, 0, 0, 300, 8}, {P::kPionPlus, 0, 0, 1000, 13}, {P::kPionMinus, 0, 0, 8000, 82}, {P::kKaonPlus, 0, 0, 900, 6}};
const Case kBinary[] = {{P::kProton, 0, 0, 20, 8}, {P::kProton, 0, 0, 160, 8}, {P::kProton, 0, 0, 1000, 82}, {P::kProton, 0, 0, 600, 26},
                        {P::kNeutron, 0, 0, 14, 82}, {P::kNeutron, 0, 0, 100, 6}, {P::kNeutron, 0, 0, 800, 29}, {P::kNeutron, 0, 0, 1400, 13}};
const Case kFtfp[] = {{P::kProton, 0, 0, 5000, 8}, {P::kProton, 0, 0, 30000, 82}, {P::kNeutron, 0, 0, 12000, 26}, {P::kPionMinus, 0, 0, 10000, 82},
                      {P::kPionPlus, 0, 0, 50000, 6}, {P::kKaonMinus, 0, 0, 20000, 13}, {P::kAntiProton, 0, 0, 2000, 29}, {P::kGenericIon, 6, 12, 5000, 8}};
const Case kLightIon[] = {{P::kDeuteron, 1, 2, 50, 8}, {P::kTriton, 1, 3, 200, 6}, {P::kHe3, 2, 3, 100, 26}, {P::kAlpha, 2, 4, 300, 82},
                          {P::kAlpha, 2, 4, 20, 13}, {P::kGenericIon, 6, 12, 290, 8}, {P::kGenericIon, 8, 16, 600, 29}, {P::kGenericIon, 26, 56, 1000, 13}};
const Case kAtRest[] = {{P::kPionMinus, 0, 0, 0, 6}, {P::kPionMinus, 0, 0, 0, 82}, {P::kPionMinus, 0, 0, 0, 26}, {P::kKaonMinus, 0, 0, 0, 8},
                        {P::kKaonMinus, 0, 0, 0, 82}, {P::kMuonMinus, 0, 0, 0, 13}, {P::kMuonMinus, 0, 0, 0, 82}, {P::kAntiProton, 0, 0, 0, 29}};
// Photons below the 3.5 GeV of the string model that the port refuses, on both sides of 150 MeV and 200 MeV where the model changes.
const Case kPhoto[] = {{P::kGamma, 0, 0, 22, 8}, {P::kGamma, 0, 0, 15, 82}, {P::kGamma, 0, 0, 30, 26}, {P::kGamma, 0, 0, 70, 13},
                       {P::kGamma, 0, 0, 170, 29}, {P::kGamma, 0, 0, 400, 82}, {P::kGamma, 0, 0, 1200, 6}, {P::kGamma, 0, 0, 3000, 82}};
const Case kLepto[] = {{P::kElectron, 0, 0, 100, 82}, {P::kElectron, 0, 0, 1000, 8}, {P::kElectron, 0, 0, 3000, 26}, {P::kPositron, 0, 0, 300, 29},
                       {P::kPositron, 0, 0, 2000, 13}, {P::kMuonMinus, 0, 0, 3000, 82}, {P::kMuonPlus, 0, 0, 5000, 29}, {P::kMuonMinus, 0, 0, 8000, 6}};
constexpr int kCases = 8, kEach = 128, kN = kCases * kEach, kSlots = 256;
const int kTargets[] = {1, 6, 8, 13, 26, 29, 82};
constexpr int kNTargets = 7;

/// What the host half needs: the cross sections, the Fermi pool, the channels and a slot per thread.
struct HostSide {
  data::ParticleXsTable<real_t> t[6];
  hxs::PxsDataSet<real_t> p, d, tr, h3, a, n;
  hxs::BggPionTable<real_t> pion;
  had::InelasticTables<real_t> inelastic{};
  std::vector<Slot> slots;
  std::vector<g4gpu::hadronic::ftf::entry::Workspace> ftf;
  g4gpu::hadronic::ftf::LundTables<double> lund{};
  std::vector<bic::imr::ConcreteChannel> channels;
  deex::FermiPoolStorage fermi;
  had::InteractionPool<real_t> pool{};
  data::LevelTable levels{};
  std::vector<data::Material<real_t>> mats;
  host::EmExtraHostTables<real_t> emx;
  had::EmExtraTables<real_t> emx_view{};

  bool build(int n_threads, const data::LevelTable& lt) {
    levels = lt;
    using K = hxs::PxsKind;
    const bool got = hxs::pxs_load<real_t>(K::kParticleInelastic, hxs::proton<real_t>(), host::g4particlexs_subdir("proton"), t[0], p)
        && hxs::pxs_load<real_t>(K::kParticleInelastic, hxs::deuteron<real_t>(), host::g4particlexs_subdir("deuteron"), t[1], d)
        && hxs::pxs_load<real_t>(K::kParticleInelastic, hxs::triton<real_t>(), host::g4particlexs_subdir("triton"), t[2], tr)
        && hxs::pxs_load<real_t>(K::kParticleInelastic, hxs::he3<real_t>(), host::g4particlexs_subdir("He3"), t[3], h3)
        && hxs::pxs_load<real_t>(K::kParticleInelastic, hxs::alpha<real_t>(), host::g4particlexs_subdir("alpha"), t[4], a)
        && hxs::pxs_load<real_t>(K::kNeutronInelastic, hxs::neutron<real_t>(), host::g4particlexs_subdir("neutron"), t[5], n);
    if (!got) { return false; }
    hxs::bgg_build_pion_table<real_t>(false, pion);
    inelastic.particle[0] = &p;
    inelastic.particle[1] = &d;
    inelastic.particle[2] = &tr;
    inelastic.particle[3] = &h3;
    inelastic.particle[4] = &a;
    inelastic.neutron = &n;
    inelastic.bgg_pion = &pion;
    slots.resize(static_cast<std::size_t>(n_threads));
    ftf.resize(static_cast<std::size_t>(n_threads));
    channels.resize(bic::imr::kConcreteChannelCount);
    pool.n_bic_channels = bic::imr::build_concrete_channels(channels.data(), bic::imr::kConcreteChannelCount);
    pool.bic_channels = channels.data();
    deex::build_fermi_pool(fermi, lt);
    pool.fermi = fermi.view();
    pool.slots = slots.data();
    pool.n_slots = n_threads;
    pool.ftf = g4gpu::hadronic::ftf::entry::host_handle(ftf.data(), n_threads, &lund);
    host::build_emextra_host_tables<real_t>(emx, mats.data(), static_cast<int>(mats.size()), false);
    emx_view = emx.view();
    return true;
  }
};

hp::HadProjectile<real_t> projectile(const Entry& q) {
  const bool ion = q.species == P::kGenericIon;
  const int z = ion ? ion_z_of(q.track.ion_za) : 0, a = ion ? ion_a_of(q.track.ion_za) : 0;
  hp::HadProjectile<real_t> o;
  o.pdg = ion ? hp::pdg_nuclear_code(z, a) : pdg_code(q.species);
  o.charge = ion ? static_cast<real_t>(z) : particle_def<real_t>(q.species).charge;
  o.mass = ion ? em::ion_particle_def<real_t>(z, a).mass : particle_def<real_t>(q.species).mass;
  o.kin_energy = q.track.ekin;
  o.baryon_number = had::baryon_number_of(q.species, ion_a_of(q.track.ion_za));
  return o;
}

/// run_interaction_entry's work up to `slot->filled`, on the host. n_secondaries = -1: nothing was filled.
void host_entry(const Scene<real_t>& scene, HostSide& h, const Entry& q, int slot_index, Filled& out) {
  Slot& s = h.slots[static_cast<std::size_t>(slot_index)];
  Philox<real_t> rng = track_rng<real_t>(scene, q.track, RngPurpose::kInteraction);
  hp::HadProjectile<real_t> proj = projectile(q);
  const data::Material<real_t>& mat = h.mats[static_cast<std::size_t>(q.material)];
  const int z = q.species == P::kGenericIon ? ion_z_of(q.track.ion_za) : 0, a = q.species == P::kGenericIon ? ion_a_of(q.track.ion_za) : 0;
  had::InteractionOutcome o;
  const auto run = [&](auto model) {
    o = had::run_inelastic<real_t, decltype(model)::value>(proj, q.species, mat, h.inelastic, q.xs_at_step_start, s, h.pool, slot_index,
                                                           h.levels, h.pool.fermi, z, a, rng);
  };
  using M = had::InelasticModel;
  const auto run_emx = [&](auto bucket) {
    o = had::run_emextra<real_t, decltype(bucket)::value>(proj, q.species, mat, q.material, h.emx_view, q.ekin_pre, s, h.levels, h.pool.fermi, rng, nullptr);
  };
  const bool emx = q.bucket == Bucket::kPhotoNuclear || q.bucket == Bucket::kLeptoNuclear;
  if (emx) { proj.baryon_number = 0; }
  switch (q.bucket) {
    case Bucket::kPhotoNuclear: run_emx(std::integral_constant<Bucket, Bucket::kPhotoNuclear>{}); break;
    case Bucket::kLeptoNuclear: run_emx(std::integral_constant<Bucket, Bucket::kLeptoNuclear>{}); break;
    case Bucket::kFtfp: run(std::integral_constant<M, M::kFtfp>{}); break;
    case Bucket::kBertini: run(std::integral_constant<M, M::kBertini>{}); break;
    case Bucket::kBinary: run(std::integral_constant<M, M::kBinary>{}); break;
    case Bucket::kLightIon: run(std::integral_constant<M, M::kLightIon>{}); break;
    default: {
      had::CompositionScratch<real_t> sc{};
      const hp::MaterialComposition<real_t> mc = had::material_composition_of<real_t>(mat, sc);
      hp::stopping::AtRestResult ar;
      o = had::run_at_rest<real_t>(proj, mc, s, h.pool, slot_index, h.levels, h.pool.fermi, had::NuclearMassMeV(), rng, ar);
    }
  }
  if (o.rejected_by_integral_xs || !o.ran) { out.n_secondaries = -1; return; }
  const Vec3<real_t> dir = q.kind == had::InteractionKind::kAtRest ? Vec3<real_t>{0, 0, 1} : q.track.dir;
  had::fill_result_into<real_t, had::kInteractionSecondaryCap, had::kInteractionSecondaryCap>(
      s.fs, dir, q.track.global_time, q.track.weight, emx ? had::emextra_has_at_rest(q.species) : had::has_at_rest_arm(q.species), s.pdg_mass, s.filled);
  std::memcpy(&out, &s.filled, offsetof(Filled, secondaries) + sizeof(out.secondaries[0]) * static_cast<std::size_t>(std::max(0, s.filled.n_secondaries)));
}

/// 0 the same digits, 1 the same to 1e-9 of `scale`, 2 the same particles with other digits, 3 other particles.
int differ(const Filled& a, const Filled& b, double scale) {
  if (a.n_secondaries != b.n_secondaries) { return 3; }
  if (a.n_secondaries < 0) { return 0; }
  const auto &da = a.momentum_direction, &db = b.momentum_direction;
  double most = std::max({std::fabs(a.energy - b.energy), std::fabs(a.local_energy_deposit - b.local_energy_deposit),
                          scale * (std::fabs(da.x - db.x) + std::fabs(da.y - db.y) + std::fabs(da.z - db.z))});
  if (a.status != b.status) { return 3; }
  for (int i = 0; i < a.n_secondaries; ++i) {
    const auto &x = a.secondaries[i], &y = b.secondaries[i];
    if (x.pdg != y.pdg || x.z != y.z || x.a != y.a) { return 3; }
    const double px = x.momentum(), py = y.momentum();
    most = std::max({most, std::fabs(x.kin_energy - y.kin_energy), std::fabs(px * x.direction.x - py * y.direction.x),
                     std::fabs(px * x.direction.y - py * y.direction.y), std::fabs(px * x.direction.z - py * y.direction.z)});
  }
  if (!(most <= 1e-9 * scale)) { return 2; }  // a NaN too
  return most == 0.0 ? 0 : 1;
}

/// What a particle adds to the sums: its charge and its baryon number, from the quarks in its PDG code.
void add_pdg(int pdg, int& charge, int& baryon, bool& known) {
  const int m = std::abs(pdg), sign = pdg < 0 ? -1 : 1;
  const int q1 = m / 1000 % 10, q2 = m / 100 % 10, q3 = m / 10 % 10;
  const auto third = [](int q) { return q % 2 == 0 ? 2 : -1; };  // u and c +2/3, d, s and b -1/3
  if (m > 1000000000) {
    charge += sign * (m / 10000 % 1000);
    baryon += sign * (m / 10 % 1000);
  } else if (m >= 11 && m <= 16) {
    charge -= m % 2 ? sign : 0;
  } else if (m == 22 || m == 130 || m == 310) {
  } else if (m > 1000 && m < 6000) {
    charge += sign * (third(q1) + third(q2) + third(q3)) / 3;
    baryon += sign;
  } else if (m > 100 && m < 600) {
    charge += sign * (q2 % 2 == 0 ? third(q2) - third(q3) : third(q3) - third(q2)) / 3;
  } else {
    known = false;
  }
}

struct Sums { int charge = 0, baryon = 0; double energy = 0; bool known = true; };
Sums sums_of(const Filled& f, const hp::HadProjectile<real_t>& p) {
  Sums s;
  s.energy = f.local_energy_deposit;
  if (f.status != hp::TrackStatusChange::kStopAndKill) {
    add_pdg(p.pdg, s.charge, s.baryon, s.known);
    s.energy += f.energy + p.mass;
  }
  for (int i = 0; i < f.n_secondaries; ++i) {
    const auto& x = f.secondaries[i];
    if (x.pdg == 11) { s.energy += x.kin_energy; continue; }  // internal conversion takes it from the shell, which no sum here has
    // The de-excitation names a nucleus by its Z and A alone.
    if (x.a > 0) { s.charge += x.z; s.baryon += x.a; } else { add_pdg(x.pdg, s.charge, s.baryon, s.known); }
    s.energy += x.total_energy();
  }
  return s;
}

template <typename F>
void parallel(int n, int n_threads, F f) {
  std::atomic<int> next{0};
  std::vector<std::thread> th;
  for (int t = 0; t < n_threads; ++t) {
    th.emplace_back([&, t] { for (int i; (i = next++) < n;) { f(i, t); } });
  }
  for (auto& x : th) { x.join(); }
}

double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Track { int event, species, za; unsigned key; double ekin, dx, dy, dz; };
bool operator<(const Track& a, const Track& b) {
  return a.event != b.event ? a.event < b.event : a.key != b.key ? a.key < b.key : a.ekin < b.ekin;
}

// Ones into every byte of the card's stack, before each launch. A flag that the unit reads and never wrote is then true, where it was what the last kernel happened to leave: nvcc 12.9
// left out the first zeros of a refusal, and two units passed here because the stack held zeros (docs/RISK.md V1292). A million threads, so that every thread the card can hold has its turn.
__global__ void poison_stack(int at, int* sink) {
  volatile unsigned a[4096];  // more than any unit's frame
  for (int i = 0; i < 4096; ++i) { a[i] = ~0u; }
  if (a[at] == 0) { *sink = 1; }
}
void poison(int* sink) {
  poison_stack<<<4096, 256>>>(7, sink);
  G4GPU_CUDA_CHECK(cudaDeviceSynchronize());
}

struct Card {
  Scene<real_t> scene{};
  had::HadronicWiring<real_t> wiring{};
  had::InteractionPoolOwner<real_t> pool;
  TrackBuffer<real_t> out{};
  int* idx = nullptr;
  Entry* items = nullptr;

  void clear() {
    G4GPU_CUDA_CHECK(cudaMemset(out.count, 0, sizeof(int)));
    G4GPU_CUDA_CHECK(cudaMemset(out.overflow, 0, sizeof(int)));
  }
  std::vector<Track> tracks() {
    int n = 0, over = 0;
    G4GPU_CUDA_CHECK(cudaMemcpy(&n, out.count, sizeof n, cudaMemcpyDeviceToHost));
    G4GPU_CUDA_CHECK(cudaMemcpy(&over, out.overflow, sizeof over, cudaMemcpyDeviceToHost));
    if (over != 0) { std::printf("FAIL: the track buffer overflowed\n"); std::exit(1); }
    std::vector<Track> v(static_cast<std::size_t>(n));
    std::vector<int> i(v.size());
    std::vector<unsigned> u(v.size());
    std::vector<unsigned short> s(v.size());
    std::vector<double> d(v.size());
    const auto get = [&](auto* from, auto& buf, auto set) {
      if (n == 0) { return; }
      G4GPU_CUDA_CHECK(cudaMemcpy(buf.data(), from, sizeof(buf[0]) * buf.size(), cudaMemcpyDeviceToHost));
      for (std::size_t k = 0; k < v.size(); ++k) { set(v[k], buf[k]); }
    };
    get(out.event, i, [](Track& t, int x) { t.event = x; });
    get(out.species, i, [](Track& t, int x) { t.species = x; });
    get(out.ion_za, s, [](Track& t, unsigned short x) { t.za = x; });
    get(out.rng_key, u, [](Track& t, unsigned x) { t.key = x; });
    get(out.ekin, d, [](Track& t, double x) { t.ekin = x; });
    get(out.dx, d, [](Track& t, double x) { t.dx = x; });
    get(out.dy, d, [](Track& t, double x) { t.dy = x; });
    get(out.dz, d, [](Track& t, double x) { t.dz = x; });
    std::sort(v.begin(), v.end());
    return v;
  }
  /// How many rounds Bertini's kernel plays itself.
  void bertini_first(int n) {
    G4GPU_CUDA_CHECK(cudaMemcpy(reinterpret_cast<char*>(const_cast<had::InteractionPool<real_t>*>(pool.d_pool)) + offsetof(had::InteractionPool<real_t>, bertini_first), &n, sizeof n, cudaMemcpyHostToDevice));
  }
  /// What waits on Bertini's list.
  int bertini_left() {
    had::InteractionPool<real_t> view;
    int n = 0;
    G4GPU_CUDA_CHECK(cudaMemcpy(&view, pool.d_pool, sizeof view, cudaMemcpyDeviceToHost));
    G4GPU_CUDA_CHECK(cudaMemcpy(&n, view.bertini_n_left, sizeof n, cudaMemcpyDeviceToHost));
    return n;
  }
  /// The drains of the photons and leptons take what their queue holds, thread i the entry i: here `kSlots` entries from `base` on.
  template <Bucket kB>
  void launch_emx(int base) {
    int n = kSlots;
    poison(idx + kN);
    G4GPU_CUDA_CHECK(cudaMemcpy(idx + kN, &n, sizeof n, cudaMemcpyHostToDevice));
    host::run_emextra_drain<real_t, kB><<<kSlots / 32, 32>>>(scene, items + base, idx + kN, kSlots, out, kN, nullptr, nullptr, wiring, pool.d_pool,
                                                             vis::TrajectoryBuffer{}, nullptr, SecondaryArena{}, EmitterBooks{}, StepTap<double>{});
    G4GPU_CUDA_CHECK(cudaDeviceSynchronize());
  }
  template <Bucket kB>
  void launch(const int* index, int n, int base, int width) {
    poison(idx + kN);
    host::run_interaction<real_t, kB><<<width / 32 + (width % 32 != 0), 32>>>(
        scene, items, index, n, base, out, kN, nullptr, nullptr, wiring, pool.d_pool, vis::TrajectoryBuffer{}, nullptr,
        SecondaryArena{}, EmitterBooks{}, StepTap<double>{});
    G4GPU_CUDA_CHECK(cudaDeviceSynchronize());
  }
};

char g_msg[300];

/// Where two events part: the first secondary that is another one.
void print_first(const Filled& a, const Filled& b, int event, double scale) {
  std::printf("      event %4d: %d and %d particles, local deposit %.9g %.9g", event, a.n_secondaries, b.n_secondaries, a.local_energy_deposit, b.local_energy_deposit);
  for (int i = 0; i < std::max(a.n_secondaries, b.n_secondaries); ++i) {
    const auto &x = a.secondaries[i], &y = b.secondaries[i];
    if (i < a.n_secondaries && i < b.n_secondaries && x.pdg == y.pdg && x.z == y.z && x.a == y.a && std::fabs(x.kin_energy - y.kin_energy) <= 1e-9 * scale
        && std::fabs(x.direction.x - y.direction.x) + std::fabs(x.direction.y - y.direction.y) + std::fabs(x.direction.z - y.direction.z) < 1e-7) { continue; }
    std::printf("; at %d: %d (%d,%d) %.12g [%.9f %.9f %.9f] and %d (%d,%d) %.12g [%.9f %.9f %.9f]", i, x.pdg, x.z, x.a, x.kin_energy, x.direction.x, x.direction.y,
                x.direction.z, y.pdg, y.z, y.a, y.kin_energy, y.direction.x, y.direction.y, y.direction.z);
    break;
  }
  std::printf("\n");
}

/// One plain unit: its kernel, `kSlots` entries at a time, one a thread, so that each slot still holds its result.
template <Bucket kB>
void replay(const char* name, Card& c, HostSide& h, const std::vector<Entry>& q, const Case* cases, int n_threads) {
  cudaFuncAttributes attr{};
  const auto file = [&](const char* where, const char* mode, std::vector<Filled>& v) {
    FILE* f = std::fopen((std::string(where) + "." + name).c_str(), mode);
    const bool ok = f != nullptr && (mode[0] == 'w' ? std::fwrite(v.data(), sizeof v[0], v.size(), f) : std::fread(v.data(), sizeof v[0], v.size(), f)) == v.size();
    if (f != nullptr) { std::fclose(f); }
    if (!ok) { std::printf("FAIL: %s.%s\n", where, name); std::exit(1); }
  };
  if (host_to != nullptr) {
    std::vector<Filled> own(kN);
    parallel(kN, n_threads, [&](int i, int t) { host_entry(c.scene, h, q[static_cast<std::size_t>(i)], t, own[static_cast<std::size_t>(i)]); });
    file(host_to, "wb", own);
    return;
  }
  if (from == nullptr) {
    if constexpr (kB == Bucket::kPhotoNuclear || kB == Bucket::kLeptoNuclear) {
      G4GPU_CUDA_CHECK(cudaFuncGetAttributes(&attr, host::run_emextra_drain<real_t, kB, StepTap<double>>));
    } else {
      G4GPU_CUDA_CHECK(cudaFuncGetAttributes(&attr, host::run_interaction<real_t, kB, StepTap<double>>));
    }
  }
  std::vector<Filled> card(kN), here(kN);
  char* first = static_cast<char*>(c.pool.slots) + offsetof(Slot, filled);
  if (kB == Bucket::kBertini && from == nullptr) { c.bertini_first(physics::hadronic::bert::kRounds); }
  double t0 = seconds();
  for (int base = 0; from == nullptr && base < kN; base += kSlots) {
    // -1 in every byte of the count, so that an entry that fills nothing is seen to.
    G4GPU_CUDA_CHECK(cudaMemset2D(first + offsetof(Filled, n_secondaries), sizeof(Slot), 0xff, sizeof(int), kSlots));
    c.clear();
    if constexpr (kB == Bucket::kPhotoNuclear || kB == Bucket::kLeptoNuclear) {
      c.launch_emx<kB>(base);
    } else {
      c.launch<kB>(c.idx, kSlots, base, kSlots);
    }
    G4GPU_CUDA_CHECK(cudaMemcpy2D(&card[static_cast<std::size_t>(base)], sizeof(Filled), first, sizeof(Slot), sizeof(Filled), kSlots,
                                  cudaMemcpyDeviceToHost));
  }
  const double t_card = seconds() - t0;
  if (const int left = from == nullptr ? c.bertini_left() : 0) {
    std::snprintf(g_msg, sizeof g_msg, "%s: %d reactions are left on the list of Bertini's rounds, and what their slots hold is another reaction's", name, left);
    check(false, g_msg);
  }
  if (to != nullptr) { file(to, "wb", card); std::printf("%s: %.1f s, kept\n", name, t_card); return; }
  if (from != nullptr) { file(from, "rb", card); }
  t0 = seconds();
  std::vector<int> d(kN);
  std::vector<double> balance(kN), here_balance(kN);
  std::vector<char> broken(kN, 0);
  std::vector<double> scale(kN);
  parallel(kN, n_threads, [&](int i, int t) {
    const hp::HadProjectile<real_t> p = projectile(q[static_cast<std::size_t>(i)]);
    scale[i] = p.kin_energy + (p.mass > 0 ? p.mass : 0);
    host_entry(c.scene, h, q[i], t, here[i]);
    d[i] = differ(here[i], card[i], scale[i]);
    if (here[i].n_secondaries < 0 || card[i].n_secondaries < 0) { broken[i] = (here[i].n_secondaries < 0) != (card[i].n_secondaries < 0); return; }
    const Sums a = sums_of(here[i], p), b = sums_of(card[i], p);
    int zp = 0, ap = 0;
    bool known = a.known && b.known;
    add_pdg(p.pdg, zp, ap, known);
    broken[i] = a.charge != b.charge || a.baryon != b.baryon || !known || card[i].secondary_overflow > 0;
    const double before = p.kin_energy + p.mass + deex::nuclear_mass(a.baryon - ap, a.charge - zp);
    here_balance[i] = a.energy - before;
    balance[i] = b.energy - before;
  });
  std::printf("%s: %d reactions; frame %zu B, %d registers; card %.1f s, host %.1f s\n", name, kN, attr.localSizeBytes, attr.numRegs, t_card,
              seconds() - t0);
  for (int i = 0; list && i < kN; ++i) { if (d[i] >= 2) { print_first(here[i], card[i], i, scale[i]); } }
  int digits = 0, particles = 0, filled = 0, lost = 0, off = 0;
  for (int k = 0; k < kCases; ++k) {
    int e = 0, near = 0, dg = 0, pt = 0, f = 0;
    long sec = 0;
    double lo = 1e300, hi = -1e300;
    for (int i = k * kEach; i < (k + 1) * kEach; ++i) {
      if (here[i].n_secondaries >= 0) { lo = std::min(lo, here_balance[i]); hi = std::max(hi, here_balance[i]); }
    }
    int bad = 0;
    for (int i = k * kEach; i < (k + 1) * kEach; ++i) {
      e += d[i] == 0; near += d[i] == 1; dg += d[i] >= 2; pt += d[i] == 3; f += here[i].n_secondaries >= 0; lost += broken[i];
      sec += std::max(0, here[i].n_secondaries);
      const double w = 0.1 * (hi - lo) + 1e-6 * scale[i];  // the ends of 128 events are not the ends of all
      const bool out = card[i].n_secondaries >= 0 && !broken[i] && !(balance[i] >= lo - w && balance[i] <= hi + w);
      bad += out;
      if (list && (broken[i] || out)) { std::printf("      event %4d: SUMS charge, baryon number or balance %.9g, host %.9g\n", i, balance[i], here_balance[i]); }
    }
    off += bad;
    std::printf("    %11d %8.0f MeV on Z=%2d: %3d ran, %6ld particles; same digits %3d, to 1e-9 %3d, other digits %3d, other particles %3d; balance %.3g to %.3g MeV, outside %d\n",
                cases[k].t == P::kGenericIon ? hp::pdg_nuclear_code(cases[k].z, cases[k].a) : pdg_code(cases[k].t), cases[k].e, cases[k].target, f, sec, e, near, dg - pt,
                pt, lo, hi, bad);
    digits += dg; particles += pt; filled += f;
  }
  // Both counts scatter, the host's own and the card's, each as a binomial of the same probability.
  const Unit& u = *std::find_if(std::begin(kUnits), std::end(kUnits), [&](const Unit& x) { return std::strcmp(x.name, name) == 0; });
  char msg[300];
  std::snprintf(msg, sizeof msg, "%s: %d of %d reactions ran", name, filled, kN);
  check(filled > kN / 2, msg);
  std::snprintf(msg, sizeof msg, "%s: %d with another charge or baryon number, lost or too long; %d with an energy balance outside the host's", name, lost, off);
  check(lost == 0 && off == 0, msg);
  std::snprintf(msg, sizeof msg, "%s: %d other events by digits (the host itself %d, limit %.0f), %d by particles (%d, %.0f)", name, digits, u.digits, limit(u.digits), particles,
                u.particles, limit(u.particles));
  check(digits <= limit(u.digits) && particles <= limit(u.particles), msg);
  std::fflush(stdout);
}

/// Two sets of tracks, event by event: a track more in one of them must not shift all that follow. How many events are other ones, and how many differ in last digits.
std::pair<int, int> compare(const std::vector<Track>& p, const std::vector<Track>& q) {
  std::vector<std::vector<Track>> a(kN), b(kN);
  for (const Track& x : p) { a[static_cast<std::size_t>(x.event)].push_back(x); }
  for (const Track& x : q) { b[static_cast<std::size_t>(x.event)].push_back(x); }
  int other = 0, rounded = 0;
  for (int e = 0; e < kN; ++e) {
    bool same = a[e].size() == b[e].size(), exact = same;
    for (std::size_t k = 0; same && k < a[e].size(); ++k) {
      const Track &x = a[e][k], &y = b[e][k];
      same = x.species == y.species && x.za == y.za && x.key == y.key && std::fabs(x.ekin - y.ekin) <= 1e-9 * (1 + x.ekin)
             && std::fabs(x.dx - y.dx) + std::fabs(x.dy - y.dy) + std::fabs(x.dz - y.dz) <= 1e-6;
      exact = exact && x.ekin == y.ekin && x.dx == y.dx && x.dy == y.dy && x.dz == y.dz;
    }
    other += !same;
    rounded += same && !exact;
  }
  return {other, rounded};
}

/// Bertini as the engine runs it, 8 rounds and then the list, against all rounds in the first kernel, which `replay` has held against the host.
void replay_list(Card& c) {
  std::vector<Track> of[2];
  host::BertiniRoundsStats st;
  int listed = 0;
  for (int pass = 0; pass < 2; ++pass) {
    c.bertini_first(pass == 0 ? physics::hadronic::bert::kRounds : 8);
    c.clear();
    c.launch<Bucket::kBertini>(c.idx, kN, 0, kSlots);
    if (pass == 1) {
      poison(c.idx + kN);
      listed = host::bertini_rounds_drain(c.scene, c.items, c.out, kN, nullptr, nullptr, c.wiring, c.pool.d_pool, kSlots, vis::TrajectoryBuffer{}, nullptr,
                                          SecondaryArena{}, EmitterBooks{}, StepTap<double>{}, st);
      G4GPU_CUDA_CHECK(cudaDeviceSynchronize());
    }
    of[pass] = c.tracks();
  }
  const auto [other, rounded] = compare(of[0], of[1]);
  std::snprintf(g_msg, sizeof g_msg, "bertini's list: %d of %d reactions on it, last round %d; %zu tracks, one thread's %zu; %d other events, %d differ in last digits", listed, kN,
                st.last_round, of[1].size(), of[0].size(), other, rounded);
  check(listed > 50 && c.bertini_left() == 0 && other == 0 && rounded == 0, g_msg);
  std::fflush(stdout);
}

/// One flat unit against the plain one: the same entries, all at once.
template <Bucket kB>
void replay_flat(const char* name, Card& c) {
  constexpr bool ion = kB == Bucket::kLightIon;
  c.clear();
  c.launch<kB>(c.idx, kN, 0, kSlots);
  const std::vector<Track> plain = c.tracks();
  host::FlatPool fp = ion ? host::flat_ion_pool_build(512, 48, kN) : host::flat_binary_pool_build(1024, 48, kN);
  if (!fp.ok()) { check(false, "the flat pool could not be built"); return; }
  c.clear();
  host::FlatStats st;
  if (fault != nullptr) {
    // The queue's address is made one that no memory has. The drain asks the card for its counts in every round, and has to see that no answer came.
    c.items = reinterpret_cast<Entry*>(static_cast<std::uintptr_t>(0x1000));
    std::thread([] {
      std::this_thread::sleep_for(std::chrono::seconds(30));
      std::printf("FAIL: 30 s after a fault on the card the drain is still running\n");
      std::fflush(stdout);
      std::_Exit(7);
    }).detach();
  }
  poison(c.idx + kN);
  const double t0 = seconds();
  const auto drain = ion ? host::flat_ion_drain : host::flat_binary_drain;
  const int back = drain(fp, c.scene, c.items, c.idx, kN, 0, c.out, kN, nullptr, nullptr, c.wiring, c.pool.d_pool, kSlots, vis::TrajectoryBuffer{},
                         nullptr, SecondaryArena{}, EmitterBooks{}, StepTap<double>{}, st);
  G4GPU_CUDA_CHECK(cudaDeviceSynchronize());
  const double t = seconds() - t0;
  if (back > 0) { c.launch<kB>(static_cast<const int*>(fp.strag), back, 0, std::min(back, kSlots)); }
  const std::vector<Track> flat = c.tracks();
  ion ? host::flat_ion_pool_free(fp) : host::flat_binary_pool_free(fp);
  const auto [other, rounded] = compare(plain, flat);
  char msg[300];
  std::snprintf(msg, sizeof msg, "%s: %d reactions, %d handed back, %.1f s; %zu tracks, the plain kernel's %zu; %d other events, %d differ in last digits",
                name, kN, back, t, flat.size(), plain.size(), other, rounded);
  check(back < kN / 2 && other <= limit(0), msg);
  std::fflush(stdout);
}

/// The unit for heavy targets (docs/RISK.md V1025). The same 2,500 reactions in one round, again, in rounds of 100 and of 850, in the other order, with the
/// halves of the round exchanged, on 300 lanes, and each beside a stranger, some of which the unit hands on: every track the same to the last bit. A choice of
/// the width or a neighbour that reached an answer would let the schedule into the dose. Other keys must give other events, or the comparison is blind.
template <typename Make>
void replay_heavy(Card& c, const Make& make) {
  constexpr int kMain = 2500;
  const struct { const char* name; Case k; bool all; } groups[] = {{"p 1 GeV on lead", {P::kProton, 0, 0, 1000, 82}, true}, {"n 150 MeV on lead", {P::kNeutron, 0, 0, 150, 82}, true},
                                                                  {"pi- 300 MeV on lead", {P::kPionMinus, 0, 0, 300, 82}, true}, {"p 600 MeV on copper", {P::kProton, 0, 0, 600, 29}, false}};
  const Case strangers[] = {{P::kNeutron, 0, 0, 20, 82}, {P::kProton, 0, 0, 1400, 82}, {P::kNeutron, 0, 0, 800, 26}, {P::kPionPlus, 0, 0, 100, 82}, {P::kNeutron, 0, 0, 60, 82}};
  Entry* items = nullptr;
  int* idx = nullptr;
  G4GPU_CUDA_CHECK(cudaMalloc(&items, sizeof(Entry) * 2 * kMain));
  G4GPU_CUDA_CHECK(cudaMalloc(&idx, sizeof(int) * 2 * kMain));
  host::FlatPool wide = host::flat_heavy_pool_build(1024, 1024, 2 * kMain), narrow = host::flat_heavy_pool_build(300, 1024, 2 * kMain);
  if (!wide.ok() || !narrow.ok()) { check(false, "the pools for heavy targets could not be built"); return; }

  struct Answer { std::vector<std::vector<Track>> of; std::vector<char> back; };
  const auto run = [&](const std::vector<Entry>& q, const std::vector<int>& order, int width, host::FlatPool& fp) {
    G4GPU_CUDA_CHECK(cudaMemcpy(items, q.data(), sizeof(Entry) * q.size(), cudaMemcpyHostToDevice));
    G4GPU_CUDA_CHECK(cudaMemcpy(idx, order.data(), sizeof(int) * order.size(), cudaMemcpyHostToDevice));
    c.clear();
    Answer a;
    a.of.resize(q.size());
    a.back.assign(q.size(), 0);
    host::FlatStats st;
    const int n = static_cast<int>(order.size());
    for (int base = 0; base < n; base += width) {
      const int back = host::flat_heavy_drain(fp, c.scene, items, idx, std::min(width, n - base), base, c.out, 2 * kMain, nullptr, nullptr, c.wiring, c.pool.d_pool, kSlots,
                                              vis::TrajectoryBuffer{}, nullptr, SecondaryArena{}, EmitterBooks{}, StepTap<double>{}, st);
      std::vector<int> list(static_cast<std::size_t>(back));
      if (back > 0) { G4GPU_CUDA_CHECK(cudaMemcpy(list.data(), fp.strag, sizeof(int) * list.size(), cudaMemcpyDeviceToHost)); }
      for (int i : list) { a.back[static_cast<std::size_t>(i)] = 1; }
    }
    G4GPU_CUDA_CHECK(cudaDeviceSynchronize());
    for (const Track& t : c.tracks()) { a.of[static_cast<std::size_t>(t.event)].push_back(t); }
    return a;
  };
  const auto unlike = [&](const Answer& a, const Answer& b, bool exact) {
    int n = 0;
    for (std::size_t e = 0; e < kMain; ++e) {
      if (!exact && (a.back[e] || b.back[e])) { continue; }
      bool same = a.back[e] == b.back[e] && a.of[e].size() == b.of[e].size();
      for (std::size_t k = 0; same && k < a.of[e].size(); ++k) {
        const Track &x = a.of[e][k], &y = b.of[e][k];
        same = x.species == y.species && x.za == y.za && x.key == y.key
               && (exact ? x.ekin == y.ekin && x.dx == y.dx && x.dy == y.dy && x.dz == y.dz
                         : std::fabs(x.ekin - y.ekin) <= 1e-9 * (1 + x.ekin) && std::fabs(x.dx - y.dx) + std::fabs(x.dy - y.dy) + std::fabs(x.dz - y.dz) <= 1e-6);
      }
      n += !same;
    }
    return n;
  };
  for (const auto& g : groups) {
    std::vector<Entry> q(kMain), key(kMain), both(2 * kMain);
    std::vector<int> up(kMain), down(kMain), halves(kMain), pairs(2 * kMain);
    for (int i = 0; i < kMain; ++i) {
      const std::size_t s = static_cast<std::size_t>(i);
      q[s] = both[s] = make(g.k, i, 40000u);
      key[s] = make(g.k, i, 90000u);
      both[s + kMain] = make(strangers[i % 5], i + kMain, 60000u);
      up[s] = i;
      down[s] = kMain - 1 - i;
      halves[s] = (i + kMain / 2) % kMain;
      pairs[2 * s] = i;
      pairs[2 * s + 1] = i + kMain;
    }
    const Answer one = run(q, up, kMain, wide);
    int back = 0, ran = 0;
    for (std::size_t e = 0; e < kMain; ++e) { back += one.back[e]; ran += !one.back[e] && !one.of[e].empty(); }
    char msg[400];
    std::snprintf(msg, sizeof msg, "binary_heavy, %s: %d of %d reactions made tracks, %d handed on", g.name, ran, kMain, back);
    // Copper has a nucleus of 63 nucleons, which is the flat unit's own.
    check(g.all ? back == 0 && ran > kMain / 2 : back > 0 && back < kMain && ran > kMain / 5, msg);
    const Answer again = run(q, up, kMain, wide), r100 = run(q, up, 100, wide), r850 = run(q, up, 850, wide), other = run(q, down, kMain, wide),
                 half = run(q, halves, kMain, wide), few = run(q, up, kMain, narrow), beside = run(both, pairs, 2 * kMain, wide);
    int gone = 0;
    for (std::size_t e = kMain; e < 2 * kMain; ++e) { gone += beside.back[e]; }
    const int n[] = {unlike(one, again, true), unlike(one, r100, true), unlike(one, r850, true), unlike(one, other, true), unlike(one, half, true), unlike(one, few, true), unlike(one, beside, true)};
    std::snprintf(msg, sizeof msg, "binary_heavy, %s: events that are not the same to the last bit: again %d, rounds of 100 %d, of 850 %d, the other order %d, halves exchanged %d, "
                  "300 lanes %d, beside strangers %d (%d of those handed on)", g.name, n[0], n[1], n[2], n[3], n[4], n[5], n[6], gone);
    check(std::all_of(std::begin(n), std::end(n), [](int x) { return x == 0; }) && gone > 0 && gone < kMain, msg);
    const int blind = unlike(one, run(key, up, kMain, wide), true);
    std::snprintf(msg, sizeof msg, "binary_heavy, %s: with other keys %d events are others", g.name, blind);
    check(blind > (kMain - back) / 2, msg);

    // Against the plain kernel, which rounds otherwise: a long cascade in some ten thousand goes another way from there (V1025).
    G4GPU_CUDA_CHECK(cudaMemcpy(items, q.data(), sizeof(Entry) * q.size(), cudaMemcpyHostToDevice));
    G4GPU_CUDA_CHECK(cudaMemcpy(idx, up.data(), sizeof(int) * up.size(), cudaMemcpyHostToDevice));
    c.clear();
    std::swap(c.items, items);
    c.launch<Bucket::kBinary>(idx, kMain, 0, kSlots);
    std::swap(c.items, items);
    Answer plain;
    plain.of.resize(kMain);
    plain.back.assign(kMain, 0);
    for (const Track& t : c.tracks()) { plain.of[static_cast<std::size_t>(t.event)].push_back(t); }
    const int parted = unlike(one, plain, false);
    std::snprintf(msg, sizeof msg, "binary_heavy, %s: %d other events than the plain kernel's, %d differ in some digit", g.name, parted, unlike(one, plain, true) - back);
    check(parted <= limit(0), msg);
    std::fflush(stdout);
  }
  host::flat_heavy_pool_free(wide);
  host::flat_heavy_pool_free(narrow);
  cudaFree(items);
  cudaFree(idx);
}

/// This program again, with a fault on the card in the middle of a flat unit's drain: it must end by itself, with the error.
void fault_ends(const char* self, const char* unit) {
  const int rc = std::system(("\"\"" + std::string(self) + "\" -fault " + unit + "\"").c_str());
  std::printf("a fault in the drain of %s ends the program with code %d\n", unit, rc);
  check(rc == 1, "the code is not 1");
}

}  // namespace

/// `copy_to_all`: every place has the image and nothing beside them is touched; and the slots and workspaces it fills are all the first one. Before any launch,
/// for a reaction writes into its slot.
void copies_are_one_image(const had::InteractionPoolOwner<real_t>& pool) {
  int wrong = 0;
  for (const int n : {1, 2, 3, 5, 64, 767}) {
    constexpr std::size_t kBytes = 1001;
    std::vector<unsigned char> image(kBytes), back(kBytes * static_cast<std::size_t>(n) + 2 * kBytes);
    for (std::size_t i = 0; i < kBytes; ++i) { image[i] = static_cast<unsigned char>(1 + (i * 37) % 251); }
    char* d = nullptr;
    G4GPU_CUDA_CHECK(cudaMalloc(&d, back.size()));
    G4GPU_CUDA_CHECK(cudaMemset(d, 0, back.size()));
    G4GPU_CUDA_CHECK(copy_to_all(d + kBytes, image.data(), kBytes, n));
    G4GPU_CUDA_CHECK(cudaMemcpy(back.data(), d, back.size(), cudaMemcpyDeviceToHost));
    cudaFree(d);
    for (std::size_t i = 0; i < back.size(); ++i) {
      const bool beside = i < kBytes || i >= back.size() - kBytes;
      if (back[i] != (beside ? 0 : image[i % kBytes])) { ++wrong; break; }
    }
  }
  const auto same = [&](const void* at, std::size_t bytes, int n) {
    std::vector<char> first(bytes), one(bytes);
    G4GPU_CUDA_CHECK(cudaMemcpy(first.data(), at, bytes, cudaMemcpyDeviceToHost));
    for (int i = 1; i < n; ++i) {
      G4GPU_CUDA_CHECK(cudaMemcpy(one.data(), static_cast<const char*>(at) + bytes * static_cast<std::size_t>(i), bytes, cudaMemcpyDeviceToHost));
      wrong += std::memcmp(first.data(), one.data(), bytes) != 0;
    }
  };
  same(pool.slots, pool.slot_bytes, pool.n_slots);
  same(static_cast<const g4gpu::hadronic::ftf::entry::Owner<g4gpu::hadronic::ftf::entry::Workspace>*>(pool.ftf_owner)->slots, pool.ftf_workspace_bytes, pool.n_ftf_slots);
  std::printf("  %-4s one image in every place: %d slots, %d FTFP workspaces\n", wrong == 0 ? "ok" : "FAIL", pool.n_slots, pool.n_ftf_slots);
  fails += wrong != 0;
}

int main(int argc, char** argv) {
  report_stops();
  std::setvbuf(stdout, nullptr, _IOLBF, 4096);
  int first_unit = 1;
  for (int i = 1; i < argc && argv[i][0] == '-'; first_unit = ++i) {
    if (std::strcmp(argv[i], "-list") == 0) { list = true; continue; }
    (std::strcmp(argv[i], "-to") == 0 ? to : std::strcmp(argv[i], "-from") == 0 ? from : std::strcmp(argv[i], "-fault") == 0 ? fault : host_to) = argv[i + 1];
    ++i;
  }
  const auto wanted = [&](const char* n) {
    if (fault != nullptr) { return std::strcmp(fault, n) == 0; }
    if (first_unit >= argc) { return true; }
    for (int i = first_unit; i < argc; ++i) { if (std::strcmp(argv[i], n) == 0) { return true; } }
    return false;
  };
  const bool card = from == nullptr && host_to == nullptr;
  // First, before this process has a context of its own on the card.
  for (const char* u : {"binary_flat", "lightion_flat"}) {
    if (card && to == nullptr && fault == nullptr && wanted(u)) { fault_ends(argv[0], u); }
  }
  // Before the first call of CUDA. The flat paths take their nuclei from the factory and its own streams; without it they draw what the plain kernels draw.
  if (!card) { _putenv_s("CUDA_VISIBLE_DEVICES", "-1"); }
  _putenv_s("G4GPU_FLAT_FACTORY", "0");
  const int n_threads = 6;
  static data::LevelTableStorage lts;
  host::LevelTableOwner levels;
  if (card) {
    levels = host::upload_level_data(lts, false);
  } else {
    data::read_all_level_data(lts, host::g4photon_evaporation_dir(), data::kLevelZMax, [](int z, int a) { return deex::shell_correction(a, z); },
                              [](int z, int a) { return deex::level_manager_level_density(z, a); });
  }
  static HostSide h;
  for (int z : kTargets) {
    data::Material<real_t> m{};
    m.n_elements = 1;
    m.z[0] = z;
    m.n_atoms[0] = 1.0e19;  // atoms/mm3: one element, any positive number
    h.mats.push_back(m);
  }
  if (!h.build(n_threads, lts.view())) { std::printf("FAIL: G4PARTICLEXS4.0 is incomplete\n"); return 1; }

  Card c;
  if (card) {
    auto inel = host::upload_inelastic_tables<real_t>(false);
    auto neut = host::upload_neutron_tables<real_t>(h.mats.data(), kNTargets, false);
    c.wiring.level_data = levels.view;
    c.wiring.inelastic = inel.view;
    c.wiring.neutron = neut.sub;
    c.wiring.emextra = host::upload_emextra_tables<real_t>(h.mats.data(), kNTargets, false, nullptr).view;
    data::Material<real_t>* d_mats = nullptr;
    G4GPU_CUDA_CHECK(cudaMalloc(&d_mats, sizeof(d_mats[0]) * kNTargets));
    G4GPU_CUDA_CHECK(cudaMemcpy(d_mats, h.mats.data(), sizeof(d_mats[0]) * kNTargets, cudaMemcpyHostToDevice));
    c.scene.materials = d_mats;
    c.pool = had::build_interaction_pool<real_t>(kSlots, lts.view(), false);
    copies_are_one_image(c.pool);
    G4GPU_CUDA_CHECK(allocate_track_buffer<real_t>(c.out, 1 << 19));
    G4GPU_CUDA_CHECK(cudaMalloc(&c.items, sizeof(Entry) * kN));
    std::vector<int> id(kN);
    for (int i = 0; i < kN; ++i) { id[static_cast<std::size_t>(i)] = i; }
    G4GPU_CUDA_CHECK(cudaMalloc(&c.idx, sizeof(int) * (kN + 1)));
    G4GPU_CUDA_CHECK(cudaMemcpy(c.idx, id.data(), sizeof(int) * kN, cudaMemcpyHostToDevice));
  }

  const auto entry = [&](Bucket b, const Case& k, int i, unsigned salt) {
    Entry e{};
    e.bucket = b;
    e.species = k.t;
    e.kind = b == Bucket::kAtRest ? had::InteractionKind::kAtRest : had::InteractionKind::kInelastic;
    e.material = static_cast<int>(std::find(kTargets, kTargets + kNTargets, k.target) - kTargets);
    e.track.species = k.t;
    e.track.ion_za = k.a > 0 ? ion_za_of(k.z, k.a) : static_cast<unsigned short>(0);
    e.track.ekin = k.e * std::max(1, k.a);
    const double phi = 0.7 * i, ct = std::cos(0.3 + 2.0 * (i % kEach) / kEach);
    e.track.dir = Vec3<real_t>{std::sqrt(1 - ct * ct) * std::cos(phi), std::sqrt(1 - ct * ct) * std::sin(phi), ct};
    e.track.weight = 1;
    e.track.event = i;
    e.track.step = 3u;
    e.track.rng_key = 0x9E3779B9u * (static_cast<unsigned>(i) + salt);
    e.ekin_pre = e.track.ekin;
    if (b != Bucket::kAtRest && b != Bucket::kPhotoNuclear && b != Bucket::kLeptoNuclear) {
      hxs::MaterialXs<real_t> mxs{};
      e.xs_at_step_start = had::inelastic_xs_per_volume<real_t>(h.inelastic, h.mats[static_cast<std::size_t>(e.material)], k.t, e.track.ekin,
                                                                k.t == P::kGenericIon ? k.z : 0, k.t == P::kGenericIon ? k.a : 0, mxs);
    }
    return e;
  };
  const auto fill = [&](Bucket b, const Case* cases, unsigned salt) {
    std::vector<Entry> q(kN);
    for (int i = 0; i < kN; ++i) { q[static_cast<std::size_t>(i)] = entry(b, cases[i / kEach], i, salt); }
    if (card) { G4GPU_CUDA_CHECK(cudaMemcpy(c.items, q.data(), sizeof(Entry) * kN, cudaMemcpyHostToDevice)); }
    return q;
  };
  if (wanted("bertini")) { replay<Bucket::kBertini>("bertini", c, h, fill(Bucket::kBertini, kBertini, 1u), kBertini, n_threads); if (card && to == nullptr) { replay_list(c); } }
  if (wanted("binary")) { replay<Bucket::kBinary>("binary", c, h, fill(Bucket::kBinary, kBinary, 5000u), kBinary, n_threads); }
  if (wanted("ftfp")) { replay<Bucket::kFtfp>("ftfp", c, h, fill(Bucket::kFtfp, kFtfp, 10000u), kFtfp, n_threads); }
  if (wanted("lightion")) { replay<Bucket::kLightIon>("lightion", c, h, fill(Bucket::kLightIon, kLightIon, 15000u), kLightIon, n_threads); }
  if (wanted("atrest")) { replay<Bucket::kAtRest>("atrest", c, h, fill(Bucket::kAtRest, kAtRest, 20000u), kAtRest, n_threads); }
  if (wanted("photonuclear")) { replay<Bucket::kPhotoNuclear>("photonuclear", c, h, fill(Bucket::kPhotoNuclear, kPhoto, 25000u), kPhoto, n_threads); }
  if (wanted("leptonuclear")) { replay<Bucket::kLeptoNuclear>("leptonuclear", c, h, fill(Bucket::kLeptoNuclear, kLepto, 30000u), kLepto, n_threads); }
  if (card && wanted("binary_flat")) { fill(Bucket::kBinary, kBinary, 5000u); replay_flat<Bucket::kBinary>("binary_flat", c); }
  if (card && wanted("lightion_flat")) { fill(Bucket::kLightIon, kLightIon, 15000u); replay_flat<Bucket::kLightIon>("lightion_flat", c); }
  if (card && wanted("binary_heavy")) {
    replay_heavy(c, [&](const Case& k, int i, unsigned salt) { return entry(Bucket::kBinary, k, i, salt); });
  }
  std::printf("test_unit_replay: %s\n", fails == 0 ? "OK" : "FAILED");
  return fails == 0 ? 0 : 1;
}
