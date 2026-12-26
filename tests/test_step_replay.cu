// The stepping units as they are linked: 10,240 steps of each of the twenty kernels on the card against the same kernel on the host.
//
// WHAT IS UNDER TEST IS THE OBJECT, as in tests/test_unit_replay.cu: what ptxas made of transport_run_gamma.cu and the others. The tests of
// the physics hold `step_gamma`, `step_lepton` and `step_hadron` against Geant4's own recorded steps, but on the host; no test read what the
// linked kernels write, and a dose does not show a rare wrong branch.
//
// ONE SOURCE, TWO PROGRAMS. nvcc makes the card's side of it: the engine's own `Upload`, then one launch of each linked kernel. It writes to a
// file every block of device memory that the kernels' arguments lead to, WITH ITS ADDRESS, and after each launch the blocks that changed. cl
// makes the host's side, where `__global__` is nothing and a kernel is a function of its thread's number: it maps the blocks at the addresses
// they had on the card, so that every pointer in them holds, and runs the launch thread by thread. So the two sides have the same tables and
// the same tracks by construction, the kernels' own bodies are compared and not a copy of them, and a store to a place where the host stores
// nothing is seen too.
//
//   test_step_replay.exe <snapshot> <results> [kernel ...]                     the card: writes both files
//   test_step_replay_host.exe <snapshot> -from <results> [-list n] [-spoil how]  the host: compares, exit code 1 if a kernel fails
//        how: lost, energy, warp, field, place or end, the ways it has been seen to fail
//   test_step_replay_host.exe <snapshot> -to <results>                          the host's own results, in the card's format
//
// THE TRACKS. Geant4's recorded steps (ref/oracle/{gamma,lepton,hadron}_steps*.csv: up to 1 GeV, hadrons 16.8 GeV, in air, water, bone, lead, aluminium
// and polyethylene, with what the processes kept from the step before), spread over each file; a species with fewer recorded steps gets them
// several times with other random numbers. A species without any (neutron, pi0, the strange ones) starts where the protons did. One
// track in four has an energy drawn evenly in its logarithm instead, 1 keV to 100 GeV, neutrons from 1e-11 MeV, and one hadron in sixteen is at rest.
// Another one in four starts anywhere in a block of 24 volumes beside the slabs, one of each solid the engine knows, booleans, a mesh and a voxel
// grid with layers of its own and a score per cell: the same kernels carry their navigation.
// THEIR ORDER IS SHUFFLED: energies, materials and faces are mixed within each warp of 32 threads, because the compiler's known
// fault with nested branches (NVIDIA 6111901, docs/RISK.md V1180) needs threads that part.
//
// Each track is an event of its own, so what a step made is known by the event's number whatever order the card wrote it in: the track
// after the step, its secondaries, a queued interaction, the hook's record of the step, the deposit and the energy carried away.
//
// THE RULE, for each kernel. (1) Every track has one record or one queue entry, nothing is past a list's end or not finite, and no block of memory
// is written that the host does not write, nor a list behind its end. (2) No step's balance of kinetic energy lies outside the range of the host's own. (3) No step HAPPENS otherwise,
// another process, volume, number or kind of particle: the host has none either when it rounds otherwise. (4) The steps in which a number
// differs by more than 1e-9 of itself are at most those of the host against itself, `kReference`, and three standard deviations. They are the photons of a
// fast pi0 (Geant4 gives a photon the mass sqrt(E*E - p*p) after the boost, which is rounding, and takes it from the energy) and energies that
// are small differences. The rule was written when one run on other objects had been seen; its numbers are the host's alone (docs/RISK.md V1129).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#define NOMINMAX
#include <windows.h>

#ifndef __CUDACC__
#include "cuda_runtime.h"
#ifndef __global__
#define __global__
#endif
#ifndef __grid_constant__
#define __grid_constant__
#endif
#ifndef __noinline__
#define __noinline__
#endif
namespace host_thread { struct Index { int x = 0, y = 0, z = 0; }; static Index block, thread, block_dim, grid_dim; }
#define blockIdx host_thread::block
#define threadIdx host_thread::thread
#define blockDim host_thread::block_dim
#define gridDim host_thread::grid_dim
template <typename T, typename V> inline T atomicAdd(T* p, V v) { const T o = *p; *p = T(o + v); return o; }
template <typename T, typename V> inline T atomicMax(T* p, V v) { const T o = *p; if (T(v) > o) { *p = T(v); } return o; }
template <typename T, typename V> inline T atomicMin(T* p, V v) { const T o = *p; if (T(v) < o) { *p = T(v); } return o; }
template <typename T, typename V> inline T atomicExch(T* p, V v) { const T o = *p; *p = T(v); return o; }
template <typename T, typename V> inline T atomicCAS(T* p, V c, V v) { const T o = *p; if (o == T(c)) { *p = T(v); } return o; }
// Votes of a warp. Only the seats' books take them (track_buffer.cuh, book_steps), and this test launches without: a host that runs one thread after the
// other has no warp to ask, so whoever comes here gets no answer instead of a wrong one.
[[noreturn]] inline void no_warp(const char* what) { std::printf("FAIL: %s on the host, which has no warps\n", what); std::exit(2); }
inline unsigned int __ballot_sync(unsigned int, bool) { no_warp("__ballot_sync"); }
inline bool __any_sync(unsigned int, bool) { no_warp("__any_sync"); }
inline int __popc(unsigned int x) { int n = 0; for (; x != 0; x &= x - 1) { ++n; } return n; }
#define G4GPU_DEFINES_LAYOUT
namespace g4gpu {  // core/stop.cuh has these for nvcc only; nothing here calls CUDA
inline void exit_if_stopped(cudaError_t) {}
template <typename... Why> [[noreturn]] inline void exit_after_cuda_error(int code, Why...) { std::exit(code); }
}
#endif

#include "g4/G4Flatten.hh"
#include "g4/G4Solids.hh"
#include "host/hadronic_upload.cuh"
#include "physics/stepper.cuh"
#define G4GPU_ENGINE_KERNELS_ONLY  // the card's side links transport_run.obj, whose layout it asks for; the host's has its own, above
// The test launches what BeamOn launches, with the pointers that Upload left in the engine's private members.
#define private public
#include "host/transport_run.cuh"
#undef private
#include "host/transport_run_impl.cuh"
#ifndef __CUDACC__
// The header declares these to be somewhere else, in the kernels' units; here they are functions of this file.
namespace g4gpu::host {
template G4GPU_STEP_GAMMA(StepTap<double>);
template G4GPU_STEP_LEPTON(false, StepTap<double>);
template G4GPU_STEP_LEPTON(true, StepTap<double>);
template G4GPU_STEP_HADRON(ParticleType::kProton, StepTap<double>);
template G4GPU_STEP_HADRON(ParticleType::kAntiProton, StepTap<double>);
template G4GPU_STEP_HADRON(ParticleType::kMuonMinus, StepTap<double>);
template G4GPU_STEP_HADRON(ParticleType::kMuonPlus, StepTap<double>);
template G4GPU_STEP_HADRON(ParticleType::kPionPlus, StepTap<double>);
template G4GPU_STEP_HADRON(ParticleType::kPionMinus, StepTap<double>);
template G4GPU_STEP_HADRON(ParticleType::kKaonPlus, StepTap<double>);
template G4GPU_STEP_HADRON(ParticleType::kKaonMinus, StepTap<double>);
template G4GPU_STEP_HADRON(ParticleType::kAlpha, StepTap<double>);
template G4GPU_STEP_HADRON(ParticleType::kDeuteron, StepTap<double>);
template G4GPU_STEP_HADRON(ParticleType::kTriton, StepTap<double>);
template G4GPU_STEP_HADRON(ParticleType::kHe3, StepTap<double>);
template G4GPU_STEP_HADRON(ParticleType::kGenericIon, StepTap<double>);
template G4GPU_STEP_NEUTRAL(ParticleType::kNeutron, StepTap<double>);
template G4GPU_STEP_NEUTRAL(ParticleType::kPiZero, StepTap<double>);
template G4GPU_STEP_STRANGE(true, StepTap<double>);
template G4GPU_STEP_STRANGE(false, StepTap<double>);
}
#endif


using namespace g4gpu;
using R = double;
using Tap = StepTap<R>;

constexpr int kTracks = 10240, kThreads = 128, kOutput = 5 * kTracks;
constexpr std::uint64_t kMagic = 0x3170657453ull;

/// The arguments of every launch. Written to the file as it stands: both programs have the same layout of it.
struct Args {
  Scene<R> scene;
  TrackBuffer<R> in, out;
  int* idx;
  double* score;
  double* voxel_score;
  int voxel_cells;
  had::HadronicWiring<R> had;
  int* status_warn;
  SecondaryArena sec;
  EmitterBooks books;
  Tap tap;
  const had::NeutronGeneralXs<R>* neutron;
  double* killed_e;
  int* killed_n;
};

/// The kernels, as `launch(X)` names them, with the species their tracks have (a group's are drawn).
struct Kernel { const char* name; int species_index; };
constexpr Kernel kKernels[] = {
    {"gamma", kSpeciesGamma}, {"electron", kSpeciesElectron}, {"positron", kSpeciesPositron}, {"proton", kSpeciesProton},
    {"antiproton", kSpeciesAntiProton}, {"muon_minus", kSpeciesMuonMinus}, {"muon_plus", kSpeciesMuonPlus},
    {"pion_plus", kSpeciesPionPlus}, {"pion_minus", kSpeciesPionMinus}, {"kaon_plus", kSpeciesKaonPlus},
    {"kaon_minus", kSpeciesKaonMinus}, {"deuteron", kSpeciesDeuteron}, {"triton", kSpeciesTriton}, {"he3", kSpeciesHe3},
    {"alpha", kSpeciesAlpha}, {"generic_ion", kSpeciesGenericIon}, {"neutron", kSpeciesNeutron}, {"pion_zero", kSpeciesPiZero},
    {"strange_charged", kSpeciesStrangeCharged}, {"strange_neutral", kSpeciesStrangeNeutral}};
constexpr int kNumKernels = int(sizeof kKernels / sizeof kKernels[0]);

/// One launch over all tracks; on the host, one call of the kernel for each thread.
#ifdef __CUDACC__
#define RUN(...) __VA_ARGS__<<<kTracks / kThreads, kThreads>>>
#else
template <typename F> void each_thread(F&& f) {
  blockDim.x = kThreads;
  gridDim.x = kTracks / kThreads;
  for (int i = 0; i < kTracks; ++i) { blockIdx.x = i / kThreads; threadIdx.x = i % kThreads; f(); }
}
#define RUN(...) [&](auto... x) { each_thread([&] { __VA_ARGS__(x...); }); }
#endif
void launch(int species, const Args& a) {
  using namespace host;
  const vis::TrajectoryBuffer traj{};
#define A1 a.scene, a.in, a.idx, a.out, kTracks, kTracks, a.score, a.voxel_score, kTracks
#define A2 traj, a.status_warn, a.sec, a.books, a.tap
#define HADRON(T) case int(ParticleType::T): RUN(run_step_hadron<R, ParticleType::T, Tap>)(A1, a.had, A2); break
  if (species == kSpeciesStrangeCharged) { RUN(run_step_strange<R, true, Tap>)(A1, a.had, A2); return; }
  if (species == kSpeciesStrangeNeutral) { RUN(run_step_strange<R, false, Tap>)(A1, a.had, A2); return; }
  switch (int(species_of_index(species))) {
    case int(ParticleType::kGamma): RUN(run_step_gamma<R, Tap>)(A1, a.had, A2); break;
    case int(ParticleType::kElectron): RUN(run_step_lepton<R, false, Tap>)(A1, a.had, A2); break;
    case int(ParticleType::kPositron): RUN(run_step_lepton<R, true, Tap>)(A1, a.had, A2); break;
    case int(ParticleType::kNeutron):
      RUN(run_step_neutral<R, ParticleType::kNeutron, Tap>)(A1, a.neutron, a.had, a.killed_e, a.killed_n, A2); break;
    case int(ParticleType::kPiZero):
      RUN(run_step_neutral<R, ParticleType::kPiZero, Tap>)(A1, a.neutron, a.had, a.killed_e, a.killed_n, A2); break;
    HADRON(kProton); HADRON(kAntiProton); HADRON(kMuonMinus); HADRON(kMuonPlus); HADRON(kPionPlus); HADRON(kPionMinus); HADRON(kKaonPlus);
    HADRON(kKaonMinus); HADRON(kDeuteron); HADRON(kTriton); HADRON(kHe3); HADRON(kAlpha); HADRON(kGenericIon);
    default: std::printf("FAIL: no kernel for species %d\n", species); std::exit(2);
  }
}

struct Block { std::uint64_t at = 0; std::vector<char> data; };

void put(std::FILE* f, const void* p, std::size_t n) {
  if (n != 0 && std::fwrite(p, 1, n, f) != n) { std::printf("FAIL: cannot write\n"); std::exit(2); }
}
void get(std::FILE* f, void* p, std::size_t n) {
  if (n != 0 && std::fread(p, 1, n, f) != n) { std::printf("FAIL: a file ends too early\n"); std::exit(2); }
}
template <typename T> void put(std::FILE* f, const T& v) { put(f, &v, sizeof v); }
template <typename T> T get(std::FILE* f) { T v; get(f, &v, sizeof v); return v; }
void put(std::FILE* f, const std::vector<Block>& blocks) {
  put(f, std::uint64_t(blocks.size()));
  for (const Block& b : blocks) { put(f, b.at); put(f, std::uint64_t(b.data.size())); put(f, b.data.data(), b.data.size()); }
}
std::vector<Block> get_blocks(std::FILE* f) {
  std::vector<Block> blocks(std::size_t(get<std::uint64_t>(f)));
  for (Block& b : blocks) { b.at = get<std::uint64_t>(f); b.data.resize(std::size_t(get<std::uint64_t>(f))); get(f, b.data.data(), b.data.size()); }
  return blocks;
}
std::FILE* open(const char* path, const char* mode) {
  std::FILE* f = std::fopen(path, mode);
  if (f == nullptr) { std::printf("FAIL: cannot open %s\n", path); std::exit(2); }
  return f;
}

#ifdef __CUDACC__
// ------------------------------------------------------------------------------------------------------------------ the card's side

#include "step_blocks.cuh"

constexpr int kSomewhere = -9;

/// One thread, so the tracks stand in the pool in the order of the list. A track placed anywhere is told its volume.
__global__ void put_tracks(Scene<R> scene, const TrackState<R>* t, int n, TrackBuffer<R> pool) {
  for (int i = 0; i < n; ++i) {
    TrackState<R> p = t[i];
    if (p.volume == kSomewhere) { p.volume = p.vertex_volume = geom::locate(scene.geometry, p.pos); }
    pool.append(p);
  }
}

std::uint64_t draw(std::uint64_t& s) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
double uniform(std::uint64_t& s) { return double(draw(s) >> 11) * 0x1p-53; }

/// A recorded step's track before the step. The species is the recording's.
struct Start { ParticleType species = ParticleType::kGamma; TrackState<R> p{}; };

/// The recorded geometry twice in one world, the metals' 400 mm beside the first and its tank on the other side.
struct Recorded {
  g4::FlatScene scene;
  std::map<int, std::vector<Start>> by_species;  // TrackSpeciesIndex

  bool build() {
    step_blocks::Blocks b[2];
    if (!b[0].build(false) || !b[1].build(true)) { return false; }
    scene.materials = b[1].table;  // the first three are the first recording's
    // Past 32, which was the limit until V1139: the solids and the cells below stand in all of them.
    for (int i = 0; scene.materials.count < 41; i += 7) { step_blocks::add_nist(scene.materials, g4::nist::kNistMaterials[i].name); }
    for (int m = 0; m < 2; ++m) {
      for (int i = m; i < 4; ++i) {
        geom::Volume<R> v = b[m].vol[i];
        if (m == 1 && i > 0) { v.xform = geom::make_translation<R>(i == 3 ? Vec3<R>{-2000, 0, 0} : Vec3<R>{0, 400, i == 1 ? 50. : 115.}); }
        v.score_index = i == 0 ? -1 : 0;
        scene.volumes.push_back(v);
        scene.names.push_back(b[m].name[i]);
        scene.styles.push_back({});
        if (i > 0) { scene.scoring_volumes.push_back(int(scene.volumes.size()) - 1); }
      }
    }
    build_solids();
    return true;
  }

  /// One of each solid in a block of 500 x 100 x 500 mm at y = -500 mm, turned, in the scene's materials by turns. Layers as a user has them:
  /// an orb inside the box, and the last two overlap.
  void build_solids() {
    const double deg = 3.14159265358979323846 / 180;
    const double z[4] = {-40, -10, 5, 40}, in[4] = {0, 8, 8, 20}, rim[4] = {25, 25, 40, 35};
    static std::vector<std::unique_ptr<G4VSolid>> keep;
    auto own = [&](G4VSolid* s) { keep.emplace_back(s); return s; };
    auto* const box = own(new G4Box("box", 40, 30, 35));
    auto* const pipe = own(new G4Tubs("pipe", 10, 30, 45, 20 * deg, 250 * deg));
    auto* const mesh = new G4TessellatedSolid("mesh");
    const double c[5][3] = {{-30, -30, -30}, {30, -30, -30}, {30, 30, -30}, {-30, 30, -30}, {5, 0, 40}};  // a pyramid that leans
    const int side[6][3] = {{0, 2, 1}, {0, 3, 2}, {0, 1, 4}, {1, 2, 4}, {2, 3, 4}, {3, 0, 4}};
    std::vector<double> tri;
    for (const auto& f : side) { for (int v : f) { tri.insert(tri.end(), c[v], c[v] + 3); } }
    mesh->AddTriangles(tri);
    mesh->SetSolidClosed(true);
    own(mesh);
    auto* const grid = new G4VoxelGrid("grid", 45, 40, 45, 9, 8, 10);
    grid->ClassCells().resize(grid->Cells().size());
    for (std::size_t i = 0; i < grid->Cells().size(); ++i) {
      grid->ClassCells()[i] = short(i * 7 % 3);
      grid->Cells()[i] = short(i * 7 % 3 == 0 ? data::kAir : i * 5 % scene.materials.count);
    }
    grid->ClassColours() = {0xff000000u, 0xff808080u, 0xffffffffu};
    grid->ClassLayers() = {1, 4, 6};
    own(grid);
    G4VSolid* const all[] = {box, own(new G4Trd("trd", 20, 40, 30, 15, 40)), own(new G4Para("para", 25, 25, 30, 20 * deg, 15 * deg, 30 * deg)),
                             own(new G4Trap("trap", 35, 30, 20, 32, 25, 15, 25)),
                             own(new G4Tet("tet", {-35, -30, -30}, {35, -25, -30}, {0, 40, -30}, {0, 0, 40})), pipe,
                             own(new G4Cons("cons", 5, 20, 15, 40, 40, 0, 300 * deg)), own(new G4Orb("orb", 38)),
                             own(new G4Sphere("sphere", 15, 40, 0, 270 * deg, 20 * deg, 120 * deg)),
                             own(new G4Torus("torus", 4, 12, 28, 0, 360 * deg)), own(new G4EllipticalTube("tube", 40, 20, 35)),
                             own(new G4Ellipsoid("ellipsoid", 40, 30, 35, -20, 30)), own(new G4EllipticalCone("econe", 0.5, 0.4, 70, 35)),
                             own(new G4Paraboloid("paraboloid", 35, 10, 40)), own(new G4Hype("hype", 8, 25, 10 * deg, 20 * deg, 35)),
                             own(new G4Polycone("polycone", 0, 360 * deg, 4, z, in, rim)), own(new G4Polyhedra("polyhedra", 0, 360 * deg, 6, 4, z, in, rim)),
                             own(new G4SubtractionSolid("minus", box, pipe, nullptr, {15, 5, 0})),
                             own(new G4UnionSolid("plus", box, own(new G4Orb("ball", 25)), nullptr, {25, 10, 10})),
                             own(new G4IntersectionSolid("both", box, own(new G4Orb("big", 42)))), mesh, own(new G4Orb("core", 15)), grid,
                             own(new G4Box("lid", 30, 45, 20))};
    int i = 0;
    for (const G4VSolid* s : all) {
      const bool core = i == 21, lid = i == 23, voxels = i == 22;
      const int cell = core ? 0 : lid ? 22 : i;
      geom::Volume<R> v{};
      v.solid = scene.pool.solids[s->Build(scene.pool)];
      v.xform = geom::make_placement<R>({-200. + 100 * (cell % 5) + (lid ? 20 : 0), -500, 50. + 100 * (cell / 5)}, core ? 0 : 0.3 * i, voxels ? 0 : 0.2 * i, 0.1 * i);
      v.layer = core ? 2 : lid ? 3 : 1;
      v.material = i * 17 % scene.materials.count;
      v.score_index = 0;
      if (voxels) {
        v.layer_lo = 1;
        v.layer_hi = 6;
        v.has_class_layers = v.score_per_voxel = true;
      }
      scene.volumes.push_back(v);
      scene.names.push_back(s->GetName());
      scene.styles.push_back({});
      scene.scoring_volumes.push_back(int(scene.volumes.size()) - 1);
      ++i;
    }
  }

  /// Volume and place of a recorded point: 0 the world, 1 to 3 the first recording's, 4 to 6 the metals'.
  static int volume(const std::string& material, bool metals, Vec3<R>& pos) {
    const bool tank = pos.x > 1000;
    int v = 0;
    if (!metals) { v = material == "G4_BONE_COMPACT_ICRU" ? 2 : material == "G4_WATER" ? (tank ? 3 : 1) : 0; }
    else { v = material == "G4_Pb" ? 4 : material == "G4_Al" ? 5 : material == "G4_POLYETHYLENE" ? 6 : 0; }
    if (metals && tank) { pos.x -= 4000; }
    else if (metals) { pos.y += 400; }
    return v;
  }

  /// One recording; the columns are ref/settings/{gamma,lepton,hadron}_steps.cc's. An isomer's steps are left out: no track here is one.
  bool read(const std::string& path, char kind, bool metals) {
    static const std::map<std::string, ParticleType> known = {
        {"proton", ParticleType::kProton}, {"anti_proton", ParticleType::kAntiProton}, {"pi+", ParticleType::kPionPlus},
        {"pi-", ParticleType::kPionMinus}, {"kaon+", ParticleType::kKaonPlus}, {"kaon-", ParticleType::kKaonMinus},
        {"mu+", ParticleType::kMuonPlus}, {"mu-", ParticleType::kMuonMinus}, {"deuteron", ParticleType::kDeuteron},
        {"triton", ParticleType::kTriton}, {"He3", ParticleType::kHe3}, {"alpha", ParticleType::kAlpha},
        {"e-", ParticleType::kElectron}, {"e+", ParticleType::kPositron}};
    std::ifstream in(path);
    std::string line;
    if (!std::getline(in, line)) { std::printf("FAIL: no %s\n", path.c_str()); return false; }
    const int first = kind == 'g' ? 1 : kind == 'l' ? 2 : 4;  // the material's column; energy, on_face, position, direction follow
    while (std::getline(in, line)) {
      std::vector<std::string> f;
      std::stringstream ss(line);
      for (std::string c; std::getline(ss, c, ',');) { f.push_back(c); }
      if (int(f.size()) < (kind == 'h' ? 71 : 28)) { continue; }
      auto v = [&](int i) { return std::strtod(f[i].c_str(), nullptr); };
      auto vec = [&](int i) { return Vec3<R>{v(i), v(i + 1), v(i + 2)}; };
      Start s;
      if (kind != 'g') {
        const auto it = known.find(f[1]);
        if (it != known.end()) { s.species = it->second; }
        else {
          const int z = std::atoi(f[2].c_str()), a = std::atoi(f[3].c_str());
          if (kind != 'h' || f[1].find('[') != std::string::npos || z < 1) { continue; }
          s.species = ParticleType::kGenericIon;
          s.p.ion_za = ion_za_of(z, a);
        }
      }
      TrackState<R>& p = s.p;
      p.species = s.species;
      const bool face = f[first + 2] == "1";
      p.ekin = v(first + 1);
      p.pos = vec(first + 3);
      p.dir = vec(first + 6);
      p.volume = volume(f[first], metals, p.pos);
      if (face) { p.pos = p.pos + geom::kPushDistance<R>() * p.dir; }
      p.begin(p.pos, p.dir, p.ekin, p.volume, 7u, ProcessId::fNotDefined, 0, 1);
      if (face) { p.flags = kFirstStepInVolume; }
      if (kind == 'l') { p.msc_tlimit = face ? 0 : v(19); p.msc_tlimitmin = v(20); }
      if (kind == 'h') {  // what the processes kept, as tests/test_hadron_steps.cu reads it
        const bool muon = p.species == ParticleType::kMuonPlus || p.species == ParticleType::kMuonMinus;
        const int third = muon ? 6 : 3, fourth = muon ? 7 : 4;
        auto kept = [&](int slot) { return v(13 + 3 * slot); };
        p.mfp_ioni() = v(70);
        p.mfp_elastic() = kept(third);
        p.mfp_inelastic() = kept(fourth) > 0 ? kept(fourth) : -1;
        if (em::has_coulomb_scattering(p.species)) { p.mfp_coulomb() = kept(2); }
        else { p.msc_tlimit = face ? em::kMscAtBoundary<R>() : (v(37) > 1e49 ? 0 : v(37)); }
      }
      by_species[species_index(p.species)].push_back(s);
    }
    return true;
  }

  std::vector<TrackState<R>> tracks(int sp) const {
    static const ParticleType strange[2][8] = {
        {ParticleType::kSigmaPlus, ParticleType::kSigmaMinus, ParticleType::kXiMinus, ParticleType::kOmegaMinus, ParticleType::kAntiSigmaPlus,
         ParticleType::kAntiSigmaMinus, ParticleType::kAntiXiMinus, ParticleType::kAntiOmegaMinus},
        {ParticleType::kKaonZeroShort, ParticleType::kKaonZeroLong, ParticleType::kLambda, ParticleType::kSigmaZero, ParticleType::kXiZero,
         ParticleType::kAntiLambda, ParticleType::kAntiSigmaZero, ParticleType::kAntiXiZero}};
    const auto own = by_species.find(sp);
    const bool recorded = own != by_species.end();
    const std::vector<Start>& from = recorded ? own->second : by_species.at(kSpeciesProton);
    std::uint64_t s = 0x9E3779B97F4A7C15ull + std::uint64_t(sp);
    std::vector<TrackState<R>> t;
    for (int i = 0; i < kTracks; ++i) {
      TrackState<R> p = from[std::size_t(double(i) / kTracks * double(from.size()) * std::max(1., std::ceil(double(kTracks) / double(from.size())))) % from.size()].p;
      if (species_index_is_group(sp)) { p.species = strange[sp == kSpeciesStrangeNeutral][i % 8]; }
      else if (!recorded) { p.species = species_of_index(sp); }
      const bool light = sp == kSpeciesGamma || sp == kSpeciesElectron || sp == kSpeciesPositron;
      const bool drawn = i % 4 == 1, moved = i % 4 == 2, at_rest = !light && i % 16 == 3;
      if (drawn) {
        const double low = sp == kSpeciesNeutron ? 1e-11 : 1e-3;
        p.ekin = low * std::pow(1e5 / low, uniform(s));
      }
      if (at_rest) { p.ekin = 0; }
      if (moved) {
        p.pos = Vec3<R>{-250 + 500 * uniform(s), -550 + 100 * uniform(s), 500 * uniform(s)};
        const double cos_t = 2 * uniform(s) - 1, sin_t = std::sqrt(1 - cos_t * cos_t), phi = 6.283185307179586 * uniform(s);
        p.dir = Vec3<R>{sin_t * std::cos(phi), sin_t * std::sin(phi), cos_t};
        p.volume = kSomewhere;
      }
      if (drawn || moved || at_rest || !recorded) {  // nothing kept: the state of a track that begins
        p.begin(p.pos, p.dir, p.ekin, p.volume, 7u, ProcessId::fNotDefined, 0, 1);
        p.msc_tlimit = p.msc_tlimitmin = 0;
      }
      p.step = unsigned(draw(s) % 40);
      t.push_back(p);
    }
    for (int i = kTracks - 1; i > 0; --i) { std::swap(t[i], t[int(draw(s) % std::uint64_t(i + 1))]); }
    for (int i = 0; i < kTracks; ++i) { t[i].event = i; t[i].rng_key = unsigned(i) * 2654435761u + unsigned(sp); }
    return t;
  }
};

/// Every allocation that the arguments, or the memory they lead to, point into. Each aligned word is asked for; a number that happens to
/// look like an address only adds a block nobody reads.
struct Reach {
  typedef int(__stdcall* Range)(std::uint64_t*, std::size_t*, std::uint64_t);
  Range range = nullptr;
  std::map<std::uint64_t, std::size_t> blocks;
  std::vector<std::uint64_t> todo;

  void look(const void* p, std::size_t n) {
    std::uint64_t w, base;
    std::size_t size;
    for (std::size_t i = 0; i + 8 <= n; i += 8) {
      std::memcpy(&w, static_cast<const char*>(p) + i, 8);
      if (w < 0x10000 || w >= (1ull << 47)) { continue; }
      auto after = blocks.upper_bound(w);
      if (after != blocks.begin() && w < std::prev(after)->first + std::prev(after)->second) { continue; }
      if (range(&base, &size, w) != 0) { continue; }
      blocks[base] = size;
      todo.push_back(base);
    }
  }
  std::vector<Block> all(const Args& a) {
    range = reinterpret_cast<Range>(GetProcAddress(LoadLibraryA("nvcuda.dll"), "cuMemGetAddressRange_v2"));
    if (range == nullptr) { std::printf("FAIL: no cuMemGetAddressRange in nvcuda.dll\n"); std::exit(2); }
    std::vector<Block> out;
    look(&a, sizeof a);
    while (!todo.empty()) {
      Block b;
      b.at = todo.back();
      todo.pop_back();
      b.data.resize(blocks[b.at]);
      G4GPU_CUDA_CHECK(cudaMemcpy(b.data.data(), reinterpret_cast<void*>(b.at), b.data.size(), cudaMemcpyDeviceToHost));
      look(b.data.data(), b.data.size());
      out.push_back(std::move(b));
    }
    return out;
  }
};

template <typename T> T* zeros(std::size_t n) {
  T* p = nullptr;
  G4GPU_CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  G4GPU_CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
  return p;
}

int main(int argc, char** argv) {
  if (argc < 3) { std::printf("usage: test_step_replay <snapshot> <results> [kernel ...]\n"); return 2; }
  const std::set<std::string> want(argv + 3, argv + argc);
  auto rec = std::make_unique<Recorded>();
  const std::string dir = "ref/oracle/";
  if (!rec->build() || !rec->read(dir + "gamma_steps.csv", 'g', false) || !rec->read(dir + "gamma_steps_metals.csv", 'g', true)
      || !rec->read(dir + "lepton_steps.csv", 'l', false) || !rec->read(dir + "lepton_steps_metals.csv", 'l', true)
      || !rec->read(dir + "hadron_steps_kept.csv", 'h', false) || !rec->read(dir + "hadron_steps_metals.csv", 'h', true)) { return 1; }

  // As G4RunManager sets it up; a batch of one event a track.
  auto engine = std::make_unique<host::TransportEngine<R, Tap>>();
  engine->SetHadronicStage(had::HadronicStage::kFinal);
  engine->SetInteractionSlots(8);  // no reaction is run here
  engine->Upload(rec->scene, kTracks, kThreads);
  G4GPU_CUDA_CHECK(arm_stop_word());

  auto a = std::make_unique<Args>();
  a->scene = engine->scene_;
  a->scene.run_key = run_key_of(20261224u, 0u);
  a->scene.event_base = 0;
  host::DeviceTracks<R> in, out;
  in.alloc(kTracks);
  out.alloc(kOutput);
  in.view.nonfinite = out.view.nonfinite = engine->d_nonfinite_;
  a->in = in.view;
  a->out = out.view;
  std::vector<int> order(kTracks);
  for (int i = 0; i < kTracks; ++i) { order[i] = i; }
  a->idx = zeros<int>(kTracks);
  G4GPU_CUDA_CHECK(cudaMemcpy(a->idx, order.data(), sizeof(int) * kTracks, cudaMemcpyHostToDevice));
  a->score = zeros<double>(std::size_t(engine->n_scorers_) * kTracks);
  a->voxel_score = engine->d_voxel_score_;
  a->voxel_cells = engine->n_voxel_cells_;
  a->status_warn = engine->d_status_warn_;
  a->sec = engine->sec_;
  a->neutron = engine->d_neutron_xs_;
  a->killed_e = engine->d_killed_energy_;
  a->killed_n = engine->d_killed_n_;
  a->books = EmitterBooks{engine->d_carried_away_, engine->d_carried_n_, engine->d_refused_, engine->d_refused_e_};
  a->tap.records = zeros<StepRecord<R>>(kTracks);
  a->tap.count = zeros<int>(1);
  a->tap.overflow = zeros<int>(1);
  a->tap.capacity = kTracks;
  // BeamOn's own wiring, line by line, without its environment switches.
  had::HadronicWiring<R>& w = a->had;
  w.stage = engine->had_stage_;
  w.neutron_order = engine->neutron_order_;
  w.decay = engine->had_decay_;
  w.hadron_elastic = engine->had_elastic_;
  w.neutron_capture = engine->had_capture_;
  w.elastic = engine->elastic_tables_.view;
  w.neutron = engine->neutron_tables_.sub;
  w.level_data = engine->level_tables_.view;
  w.hadron_inelastic = engine->had_inelastic_;
  w.ion_inelastic = engine->had_ion_inelastic_;
  w.hadron_at_rest = engine->had_at_rest_;
  w.inelastic = engine->inelastic_tables_.view;
  w.queue.items = zeros<had::PendingInteraction<R>>(kTracks);  // BeamOn steps no more tracks than its queue has room for; here all queue
  w.queue.cursor = engine->d_queue_cursor_;
  w.queue.capacity = kTracks;
  w.books.count = engine->d_had_refused_n_;
  w.books.energy = engine->d_had_refused_e_;
  w.photon_nuclear = engine->had_photon_nuclear_;
  w.electro_nuclear = engine->had_electro_nuclear_;
  w.muon_nuclear = engine->had_muon_nuclear_;
  w.gamma_general = engine->gamma_general_on_ ? had::GammaGeneralProcess::kOn : had::GammaGeneralProcess::kOff;
  w.emextra = engine->emextra_tables_.view;
  w.emx_queue.items = zeros<had::PendingInteraction<R>>(kTracks);
  w.emx_queue.cursor = engine->d_emx_cursor_;
  w.emx_queue.capacity = kTracks;
  w.emx_stats = engine->d_emx_stats_;
  if (w.queue.cursor == nullptr || w.emx_queue.cursor == nullptr || a->voxel_score == nullptr || w.inelastic.particle[0] == nullptr || a->neutron == nullptr
      || a->scene.hadron_range == nullptr) {
    std::printf("FAIL: the engine did not upload the hadronic tables or the voxel score, the steps would not be a run's\n");
    return 1;
  }
  // What BeamOn clears before a launch, and what no launch may leave unset for the next.
  const int types = int(ParticleType::kNumTypes), refusals = int(had::HadronicRefusal::kNumHadronicRefusals);
  auto clear = [&](void* p, std::size_t n) { if (p != nullptr) { G4GPU_CUDA_CHECK(cudaMemset(p, 0, n)); } };
  clear(a->status_warn, sizeof(int));
  clear(a->voxel_score, sizeof(double) * a->voxel_cells);
  clear(a->books.carried_away, sizeof(double) * kTracks);
  clear(a->books.carried_by_type, sizeof(int) * types);
  clear(a->books.refused_by_type, sizeof(int) * types);
  clear(a->books.refused_energy, sizeof(double) * types);
  clear(w.books.count, sizeof(int) * refusals);
  clear(w.books.energy, sizeof(double) * refusals);
  clear(a->killed_e, sizeof(double));
  clear(a->killed_n, sizeof(int));
  clear(w.queue.cursor, sizeof(int));
  clear(w.emx_queue.cursor, sizeof(int));
  clear(w.emx_stats, sizeof(unsigned long long) * int(had::kNumEmxStats));
  clear(engine->d_nonfinite_, sizeof(NonFiniteTrack));

  Reach reach;
  const std::vector<Block> base = reach.all(*a);
  std::size_t bytes = 0;
  for (const Block& b : base) { bytes += b.data.size(); }
  std::printf("%zu blocks, %.1f MB, are what the kernels can reach\n", base.size(), double(bytes) / 1048576.0);
  std::FILE* snap = open(argv[1], "wb");
  std::FILE* res = open(argv[2], "wb");
  put(snap, kMagic);
  put(snap, std::uint64_t(sizeof(Args)));
  put(snap, *a);
  put(snap, base);
  put(res, kMagic);
  /// The blocks that are not what @p before has, as they are now; and @p before put back.
  auto changed = [&] {
    std::vector<Block> c;
    std::vector<char> now;
    for (const Block& b : base) {
      now.resize(b.data.size());
      G4GPU_CUDA_CHECK(cudaMemcpy(now.data(), reinterpret_cast<void*>(b.at), now.size(), cudaMemcpyDeviceToHost));
      if (std::memcmp(now.data(), b.data.data(), now.size()) == 0) { continue; }
      c.push_back({b.at, now});
    }
    return c;
  };
  TrackState<R>* d_t = zeros<TrackState<R>>(kTracks);
  for (int k = 0; k < kNumKernels; ++k) {
    if (!want.empty() && want.count(kKernels[k].name) == 0) { continue; }
    const std::vector<TrackState<R>> t = rec->tracks(kKernels[k].species_index);
    G4GPU_CUDA_CHECK(cudaMemcpy(d_t, t.data(), sizeof(TrackState<R>) * kTracks, cudaMemcpyHostToDevice));
    put_tracks<<<1, 1>>>(a->scene, d_t, kTracks, a->in);
    G4GPU_CUDA_CHECK(cudaGetLastError());
    put(snap, k);
    put(snap, changed());
    std::fflush(nullptr);  // a launch that faults leaves the step it faulted in for the host's side
    launch(kKernels[k].species_index, *a);
    G4GPU_CUDA_CHECK(cudaGetLastError());
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { std::printf("FAIL: %s ended with %s\n", kKernels[k].name, cudaGetErrorString(e)); std::fflush(nullptr); std::_Exit(1); }
    const std::vector<Block> after = changed();
    put(res, k);
    put(res, after);
    for (const Block& b : after) {
      for (const Block& was : base) {
        if (was.at == b.at) { G4GPU_CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(b.at), was.data.data(), was.data.size(), cudaMemcpyHostToDevice)); }
      }
    }
    std::printf("%s ran\n", kKernels[k].name);
  }
  put(snap, -1);
  put(res, -1);
  std::fclose(snap);
  std::fclose(res);
  std::printf("test_step_replay: the card's steps are in %s\n", argv[2]);
  return 0;
}

#else
// ------------------------------------------------------------------------------------------------------------------ the host's side
/// Other steps of the host against itself when it rounds otherwise (this file's host side built with /arch:AVX2 /fp:fast, `-to` there and
/// `-from` here): by digits (a number differs by more than 1e-9 of itself) and by what happened (another process, volume or particle).
/// `recount`, set by hand when a kernel's physics changes: the rule stays, but a failure on the counts alone is named for what it is. tools/recount_step_replay.sh counts.
struct Reference { int digits, branch; bool recount = false; };
constexpr Reference kReference[kNumKernels] = {  // in the order of kKernels
    {0, 0}, {0, 0}, {0, 0}, {2, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {1, 0}, {0, 0},
    {0, 0}, {0, 0}, {0, 0}, {0, 0}, {6, 0}, {3, 0}, {1, 0}, {572, 0}, {0, 0}, {0, 0}};
int limit(int n) { return n == 0 ? 0 : n + int(3 * std::sqrt(2 * n * (1 - double(n) / kTracks))); }

/// The card's memory at the card's addresses. Whole pages of 64 KB, which is what Windows gives out; blocks share them.
void map_blocks(const std::vector<Block>& blocks) {
  const std::uint64_t page = 1 << 16;
  std::set<std::uint64_t> pages;
  for (const Block& b : blocks) {
    for (std::uint64_t p = b.at / page; p <= (b.at + b.data.size() - 1) / page; ++p) { pages.insert(p); }
  }
  for (auto it = pages.begin(); it != pages.end();) {
    const std::uint64_t from = *it;
    std::uint64_t to = from;
    while (it != pages.end() && *it == to) { ++it; ++to; }
    void* const at = reinterpret_cast<void*>(from * page);
    if (VirtualAlloc(at, (to - from) * page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) != at) {
      std::printf("FAIL: %llu KB at %p are not free in this process (error %lu)\n", (unsigned long long)((to - from) * 64), at, GetLastError());
      std::exit(2);
    }
  }
}
void write(const std::vector<Block>& blocks) {
  for (const Block& b : blocks) { std::memcpy(reinterpret_cast<void*>(b.at), b.data.data(), b.data.size()); }
}
std::vector<Block> changed(const std::vector<Block>& base) {
  std::vector<Block> c;
  for (const Block& b : base) {
    const char* now = reinterpret_cast<const char*>(b.at);
    if (std::memcmp(now, b.data.data(), b.data.size()) != 0) { c.push_back({b.at, std::vector<char>(now, now + b.data.size())}); }
  }
  return c;
}

/// What one step left.
struct Step {
  std::vector<TrackState<R>> tracks;  ///< the survivor and the secondaries, by key
  std::vector<StepRecord<R>> record;
  std::vector<had::PendingInteraction<R>> queued;
  double score = 0, carried = 0;
};
struct Result {
  std::vector<Step> step = std::vector<Step>(kTracks);
  std::vector<long long> counts;
  std::vector<double> voxels;
  int lost = 0;  ///< entries past a list's end, or of no event
};

/// Reads the memory as the last launch left it.
Result read(const Args& a) {
  Result r;
  auto of = [&](int event) -> Step& { static Step none; if (event < 0 || event >= kTracks) { ++r.lost; return none; } return r.step[event]; };
  for (int i = 0; i < std::min(*a.out.count, a.out.capacity); ++i) {
    TrackState<R> t;
    a.out.load(i, t);
    of(t.event).tracks.push_back(t);
  }
  for (int i = 0; i < std::min(*a.tap.count, a.tap.capacity); ++i) { of(a.tap.records[i].event).record.push_back(a.tap.records[i]); }
  for (const auto& q : {a.had.queue, a.had.emx_queue}) {
    for (int i = 0; i < std::min(*q.cursor, q.capacity); ++i) { of(q.items[i].track.event).queued.push_back(q.items[i]); }
    r.lost += std::max(0, *q.cursor - q.capacity);
  }
  r.lost += *a.out.overflow + *a.tap.overflow + *a.sec.overflow + (a.out.nonfinite != nullptr ? a.out.nonfinite->count : 0);
  for (int i = 0; i < kTracks; ++i) {
    Step& s = r.step[i];
    s.score = a.score[i];
    s.carried = a.books.carried_away[i];
    std::sort(s.tracks.begin(), s.tracks.end(), [](const TrackState<R>& x, const TrackState<R>& y) {
      return x.rng_key != y.rng_key ? x.rng_key < y.rng_key : int(x.species) < int(y.species); });
  }
  const int types = int(ParticleType::kNumTypes), refusals = int(had::HadronicRefusal::kNumHadronicRefusals);
  for (int i = 0; i < types; ++i) { r.counts.push_back(a.books.carried_by_type[i]); r.counts.push_back(a.books.refused_by_type[i]); }
  for (int i = 0; i < refusals; ++i) { r.counts.push_back(a.had.books.count[i]); }
  for (int i = 0; i < int(had::kNumEmxStats); ++i) { r.counts.push_back((long long)a.had.emx_stats[i]); }
  r.voxels.assign(a.voxel_score, a.voxel_score + a.voxel_cells);
  r.counts.push_back(*a.killed_n);
  r.counts.push_back(*a.status_warn);
  r.counts.push_back(*a.sec.cursor);
  return r;
}

/// How many bytes of each list the last launch filled, by the list's address.
std::map<std::uint64_t, std::size_t> filled(const Args& a, const std::vector<Block>& base) {
  std::map<std::uint64_t, std::size_t> used;
  const int n = std::min(*a.out.count, a.out.capacity);
  const std::uint64_t* const arrays = reinterpret_cast<const std::uint64_t*>(&a.out);
  for (std::size_t i = 0; i < offsetof(TrackBuffer<R>, capacity) / 8; ++i) {
    for (const Block& b : base) { if (b.at == arrays[i]) { used[b.at] = b.data.size() / std::size_t(a.out.capacity) * std::size_t(n); } }
  }
  auto list = [&](const void* p, int count, std::size_t size) { used[reinterpret_cast<std::uint64_t>(p)] = std::size_t(count) * size; };
  list(a.tap.records, *a.tap.count, sizeof(StepRecord<R>));
  list(a.had.queue.items, *a.had.queue.cursor, sizeof(had::PendingInteraction<R>));
  list(a.had.emx_queue.items, *a.had.emx_queue.cursor, sizeof(had::PendingInteraction<R>));
  list(a.sec.entry, *a.sec.cursor, sizeof(unsigned int));
  list(a.sec.prev, *a.sec.cursor, sizeof(int));
  return used;
}

/// Bytes that changed behind the filled part of a list.
int behind(const Args& a, const std::vector<Block>& base) {
  const auto used = filled(a, base);
  int n = 0;
  for (const Block& b : base) {
    const auto it = used.find(b.at);
    if (it == used.end()) { continue; }
    for (std::size_t i = it->second; i < b.data.size(); ++i) { n += reinterpret_cast<const char*>(b.at)[i] != b.data[i]; }
  }
  return n;
}

/// How two steps differ: 0 not at all, 1 in last digits, 2 by more than 1e-9 of a number, 3 in what happened.
struct Difference {
  int level = 0;
  std::string first;
  double worst = 0;
  void note(int l, const char* what, double x, double y) {
    if (l <= level) { return; }
    level = l;
    char s[200];
    std::snprintf(s, sizeof s, "%s %.17g, host %.17g", what, x, y);
    first = s;
  }
  template <typename T> void same(const char* what, T x, T y) { if (x != y) { note(3, what, double(x), double(y)); } }
  void number(const char* what, double x, double y, double scale = 0) {
    if (std::memcmp(&x, &y, 8) == 0 || x == y) { return; }
    if (!std::isfinite(x) || !std::isfinite(y)) { note(3, what, x, y); return; }
    const double d = std::abs(x - y) / std::max({std::abs(x), std::abs(y), scale});
    worst = std::max(worst, d);
    note(d > 1e-9 ? 2 : 1, what, x, y);
  }
  void vector(const char* what, const Vec3<R>& x, const Vec3<R>& y) {
    const double s = std::sqrt(y.x * y.x + y.y * y.y + y.z * y.z);
    number(what, x.x, y.x, s); number(what, x.y, y.y, s); number(what, x.z, y.z, s);
  }
  void track(const TrackState<R>& x, const TrackState<R>& y) {
    same("species", int(x.species), int(y.species)); same("nuclide", x.ion_za, y.ion_za); same("volume", x.volume, y.volume);
    same("key", x.rng_key, y.rng_key); same("step number", x.step, y.step); same("parent", x.parent_key, y.parent_key);
    same("birth volume", x.vertex_volume, y.vertex_volume); same("creator", int(x.creator_process), int(y.creator_process));
    same("status", int(x.status), int(y.status)); same("flags", x.flags, y.flags); same("user word", x.user_data, y.user_data);
    number("energy", x.ekin, y.ekin); vector("position", x.pos, y.pos); vector("direction", x.dir, y.dir);
    number("msc_tlimit", x.msc_tlimit, y.msc_tlimit); number("msc_tlimitmin", x.msc_tlimitmin, y.msc_tlimitmin);
    number("ngp_left", x.ngp_left, y.ngp_left); number("ngp_prev_step", x.ngp_prev_step, y.ngp_prev_step);
    number("global time", x.global_time, y.global_time); number("local time", x.local_time, y.local_time);
    number("proper time", x.proper_time, y.proper_time); number("track length", x.track_length, y.track_length);
    vector("birth place", x.vertex_pos, y.vertex_pos); vector("birth direction", x.vertex_dir, y.vertex_dir);
    number("birth energy", x.vertex_ekin, y.vertex_ekin); number("weight", x.weight, y.weight);
    vector("polarization", x.polarization, y.polarization);
  }
  void step(const Step& x, const Step& y) {
    same("number of records", x.record.size(), y.record.size());
    same("number queued", x.queued.size(), y.queued.size());
    if (level == 3) { return; }
    for (std::size_t i = 0; i < x.record.size(); ++i) {
      const StepRecord<R>&p = x.record[i], &q = y.record[i];
      same("process", int(p.process), int(q.process)); same("step status", int(p.status), int(q.status));
      same("number of secondaries", p.n_secondaries, q.n_secondaries); same("alive", p.alive, q.alive);
      same("volume after", p.volume_post, q.volume_post); same("volume before", p.volume_pre, q.volume_pre);
      same("scorer", p.score_slot, q.score_slot); same("material", p.material, q.material); same("species", p.species, q.species);
      same("track", p.track_key, q.track_key); same("step number", p.step_index, q.step_index);
      number("energy before", p.ekin_pre, q.ekin_pre); number("energy after", p.ekin_post, q.ekin_post);
      number("deposit", p.edep, q.edep); number("length", p.length, q.length);
      vector("place after", {p.x, p.y, p.z}, {q.x, q.y, q.z});
    }
    same("number of tracks", x.tracks.size(), y.tracks.size());
    if (x.tracks.size() == y.tracks.size()) { for (std::size_t i = 0; i < x.tracks.size(); ++i) { track(x.tracks[i], y.tracks[i]); } }
    for (std::size_t i = 0; i < x.queued.size(); ++i) {
      const had::PendingInteraction<R>&p = x.queued[i], &q = y.queued[i];
      same("queued kind", int(p.kind), int(q.kind)); same("queued bucket", int(p.bucket), int(q.bucket));
      same("queued model", int(p.model), int(q.model)); same("queued species", int(p.species), int(q.species));
      same("queued volume", p.volume_pre, q.volume_pre); same("queued material", p.material, q.material);
      same("queued scorer", p.score_slot, q.score_slot); same("queued children", p.child_count, q.child_count);
      same("queued first in volume", p.first_in_volume, q.first_in_volume); same("queued status", int(p.status), int(q.status));
      track(p.track, q.track);
      number("queued energy before", p.ekin_pre, q.ekin_pre); number("queued deposit", p.edep, q.edep);
      number("queued length", p.true_length, q.true_length); number("queued safety", p.safety, q.safety);
      number("queued non-ionizing", p.non_ionizing, q.non_ionizing); number("queued cross section", p.xs_at_step_start, q.xs_at_step_start);
      vector("queued place before", p.pos_pre, q.pos_pre); vector("queued direction before", p.dir_pre, q.dir_pre);
    }
    number("score", x.score, y.score); number("carried away", x.carried, y.carried);
  }
};

/// The energy that a step's products do not account for: kinetic, so bindings and masses made or lost are in it.
double balance(double before, const Step& s) {
  double e = before - s.carried;
  for (const auto& t : s.tracks) { e -= t.ekin; }
  for (const auto& r : s.record) { e -= r.edep; }
  for (const auto& q : s.queued) { e -= q.track.ekin + q.edep; }
  return e;
}

void spoil(const std::string& how, Result& r) {
  if (how == "lost") { for (Step& s : r.step) { if (s.tracks.size() > 1) { s.tracks.pop_back(); return; } } }
  if (how == "energy") { for (Step& s : r.step) { if (!s.record.empty()) { s.record[0].edep += 60000; return; } } }
  if (how == "field") { for (Step& s : r.step) { if (!s.tracks.empty()) { s.tracks[0].local_time += 1e-6; return; } } }
  if (how == "place" || how == "end") { return; }
  if (how == "warp") { std::rotate(r.step.begin() + 64, r.step.begin() + 65, r.step.begin() + 96); return; }
  std::printf("FAIL: nothing to spoil this way\n");
  std::exit(2);
}

int main(int argc, char** argv) {
  std::string from, to, how;
  int list = 0;
  for (int i = 2; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "-from") { from = argv[i + 1]; } else if (o == "-to") { to = argv[i + 1]; }
    else if (o == "-list") { list = std::atoi(argv[i + 1]); } else if (o == "-spoil") { how = argv[i + 1]; }
  }
  if (argc < 4 || from.empty() == to.empty()) { std::printf("usage: test_step_replay_host <snapshot> -from <results> | -to <results>\n"); return 2; }
  std::FILE* snap = open(argv[1], "rb");
  std::FILE* res = open((from.empty() ? to : from).c_str(), from.empty() ? "wb" : "rb");
  if (get<std::uint64_t>(snap) != kMagic || get<std::uint64_t>(snap) != sizeof(Args)) { std::printf("FAIL: the snapshot is another build's\n"); return 2; }
  auto a = std::make_unique<Args>(get<Args>(snap));
  const std::vector<Block> base = get_blocks(snap);
  map_blocks(base);
  // The engine loaded this table itself, for a geometry whose heaviest element is lead. A reaction leaves heavier nuclei than its target, and Geant4 reads their
  // levels when they are asked for: bismuth, polonium, radium (docs/RISK.md V1277).
  for (const auto& [z, nucleus] : {std::pair{82, 208}, {83, 209}, {84, 210}, {88, 226}}) {
    if (data::find_manager(a->had.level_data, z, nucleus) < 0) { std::printf("FAIL: the engine has no levels of the nucleus Z=%d A=%d\n", z, nucleus); return 1; }
  }
  std::printf("  ok   the engine has the levels of nuclei above the heaviest element of the geometry, %d in all\n", a->had.level_data.n_managers);
  if (from.empty()) { put(res, kMagic); } else if (get<std::uint64_t>(res) != kMagic) { std::printf("FAIL: no results\n"); return 2; }
  int failed = 0, compared = 0;
  for (int k; (k = get<int>(snap)) >= 0;) {
    const std::vector<Block> input = get_blocks(snap);
    write(base);
    write(input);
    std::vector<double> before(kTracks);
    for (int i = 0; i < kTracks; ++i) { before[i] = a->in.ekin[i]; }
    launch(kKernels[k].species_index, *a);
    if (from.empty()) { put(res, k); put(res, changed(base)); continue; }
    const Result host = read(*a);
    std::set<std::uint64_t> stores, card_stores;
    for (const Block& b : changed(base)) { stores.insert(b.at); }
    if (get<int>(res) != k) { std::printf("FAIL: the results are of other kernels\n"); return 2; }
    const std::vector<Block> after = get_blocks(res);
    for (const Block& b : after) { card_stores.insert(b.at); }
    write(base);
    write(after);
    if (how == "place") {  // one store lands in a table
      for (const Block& b : base) { if (stores.count(b.at) == 0) { *reinterpret_cast<char*>(b.at) ^= 1; card_stores.insert(b.at); break; } }
    }
    if (how == "end") { a->out.ekin[*a->out.count + 3] = 1; }  // one track is written too far on
    Result card = read(*a);
    const int past_end = behind(*a, base);
    if (!how.empty()) { spoil(how, card); }

    int n[4] = {}, made = 0, queued = 0, outside = 0, wrong_track = 0;
    double low = 0, high = 0, worst = 0;
    std::map<std::string, int> what;
    std::map<int, int> processes;
    for (int i = 0; i < kTracks; ++i) {
      const double b = balance(before[i], host.step[i]);
      low = std::min(low, b); high = std::max(high, b);
      made += int(host.step[i].tracks.size());
      queued += int(host.step[i].queued.size());
      for (const auto& r : host.step[i].record) { ++processes[int(r.process)]; }
      wrong_track += card.step[i].record.size() + card.step[i].queued.size() != 1;
    }
    const double slack = 0.1 * (high - low) + 1e-6;
    for (int i = 0, shown = 0; i < kTracks; ++i) {
      Difference d;
      d.step(card.step[i], host.step[i]);
      ++n[d.level];
      if (d.level == 1) { worst = std::max(worst, d.worst); }
      const double b = balance(before[i], card.step[i]);
      if (!(b >= low - slack && b <= high + slack)) { ++outside; }
      if (d.level > 1) { ++what[d.first.substr(0, d.first.find_first_of("-0123456789") - 1)]; }
      if (d.level > 1 && shown < list) {
        const TrackState<R> none{};
        ++shown;
        TrackState<R> t = none;
        write(input);
        a->in.load(i, t);
        write(after);
        std::printf("    step %d, species %d, %.6g MeV in volume %d: %s\n", i, int(t.species), before[i], t.volume, d.first.c_str());
      }
    }
    int count_differs = 0;
    for (std::size_t i = 0; i < host.counts.size(); ++i) { count_differs += int(std::min(1000000ll, std::abs(host.counts[i] - card.counts[i]))); }
    double cells = 0;
    for (std::size_t i = 0; i < host.voxels.size(); ++i) { cells = std::max(cells, std::abs(host.voxels[i] - card.voxels[i]) / std::max(host.voxels[i], 1e-3)); }
    std::set<std::uint64_t> only_card;
    for (const std::uint64_t at : card_stores) { if (stores.count(at) == 0) { only_card.insert(at); } }
    const Reference ref = kReference[k];
    const int other = n[2] + n[3];
    std::string bad;
    if (card.lost != 0 || host.lost != 0 || wrong_track != 0) { bad += " tracks lost or not finite;"; }
    if (past_end != 0) { bad += " a store behind the end of a list;"; }
    if (!only_card.empty()) { bad += " a store where the host has none;"; }
    if (outside != 0) { bad += " an energy balance outside the host's;"; }
    if (count_differs > 50 * n[3]) { bad += " the counters;"; }
    if (n[3] == 0 && !(cells <= 1e-6)) { bad += " the score by cells;"; }
    std::string by_count;
    if (other > limit(ref.digits)) { by_count += " too many by digits;"; }
    if (n[3] > limit(ref.branch)) { by_count += " too many by what happened;"; }
    bad += by_count;
    if (made + queued == 0 || processes.size() + (queued != 0) < 2) { bad += " the steps do nothing;"; }
    std::printf("  %s %-15s same bits %5d, to 1e-9 %5d (worst %.1e), other by digits %4d (host itself %d, limit %d), by what happened %3d (%d, %d); "
                "%d tracks, %d queued, %zu processes%s\n", bad.empty() ? "ok  " : "FAIL", kKernels[k].name, n[0], n[1], worst, other, ref.digits,
                limit(ref.digits), n[3], ref.branch, limit(ref.branch), made, queued, processes.size(), bad.c_str());
    if (other != 0) {
      std::printf("       ");
      for (const auto& w : what) { std::printf(" %s %d;", w.first.c_str(), w.second); }
      std::printf("\n");
    }
    if (list != 0) {
      std::printf("        steps by process:");
      for (const auto& p : processes) { std::printf(" %d: %d;", p.first, p.second); }
      std::printf(" largest difference of a cell %.1e\n", cells);
    }
    if (ref.recount && !bad.empty() && bad == by_count) {
      std::printf("       RECOUNT: %s fails by its counts alone, and they were counted before its physics changed. Count the host against itself again:\n"
                  "       tools/recount_step_replay.sh, then judge; until then this is neither a pass nor a wrong kernel.\n", kKernels[k].name);
    }
    failed += !bad.empty();
    ++compared;
  }
  std::fclose(snap);
  if (std::fclose(res) != 0) { std::printf("FAIL: cannot write\n"); return 2; }
  if (!from.empty() && compared == 0) { std::printf("FAIL: no kernel was compared\n"); return 2; }
  if (!from.empty()) { std::printf("test_step_replay: %s, %d kernels\n", failed == 0 ? "OK" : "FAIL", compared); }
  return failed != 0;
}

#endif
