// P52 (docs/RISK.md V1064): whole steps of photons, `step_gamma` against the running QBBC's own G4SteppingManager with its
// general gamma process.
//
// `ref/settings/gamma_steps.cc` writes one line per step of photons of 30 keV to 1 GeV, and of the photons of their
// showers, in air, water and bone. Each is put into `step_gamma` here: the first number is the number of interaction
// lengths Geant4 had left, the others are the ones its interaction drew. Every step has to come out the same: the process, the
// length, the deposit, the photon after it and the secondaries.
//
// Usage: test_gamma_steps [oracle csv [metals]], without arguments both recordings (step_blocks.cuh). Host only.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "core/rng.cuh"
#include "data/materials.cuh"
#include "host/element_selectors_upload.cuh"
#include "host/g4data.cuh"
#include "host/hadronic_upload.cuh"
#include "physics/scene.cuh"
#include "physics/stepper.cuh"
#include "step_blocks.cuh"

using namespace g4gpu;
using real_t = double;

namespace {

struct Tape {
  std::uint64_t x = 0;
  double left = 0;
  int n = -1;
  int spare = -1;  ///< a number that only the port draws: the element, of a material of one
  __host__ __device__ real_t uniform() {
    if (n >= 0 && n == spare) {
      spare = -1;
      return 0.5;
    }
    if (n++ < 0) { return std::exp(-left); }
    x += 0x9E3779B97F4A7C15ull;
    std::uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (static_cast<double>(z >> 11) + 0.5) / 9007199254740992.0;
  }
};

struct Emitter {
  Vec3<real_t> pos{};
  int volume = 0, event = 0;
  unsigned int child_count = 0u;
  int last_secondary = -1;
  had::HadronicRefusalBooks books{};
  struct Sec { double e = 0; Vec3<real_t> d{}; } sec[4];
  __host__ __device__ int push(ParticleType, const Vec3<real_t>& d, real_t e, int, unsigned short = 0) {
    if (child_count < 4u) { sec[child_count] = {double(e), d}; }
    ++child_count;
    return 0;
  }
  __host__ __device__ int push_nucleus(int z, int a, const Vec3<real_t>& d, real_t e, int ev) {
    return push(particle_type_of_nucleus(z, a), d, e, ev, ion_za_of(z, a));
  }
};

double distance(const Vec3<real_t>& a, const Vec3<real_t>& b) {
  return std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}
double relative(double a, double b) { return std::fabs(a - b) / std::max(1e-300, std::max(std::fabs(a), std::fabs(b))); }

/// What the port reports where Geant4's step ended with `g4` (G4StepStatus: 0 the world's face, 1 a face, 3 the loss or
/// scattering, 4 an interaction). A track that dies in the step is fStopAndKill in the port, whatever Geant4 has.
bool same_status(StepStatus mine, int volume, int g4, bool died) {
  if (g4 == 0) { return mine == StepStatus::fGeomBoundary && volume == geom::kOutsideWorld; }  // the kernel makes it fWorldBoundary
  if (volume == geom::kOutsideWorld) { return false; }
  if (died) { return mine == StepStatus::fStopAndKill; }
  return mine == (g4 == 1 ? StepStatus::fGeomBoundary : g4 == 3 ? StepStatus::fAlongStepDoItProc : StepStatus::fPostStepDoItProc);
}

const char* name_of(ProcessId p) {
  switch (p) {
    case ProcessId::fTransportation: return "Transportation";
    case ProcessId::fCompton: return "compt";
    case ProcessId::fPhotoelectric: return "phot";
    case ProcessId::fRayleigh: return "Rayl";
    case ProcessId::fGammaConversion: return "conv";
    case ProcessId::fPhotoNuclear: return "photonNuclear";
    default: return "?";
  }
}

struct Tally { int n = 0, bad = 0; double worst = 0; int shown = 0; };

/// One recording: the first file, or with @p metals the second.
int replay(const std::string& path, bool metals) {
  const int show = std::getenv("STEPS_SHOW") != nullptr ? std::atoi(std::getenv("STEPS_SHOW")) : 2;
  auto blocks = std::make_unique<step_blocks::Blocks>();
  if (!blocks->build(metals)) { std::printf("FAIL: the materials\n"); return 1; }
  const data::Material<real_t>* mats = blocks->table.m;
  const int n_mats = blocks->table.count;
  auto elements_ = std::make_unique<em::EmElementSelectors<real_t>>();
  auto& elements = *elements_;
  int zs[data::kMaxMaterials * data::kMaxElements], nz = 0;
  for (int j = 0; j < n_mats; ++j) {
    const auto& m = mats[j];
    for (int i = 0; i < m.n_elements; ++i) {
      const int z = static_cast<int>(m.z[i] + 0.5);
      if (std::find(zs, zs + nz, z) == zs + nz) { zs[nz++] = z; }
    }
  }
  data::PhotoElectricTable<real_t> pe{};
  std::vector<real_t> pte, ptv;
  data::RayleighTable<real_t> rt{};
  std::vector<real_t> rte, rtv;
  if (!data::load_photoelectric<real_t>(host::g4emlow_subdir("epics2017/phot", "pe-cs-1.dat"), zs, nz, pe, pte, ptv)
      || !data::load_rayleigh<real_t>(host::g4emlow_subdir("epics2017/rayl", "re-cs-1.dat"), zs, nz, rt, rte, rtv)
      || !host::make_element_selectors<real_t>(mats, n_mats, real_t(0.7), elements)) {
    std::printf("FAIL: no Geant4 data\n");
    return 1;
  }
  pe.table_e = pte.data();
  pe.table_v = ptv.data();
  rt.table_e = rte.data();
  rt.table_v = rtv.data();
  auto ht_ = std::make_unique<host::EmExtraHostTables<real_t>>();
  auto& ht = *ht_;
  host::build_emextra_host_tables<real_t>(ht, mats, n_mats, true, &pe, &rt, true);
  if (!ht.gamma_ok || !ht.gg_ok) {
    std::printf("FAIL: no tables of the general process\n");
    return 1;
  }
  had::HadronicWiring<real_t> had{};
  had.emextra = ht.view();
  had.gamma_general = had::GammaGeneralProcess::kOn;
  had.photon_nuclear = true;

  Scene<real_t> scene{};
  scene.geometry = geom::Geometry<real_t>{blocks->vol, 4, 0};
  scene.materials = mats;
  scene.elements = &elements;
  scene.photoelectric = &pe;
  scene.rayleigh = &rt;
  scene.range_cut = real_t(0.7);

  std::ifstream in(path);
  std::string line;
  if (!std::getline(in, line)) {
    std::printf("FAIL: no %s\n", path.c_str());
    return 1;
  }
  std::map<std::string, Tally> tally;
  std::map<std::string, int> count;
  int steps = 0, wrong = 0;
  while (std::getline(in, line)) {
    std::vector<std::string> f;
    std::stringstream ss(line);
    for (std::string c; std::getline(ss, c, ',');) { f.push_back(c); }
    if (f.size() != 33) { continue; }
    auto v = [&](int i) { return std::strtod(f[i].c_str(), nullptr); };
    const bool face = f[3] == "1";
    TrackState<real_t> p{};
    p.species = ParticleType::kGamma;
    p.dir = Vec3<real_t>{v(7), v(8), v(9)};
    p.pos = Vec3<real_t>{v(4), v(5), v(6)};
    if (face) { p.pos = p.pos + geom::kPushDistance<real_t>() * p.dir; }
    p.ekin = v(2);
    p.volume = blocks->volume_of(f[1], v(4));
    p.begin(p.pos, p.dir, p.ekin, 0, 0u, ProcessId::fNotDefined, p.volume, 1);
    int behind = 0;  // born on a face, by a positron that came to rest there: it belongs to the volume it goes into
    if (!face && !(geom::step_to_boundary(scene.geometry, p.volume, p.pos, p.dir, behind) > 0)) { p.pos = p.pos + geom::kPushDistance<real_t>() * p.dir; }
    Tape t;
    t.x = (std::strtoull(f[0].c_str(), nullptr, 10) * 8 + 4) * 0x9E3779B97F4A7C15ull ^ 0x5252525252525252ull;
    t.left = v(10);
    // The first number after the lengths' chooses the process. Geant4 then draws none for the element where there is one only.
    if (mats[scene.geometry.volumes[p.volume].material].n_elements == 1 && f[12] != "compt" && f[12] != "Transportation") { t.spare = 1; }
    Emitter em_;
    StepReport<real_t> r;
    real_t deposit = 0;
    const bool alive = step_gamma(scene, p, t, em_, deposit, r, vis::no_capture(), &had);
    ++steps;
    const std::string mine = name_of(r.process);
    ++count[f[12]];
    int n_sec = std::atoi(f[23].c_str());
    double dep = v(14);
    double e1 = v(24);
    if (f[12] == "compt" && n_sec == 1 && e1 < em::kElectronTrackingCut<real_t>()) {  // V1063: its one step leaves everything here
      dep += e1;
      n_sec = 0;
    }

    std::string what;
    double size = 0;
    auto check = [&](const std::string& name, double d, double limit) {
      Tally& y = tally[name];
      ++y.n;
      if (d <= limit) { y.worst = std::max(y.worst, d); return; }
      ++y.bad;
      if (what.empty()) { what = name; size = d; }
    };
    check("process", mine == f[12] ? 0 : 1, 0);
    if (f[12] != "photonNuclear") {  // refused here, this test has no queue for it
      check(v(32) == 0 ? "status, left the world" : "status", same_status(r.status, p.volume, std::atoi(f[32].c_str()), false) ? 0 : 1, 0);
    }
    check("length (relative)", std::fabs(r.true_length - v(13)) / std::max(1.0, v(13)), 3e-7);
    check("position (mm)", distance(p.pos, Vec3<real_t>{v(16), v(17), v(18)}), 1e-6);
    if (f[12] != "photonNuclear") {
      check(f[12] + ": deposit (MeV)", std::fabs(deposit - dep), 1e-9 * std::max(1.0, v(2)));
      if (f[12] != "Transportation") {
        check(f[12] + ": energy after", relative(alive ? p.ekin : 0, v(15)), 1e-9);
        if (v(15) > 0) { check(f[12] + ": direction", distance(p.dir, Vec3<real_t>{v(19), v(20), v(21)}), 1e-7); }
      }
      check(f[12] + ": secondaries", em_.child_count == static_cast<unsigned int>(n_sec) ? 0 : 1, 0);
      for (int i = 0; i < std::min(n_sec, 2); ++i) {
        check(f[12] + ": secondary energy", relative(em_.sec[i].e, v(24 + 4 * i)), 1e-9);
        check(f[12] + ": secondary direction", distance(em_.sec[i].d, Vec3<real_t>{v(25 + 4 * i), v(26 + 4 * i), v(27 + 4 * i)}), 1e-7);
      }
    }
    if (what.empty()) { continue; }
    ++wrong;
    Tally& y = tally[what];
    if (y.shown++ < show) {
      std::printf("  %s (%.2g): step %s %s %.9g MeV face %d; Geant4 %s t %.9g dep %.9g E %.9g draws %s secondaries %s %.9g\n"
                  "      port %s t %.9g dep %.9g E %.9g draws %d secondaries %u %.9g\n",
                  what.c_str(), size, f[0].c_str(), f[1].c_str(), v(2), face, f[12].c_str(), v(13), v(14), v(15), f[22].c_str(),
                  f[23].c_str(), v(24), mine.c_str(), r.true_length, deposit, alive ? p.ekin : 0, t.n, em_.child_count, em_.sec[0].e);
    }
  }
  for (const auto& kv : tally) {
    std::printf("%s %-28s %6d compared, %5d differ, the others within %.1e\n", kv.second.bad == 0 ? "pass" : "FAIL", kv.first.c_str(),
                kv.second.n, kv.second.bad, kv.second.worst);
  }
  const bool ok = steps > 50000 && wrong == 0 && count["compt"] > 0 && count["conv"] > 0 && count["phot"] > 0 && count["Rayl"] > 0;
  std::printf("%s: %d steps, %d not Geant4's\n", ok ? "PASS" : "FAIL", steps, wrong);
  return ok ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc > 1) { return replay(argv[1], argc > 2 && std::string(argv[2]) == "metals"); }
  std::printf("water, bone\n");
  int bad = replay("ref/oracle/gamma_steps.csv", false);
  std::printf("lead, aluminium, polyethylene\n");
  bad += replay("ref/oracle/gamma_steps_metals.csv", true);
  std::printf("%s\n", bad == 0 ? "PASS" : "FAIL");
  return bad == 0 ? 0 : 1;
}
