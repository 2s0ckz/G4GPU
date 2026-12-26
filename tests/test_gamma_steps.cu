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
#include "solid_scene.cuh"
#include "step_blocks.cuh"
#include "step_ends.cuh"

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

/// The photon's tables for a list of materials, and the wiring with the general process.
struct Photons {
  std::unique_ptr<data::HostTable<em::EmElementSelectors<real_t>>> elements_;
  data::PhotoElectricTable<real_t> pe{};
  data::RayleighTable<real_t> rt{};
  std::vector<real_t> pte, ptv, rte, rtv;
  std::unique_ptr<host::EmExtraHostTables<real_t>> ht_;
  had::HadronicWiring<real_t> had{};
  Scene<real_t> scene{};

  bool build(const data::Material<real_t>* mats, int n_mats) {
    elements_ = std::make_unique<data::HostTable<em::EmElementSelectors<real_t>>>(n_mats);
    auto& elements = **elements_;
    int zs[16 * data::kMaxElements], nz = 0;
    for (int j = 0; j < n_mats; ++j) {
      const auto& m = mats[j];
      for (int i = 0; i < m.n_elements; ++i) {
        const int z = static_cast<int>(m.z[i] + 0.5);
        if (std::find(zs, zs + nz, z) == zs + nz) { zs[nz++] = z; }
      }
    }
    if (!data::load_photoelectric<real_t>(host::g4emlow_subdir("epics2017/phot", "pe-cs-1.dat"), zs, nz, pe, pte, ptv)
        || !data::load_rayleigh<real_t>(host::g4emlow_subdir("epics2017/rayl", "re-cs-1.dat"), zs, nz, rt, rte, rtv)
        || !host::make_element_selectors<real_t>(mats, n_mats, elements)) {
      std::printf("FAIL: no Geant4 data\n");
      return false;
    }
    pe.table_e = pte.data();
    pe.table_v = ptv.data();
    rt.table_e = rte.data();
    rt.table_v = rtv.data();
    ht_ = std::make_unique<host::EmExtraHostTables<real_t>>();
    auto& ht = *ht_;
    host::build_emextra_host_tables<real_t>(ht, mats, n_mats, true, &pe, &rt, true);
    if (!ht.gamma_ok || !ht.gg_ok) {
      std::printf("FAIL: no tables of the general process\n");
      return false;
    }
    had.emextra = ht.view();
    had.gamma_general = had::GammaGeneralProcess::kOn;
    had.photon_nuclear = true;

    scene.materials = mats;
    scene.elements = &elements;
    scene.photoelectric = &pe;
    scene.rayleigh = &rt;
    return true;
  }
};

struct Tally { int n = 0, bad = 0; double worst = 0; int shown = 0; };

/// One recording: the first file, or with @p metals the second.
int replay(const std::string& path, bool metals) {
  const int show = std::getenv("STEPS_SHOW") != nullptr ? std::atoi(std::getenv("STEPS_SHOW")) : 2;
  auto blocks = std::make_unique<step_blocks::Blocks>();
  if (!blocks->build(metals)) { std::printf("FAIL: the materials\n"); return 1; }
  const data::Material<real_t>* mats = blocks->table.m;
  const int n_mats = blocks->table.count;
  Photons with;
  if (!with.build(mats, n_mats)) { return 1; }
  Scene<real_t>& scene = with.scene;
  const had::HadronicWiring<real_t>& had = with.had;
  scene.geometry = geom::Geometry<real_t>{blocks->vol, 4, 0};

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
      check(v(32) == 0 ? "status, left the world" : "status", step_ends::same_status(r.status, p.volume, std::atoi(f[32].c_str())) ? 0 : 1, 0);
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

/// An end of one of a photon's flights in the phantom: an interaction, or the way out.
struct End { ProcessId process; Vec3<real_t> pos, dir; double e, deposit; unsigned int secondaries; };

/// A photon through the phantom of solid_scene.cuh, cells of 20 mm of water and bone, until it leaves the phantom, dies or has interacted twenty times. A flight's number of
/// interaction lengths is drawn once and carried over the steps, whatever their number; the port draws it again at each, which is the same in distribution alone.
std::vector<End> flights(const Scene<real_t>& scene, const had::HadronicWiring<real_t>& had, TrackState<real_t> p, std::uint64_t photon, long& steps, long& at_equal, long& at_other) {
  std::vector<End> ends;
  const int phantom = p.volume;
  Tape t;
  const auto next_flight = [&] {
    t = Tape{};
    t.x = (photon * 64 + ends.size()) * 0x9E3779B97F4A7C15ull ^ 0x3C3C3C3C3C3C3C3Cull;
    t.n = 0;
    t.left = -std::log(t.uniform());
    t.n = -1;
  };
  next_flight();
  for (int n = 0; n < 2000; ++n) {
    double sigma = 0;
    for (double little = 1e-4; sigma == 0; little *= 0.01) {  // an interaction close by gives the cross section
      TrackState<real_t> q = p;
      Tape s;
      s.left = little;
      Emitter none;
      StepReport<real_t> r;
      real_t d = 0;
      step_gamma(scene, q, s, none, d, r, vis::no_capture(), &had);
      if (r.process != ProcessId::fTransportation) { sigma = little / r.true_length; }
      if (little < 1e-12) { return {}; }
    }
    Tape s = t;
    Emitter em_;
    StepReport<real_t> r;
    real_t deposit = 0;
    const int before = geom::material_at(scene.geometry, p.volume, p.pos);
    const bool alive = step_gamma(scene, p, s, em_, deposit, r, vis::no_capture(), &had);
    ++steps;
    if (r.process == ProcessId::fTransportation) {
      if (p.volume == phantom) {
        ++(geom::material_at(scene.geometry, p.volume, p.pos) == before ? at_equal : at_other);
        t.left -= sigma * r.true_length;
        continue;
      }
    }
    ends.push_back({r.process, p.pos, p.dir, alive ? p.ekin : 0, deposit, em_.child_count});
    if (!alive || p.volume != phantom || ends.size() == 20) { break; }
    next_flight();
  }
  return ends;
}

/// A photon crosses equal cells in one step where nobody scores them by cell, and stops at each wall where somebody does (docs/RISK.md V1244): the same flights.
int long_steps() {
  SolidScene of[2];
  of[0].build(false);
  of[1].build(true);
  Photons with;
  if (!with.build(of[0].flat.materials.m, of[0].flat.materials.count)) { return 1; }
  const Vec3<real_t> centre{step_solids::kApart * static_cast<double>(of[0].name.size() - 1), 0, 0};
  long steps[2] = {}, at_equal[2] = {}, at_other[2] = {}, ends = 0, other = 0;
  double worst = 0;
  std::map<std::string, int> count;
  for (std::uint64_t k = 0; k < 20000; ++k) {
    Tape u;
    u.x = k * 0x9E3779B97F4A7C15ull;
    u.n = 0;
    TrackState<real_t> p{};
    p.species = ParticleType::kGamma;
    const double c = 2 * u.uniform() - 1, s = std::sqrt(1 - c * c), f = 2 * 3.14159265358979 * u.uniform();
    p.dir = Vec3<real_t>{s * std::cos(f), s * std::sin(f), c};
    const auto in = [&] { return step_solids::kPhantom * (2 * u.uniform() - 1); };
    p.pos.x = centre.x + in(); p.pos.y = in(); p.pos.z = in();
    p.ekin = 0.03 * std::pow(1000., u.uniform());  // 30 keV to 30 MeV
    std::vector<End> got[2];
    for (int w = 0; w < 2; ++w) {
      with.scene.geometry = of[w].geometry();
      TrackState<real_t> q = p;
      q.volume = geom::locate(with.scene.geometry, q.pos);
      q.begin(q.pos, q.dir, q.ekin, 0, 0u, ProcessId::fNotDefined, q.volume, 1);
      if (of[w].flat.volumes[static_cast<std::size_t>(q.volume)].solid.type != geom::SolidType::kVoxelGrid) { std::printf("FAIL: photon %d does not begin in the phantom\n", static_cast<int>(k)); return 1; }
      got[w] = flights(with.scene, with.had, q, k, steps[w], at_equal[w], at_other[w]);
    }
    bool same = got[0].size() == got[1].size() && !got[0].empty();
    for (std::size_t i = 0; same && i < got[0].size(); ++i) {
      const End &a = got[0][i], &b = got[1][i];
      const double d = distance(a.pos, b.pos);
      same = a.process == b.process && a.secondaries == b.secondaries && d < 1e-5 && distance(a.dir, b.dir) < 1e-12 && relative(a.e, b.e) < 1e-12 && std::fabs(a.deposit - b.deposit) < 1e-12;
      if (same) { worst = std::max(worst, d); }
      ++ends;
      ++count[name_of(a.process)];
    }
    other += !same;
  }
  std::printf("  20000 photons of 30 keV to 30 MeV, %ld ends of flights: %ld photons with another flight, the ends within %.1e mm\n", ends, other, worst);
  for (const auto& kv : count) { std::printf("  %s %d\n", kv.first.c_str(), kv.second); }
  for (int w = 0; w < 2; ++w) {
    std::printf("  %-22s %ld steps; %ld ended at a wall to an equal cell, %ld to another material\n", w == 0 ? "nobody scores by cell:" : "scored by cell:", steps[w], at_equal[w], at_other[w]);
  }
  const bool ok = other == 0 && at_equal[0] == 0 && at_equal[1] > 1000 && at_other[0] == at_other[1] && at_other[0] > 1000 && count["compt"] > 1000 && count["phot"] > 1000 && count["conv"] > 100 && count["Rayl"] > 100;
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc > 1) { return replay(argv[1], argc > 2 && std::string(argv[2]) == "metals"); }
  std::printf("water, bone\n");
  int bad = replay("ref/oracle/gamma_steps.csv", false);
  std::printf("lead, aluminium, polyethylene\n");
  bad += replay("ref/oracle/gamma_steps_metals.csv", true);
  std::printf("in a phantom, long steps against a step for each cell\n");
  bad += long_steps();
  std::printf("%s\n", bad == 0 ? "PASS" : "FAIL");
  return bad == 0 ? 0 : 1;
}
