// P52 (docs/RISK.md V1064): whole steps of e- and e+, `step_lepton` against the running QBBC's own G4SteppingManager.
//
// `ref/settings/lepton_steps.cc` writes one line per step of showers from 1 GeV to 50 keV in air, water and bone: the
// state before it, and where, with what energy and with which secondaries it ended. Each is put into `step_lepton` here
// with the same random numbers, so every step has to come out the same: the process that ended it, its length, its
// deposit, the position with the lateral displacement, the direction, the secondaries, and Urban's state for the next.
//
// Geant4 scatters before it loses energy and the port after, so the numbers come in one stream per part of a step. The
// port's part is told by the functions that draw, specialised below for the Tape of this test; the first numbers are the
// numbers of interaction lengths Geant4 had.
//
// Usage: test_lepton_steps [oracle csv]. Host only.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "core/rng.cuh"
#include "data/materials.cuh"
#include "host/element_selectors_upload.cuh"
#include "host/pe_upload.cuh"
#include "physics/em/hadron_range.cuh"
#include "physics/em/lepton_lambda.cuh"
#include "physics/scene.cuh"
#include "physics/stepper.cuh"

using namespace g4gpu;
using real_t = double;

namespace {

enum Part : int { kLengths = 0, kLimit = 1, kScatter = 2, kLoss = 3, kPost = 4 };

struct Tape {
  std::uint64_t step = 0, x = 0;
  Part part = kLengths;
  double left[4] = {};
  int n[5] = {};
  __host__ __device__ void start(Part p) {
    part = p;
    x = (step * 8 + p) * 0x9E3779B97F4A7C15ull ^ 0x5252525252525252ull;
  }
  __host__ __device__ real_t uniform() {
    const int i = n[part]++;
    if (part == kLengths) { return i < 4 ? std::exp(-left[i]) : 0.5; }
    x += 0x9E3779B97F4A7C15ull;
    std::uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (static_cast<double>(z >> 11) + 0.5) / 9007199254740992.0;
  }
};
/// The same numbers under another type, for the general form of a function specialised for Tape.
struct SubTape {
  Tape* t;
  __host__ __device__ real_t uniform() { return t->uniform(); }
};
}  // namespace

namespace g4gpu::em {
template <>
__host__ __device__ inline double urban_step_limit<double, Tape>(const UrbanCoeffs<double>& c, double lambda0, double kinetic,
                                                                 double range, double safety, double t_path, bool is_positron, Tape& rng,
                                                                 double& tlimit_base, double& tlimitmin) {
  rng.start(kLimit);
  SubTape s{&rng};
  const double r = urban_step_limit(c, lambda0, kinetic, range, safety, t_path, is_positron, s, tlimit_base, tlimitmin);
  rng.start(kPost);
  return r;
}
template <>
__host__ __device__ inline double sample_fluctuation<double, Tape>(const data::Material<double>& m, const ParticleDef<double>& pd,
                                                                   double kinetic, double tcut, double tmax, double length,
                                                                   double mean_loss, double charge_square, Tape& rng) {
  rng.start(kLoss);
  SubTape s{&rng};
  const double r = sample_fluctuation(m, pd, kinetic, tcut, tmax, length, mean_loss, charge_square, s);
  rng.start(kPost);
  return r;
}
template <>
__host__ __device__ inline MscResult<double> urban_sample_scattering<double, Tape>(
    const data::Material<double>& m, const UrbanCoeffs<double>& c, double lambda0, const Vec3<double>& old_dir, double t_path,
    double z_path, double kinetic, double current_kinetic, bool lat_displacement, bool is_positron, Tape& rng, double lambda_end,
    double t_small) {
  rng.start(kScatter);
  SubTape s{&rng};
  const auto r = urban_sample_scattering(m, c, lambda0, old_dir, t_path, z_path, kinetic, current_kinetic, lat_displacement,
                                         is_positron, s, lambda_end, t_small);
  rng.start(kPost);
  return r;
}
template <>
__host__ __device__ WentzelScatterResult<double> wv_lepton_scatter<double, Tape>(
    const data::Material<double>& m, const ParticleDef<double>& pd, ParticleType type, const WentzelMscState<double>& st,
    const WentzelElementXs<double>& els, double cut, double cos_theta_lim, const Vec3<double>& old_dir, bool lat_displacement,
    Tape& rng) {
  rng.start(kScatter);
  SubTape s{&rng};
  const auto r = wv_lepton_scatter(m, pd, type, st, els, cut, cos_theta_lim, old_dir, lat_displacement, s);
  rng.start(kPost);
  return r;
}
}  // namespace g4gpu::em

namespace {

struct Emitter {
  Vec3<real_t> pos{};
  int volume = 0, event = 0;
  unsigned int child_count = 0u;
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

/// The process of the port's report in Geant4's names.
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
    case ProcessId::fAnnihilation: return "annihil";
    case ProcessId::fBremsstrahlung: return "eBrem";
    case ProcessId::fIonisation: return "eIoni";
    case ProcessId::fCoulombScattering: return "CoulombScat";
    case ProcessId::fMultipleScattering: return "msc";
    default: return "?";
  }
}

struct Tally { int n = 0, bad = 0; double worst = 0; int shown = 0; };

}  // namespace

int main(int argc, char** argv) {
  const std::string path = argc > 1 ? argv[1] : "ref/oracle/lepton_steps.csv";
  const int show = std::getenv("STEPS_SHOW") != nullptr ? std::atoi(std::getenv("STEPS_SHOW")) : 2;
  static data::Material<real_t> mats[data::kNumMaterials];
  data::build_b1_materials<real_t>(mats);
  static data::SBTableSet<real_t> sb{};
  static data::BremsTable<real_t> bt;
  static em::RangeTable<real_t> rt;
  static em::EmElementSelectors<real_t> elements;
  auto urban = std::make_unique<em::UrbanTable<real_t>>();
  auto wv = std::make_unique<em::WentzelLeptonTable<real_t>>();
  auto lt = std::make_unique<em::LeptonLambdaTables<real_t>>();
  int zs[data::kNumMaterials * data::kMaxElements], nz = 0;
  for (const auto& m : mats) { for (int i = 0; i < m.n_elements; ++i) { zs[nz++] = static_cast<int>(m.z[i] + 0.5); } }
  if (!data::load_sb_tables<real_t>(host::default_sb_dir(), zs, nz, sb)
      || !host::make_element_selectors<real_t>(mats, data::kNumMaterials, real_t(0.7), elements)
      || !em::build_lepton_lambda_tables<real_t>(mats, data::kNumMaterials, sb, real_t(0.7), *lt)) {
    std::printf("FAIL: no Geant4 data\n");
    return 1;
  }
  data::build_brems_tables<real_t>(mats, sb, bt);
  em::build_range_table<real_t>(mats, rt, &sb);
  em::build_urban_table<real_t>(mats, data::kNumMaterials, *urban);
  em::build_wentzel_lepton_table<real_t>(mats, data::kNumMaterials, *wv);

  geom::Volume<real_t> vol[4] = {
      {{geom::SolidType::kBox, {3000, 1000, 1000}}, geom::make_translation<real_t>({0, 0, 0}), 0, data::kAir, 0},
      {{geom::SolidType::kBox, {100, 100, 50}}, geom::make_translation<real_t>({0, 0, 50}), 1, data::kWater, 0},
      {{geom::SolidType::kBox, {100, 100, 15}}, geom::make_translation<real_t>({0, 0, 115}), 1, data::kBoneCompact, 0},
      {{geom::SolidType::kBox, {700, 700, 700}}, geom::make_translation<real_t>({2000, 0, 0}), 1, data::kWater, 0}};
  Scene<real_t> scene{};
  scene.geometry = geom::Geometry<real_t>{vol, 4, 0};
  scene.materials = mats;
  scene.elements = &elements;
  scene.range_table = &rt;
  scene.brems = &bt;
  scene.sb = &sb;
  scene.msc = urban.get();
  scene.wv_lepton = wv.get();
  scene.lepton_lambda = lt.get();
  scene.range_cut = real_t(0.7);

  std::ifstream in(path);
  std::string line;
  if (!std::getline(in, line)) {
    std::printf("FAIL: no %s\n", path.c_str());
    return 1;
  }
  std::map<std::string, Tally> tally;
  int steps = 0, wrong = 0;
  while (std::getline(in, line)) {
    std::vector<std::string> f;
    std::stringstream ss(line);
    for (std::string c; std::getline(ss, c, ',');) { f.push_back(c); }
    if (f.size() != 51) { continue; }
    auto v = [&](int i) { return std::strtod(f[i].c_str(), nullptr); };
    const bool positron = f[1] == "e+", face = f[4] == "1";
    const double e = v(3);
    TrackState<real_t> p{};
    p.species = positron ? ParticleType::kPositron : ParticleType::kElectron;
    p.dir = Vec3<real_t>{v(8), v(9), v(10)};
    p.pos = Vec3<real_t>{v(5), v(6), v(7)};
    if (face) { p.pos = p.pos + geom::kPushDistance<real_t>() * p.dir; }
    p.ekin = e;
    p.volume = f[2] == "G4_AIR" ? 0 : (f[2] == "G4_BONE_COMPACT_ICRU" ? 2 : (v(5) > 1000 ? 3 : 1));
    p.begin(p.pos, p.dir, p.ekin, 0, 0u, ProcessId::fNotDefined, p.volume, 1);
    p.msc_tlimit = face ? 0 : v(19);
    p.msc_tlimitmin = v(20);
    Tape t;
    t.step = std::strtoull(f[0].c_str(), nullptr, 10);
    int k = 0;
    for (int i : {11, 13, 15, 17}) { if (v(i) >= 0) { t.left[k++] = v(i); } }
    Emitter em_;
    StepReport<real_t> r;
    real_t deposit = 0;
    step_lepton(scene, p, positron, t, em_, deposit, r);
    ++steps;

    // A positron at rest annihilates in the same call of the port and in the next step of Geant4; what is left below 1 keV
    // after an interaction is deposited at once, where Geant4 takes one more step for it.
    // An electron of 1 keV or less leaves all it has in the volume it is in: with or without that last step of nanometres.
    double e_post = v(31), dep = v(30);
    const int n_sec = std::atoi(f[42].c_str());
    if (positron && e_post == 0 && f[27] != "annihil") { em_.child_count -= 2u; }
    const bool left_over = e_post > 0 && e_post < em::kElectronTrackingCut<real_t>();
    if (left_over) { dep += e_post; e_post = 0; }
    if (f[27] == "annihil") { p.ekin = 0; e_post = 0; }  // the track ends there
    const bool below = e <= em::kElectronTrackingCut<real_t>();
    if (below || p.ekin < em::kElectronTrackingCut<real_t>()) { p.ekin = 0; }

    std::string what;
    double size = 0;
    auto check = [&](const char* name, double d, double limit) {
      Tally& y = tally[name];
      ++y.n;
      if (d <= limit) { y.worst = std::max(y.worst, d); return; }
      ++y.bad;
      if (what.empty()) { what = name; size = d; }
    };
    // Stopping, the port names what it did last; Geant4 names what limited the step.
    const std::string mine = name_of(r.process);
    if (below) {
      check("energy lost", relative(deposit, dep), 1e-12);
      continue;
    }
    check("process", mine == f[27] ? 0 : 1, 0);
    check(v(28) == 0 ? "status, left the world" : "status", same_status(r.status, p.volume, std::atoi(f[28].c_str()), e_post == 0 && f[27] != "annihil") ? 0 : 1, 0);
    check("draws, step limit", t.n[kLimit] == std::atoi(f[38].c_str()) ? 0 : 1, 0);
    check("true length", relative(r.true_length, v(29)), 1e-7);
    check("energy lost", std::fabs(deposit - dep) / std::max(dep, 1e-3), 1e-6);
    check("energy after", relative(p.ekin, e_post), 1e-7);
    check("position (mm)", distance(p.pos, Vec3<real_t>{v(32), v(33), v(34)}), 3e-7);
    if (e_post > 0) { check("direction", distance(p.dir, Vec3<real_t>{v(35), v(36), v(37)}), 1e-7); }
    check("secondaries", em_.child_count == static_cast<unsigned int>(n_sec) ? 0 : 1, 0);
    for (int i = 0; i < std::min(n_sec, 2); ++i) {
      check("secondary energy", relative(em_.sec[i].e, v(43 + 4 * i)), 1e-7);
      check("secondary direction", distance(em_.sec[i].d, Vec3<real_t>{v(44 + 4 * i), v(45 + 4 * i), v(46 + 4 * i)}), 1e-7);
    }
    if (r.process != ProcessId::fTransportation && e_post > 0 && e <= 100) {
      check("Urban's range for the next", relative(p.msc_tlimit, v(22)), 1e-7);
      check("Urban's smallest limit", relative(p.msc_tlimitmin, v(23)), 1e-7);
    }
    if (what.empty()) { continue; }
    ++wrong;
    Tally& y = tally[what];
    if (y.shown++ < show) {
      std::printf("  %s (%.2g): step %s %s %s %.6g MeV face %d; Geant4 %s t %.9g dep %.9g E %.9g at %.9g %.9g %.9g draws %s/%s/%s/%s tl %.6g -> %.6g safety %.6g range %.6g doverra %.4g\n"
                  "      port %s t %.9g dep %.9g E %.9g at %.9g %.9g %.9g draws %d/%d/%d/%d tl %.6g\n",
                  what.c_str(), size, f[0].c_str(), f[1].c_str(), f[2].c_str(), e, face, f[27].c_str(), v(29), v(30), v(31), v(32),
                  v(33), v(34), f[38].c_str(), f[39].c_str(), f[40].c_str(), f[41].c_str(), v(19), v(22), v(21), v(24),
                  urban->coeffs[r.material].doverra, mine.c_str(), r.true_length, deposit, p.ekin, p.pos.x, p.pos.y, p.pos.z,
                  t.n[kLimit], t.n[kScatter], t.n[kLoss], t.n[kPost], p.msc_tlimit);
    }
  }
  for (const auto& kv : tally) {
    std::printf("%s %-28s %6d compared, %5d differ, the others within %.1e\n", kv.second.bad == 0 ? "pass" : "FAIL", kv.first.c_str(),
                kv.second.n, kv.second.bad, kv.second.worst);
  }
  const bool ok = steps > 10000 && wrong == 0;
  std::printf("%s: %d steps, %d not Geant4's\n", ok ? "PASS" : "FAIL", steps, wrong);
  return ok ? 0 : 1;
}
