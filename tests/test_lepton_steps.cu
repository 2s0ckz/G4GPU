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
// Usage: test_lepton_steps [oracle csv [metals]], without arguments both recordings: water and bone, and with "metals" lead,
// aluminium and polyethylene (lepton_steps.exe <file> metals). A name with "solids" in it (lepton_steps.exe <file> solids,
// docs/RISK.md V1263) has solids of every kind in water, ref/settings/step_solids.hh; STEPS_ALONE=1 takes each of them alone in its world. Host only.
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
#include "g4/G4Box.hh"
#include "g4/G4Cons.hh"
#include "g4/G4Ellipsoid.hh"
#include "g4/G4EllipticalTube.hh"
#include "g4/G4IntersectionSolid.hh"
#include "g4/G4Orb.hh"
#include "g4/G4Para.hh"
#include "g4/G4PhysicalConstants.hh"
#include "g4/G4Polycone.hh"
#include "g4/G4Polyhedra.hh"
#include "g4/G4RotationMatrix.hh"
#include "g4/G4Sphere.hh"
#include "g4/G4SubtractionSolid.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4ThreeVector.hh"
#include "g4/G4Torus.hh"
#include "g4/G4Trd.hh"
#include "g4/G4Solids.hh"
#include "g4/G4Tubs.hh"
#include "g4/G4Trap.hh"
#include "g4/G4Tet.hh"
#include "g4/G4Hype.hh"
#include "g4/G4Paraboloid.hh"
#include "g4/G4EllipticalCone.hh"
#include "g4/G4UnionSolid.hh"
#include "host/element_selectors_upload.cuh"
#include "host/pe_upload.cuh"
#include "physics/em/hadron_range.cuh"
#include "physics/em/lepton_lambda.cuh"
#include "physics/scene.cuh"
#include "physics/stepper.cuh"
#include "step_blocks.cuh"
#include "step_ends.cuh"
#include "../ref/settings/step_solids.hh"

using namespace g4gpu;
using real_t = double;

namespace {

enum Part : int { kLengths = 0, kLimit = 1, kScatter = 2, kLoss = 3, kPost = 4 };

struct Tape {
  std::uint64_t step = 0, x = 0;
  Part part = kLengths;
  double left[4] = {};
  double distance = 1e30;  ///< to the next interaction, in Geant4's step (mm)
  mutable double handed = -1;  ///< the path Urban's limit was asked with
  int spare = -1;  ///< a number of the last part that only the port draws: the element, of a material of one
  int n[5] = {};
  __host__ __device__ void start(Part p) {
    part = p;
    x = (step * 8 + p) * 0x9E3779B97F4A7C15ull ^ 0x5252525252525252ull;
  }
  __host__ __device__ real_t uniform() {
    if (part == kPost && n[kPost] == spare) {
      spare = -1;
      return 0.5;
    }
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

/// Geant4 draws Urban's random limit only if the limit is shorter than the distance to the next interaction, and carries what
/// is left of that distance to the next step. The port draws the distance anew in every step, so it must not let the limit
/// know it (P64: 1.7% more photons in lead when it did), and hands over `max_step` alone. For one step to be Geant4's, the
/// distance is put in here; the engine has no such argument.
template <typename F>
__host__ __device__ inline double limit_with_distance(const Tape& t, double t_path, F limit) {
  t.handed = t_path;
  const double d = t.distance < t_path ? t.distance : t_path, r = limit(d);
  return r < d ? r : t_path;
}
}  // namespace

namespace g4gpu::em {
template <>
__host__ __device__ inline double urban_step_limit<double, Tape>(const UrbanCoeffs<double>& c, double lambda0, double kinetic,
                                                                 double range, double safety, double t_path, bool is_positron, Tape& rng,
                                                                 double& tlimit_base, double& tlimitmin) {
  rng.start(kLimit);
  SubTape s{&rng};
  const double r = limit_with_distance(rng, t_path, [&](double d) {
    return urban_step_limit(c, lambda0, kinetic, range, safety, d, is_positron, s, tlimit_base, tlimitmin);
  });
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
  EmitterBooks books{};  // nvcc compiles the device half of step_lepton too, which books what it refuses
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

/// The geometry of the third recording, "solids": air, then for each solid its box of water and the solid of bone in it.
struct SolidScene {
  g4::SolidPool pool;
  std::vector<geom::Volume<real_t>> vol;
  std::vector<std::string> name;
  geom::SolidStore<real_t> store{};

  void build() {
    const auto all = step_solids::make();
    vol.push_back({{geom::SolidType::kBox, {12000, 1000, 1000}}, geom::make_translation<real_t>({0, 0, 0}), 0, data::kAir, 0});
    name.push_back("air");
    for (std::size_t i = 0; i < all.size(); ++i) {
      const auto at = geom::make_translation<real_t>({step_solids::kApart * static_cast<double>(i), 0, 0});
      vol.push_back({{geom::SolidType::kBox, {step_solids::kHalf, step_solids::kHalf, step_solids::kHalf}}, at, 1, data::kWater, 0});
      name.push_back("beside " + all[i]->GetName());
      geom::Volume<real_t> v{};
      v.solid = pool.solids[all[i]->Build(pool)];
      v.xform = at;
      v.layer = 2;
      v.material = data::kBoneCompact;
      v.score_index = 0;
      vol.push_back(v);
      name.push_back("in " + all[i]->GetName());
    }
    store.solids = pool.solids.data();
    store.xforms = pool.xforms.data();
    store.aux = pool.aux.data();
    store.tri = pool.tri.data();
    store.bvh = pool.bvh.data();
  }
  int volume_of(const std::string& material, double x) const {
    return 1 + 2 * static_cast<int>(std::floor(x / step_solids::kApart + 0.5)) + (material == "G4_WATER" ? 0 : 1);
  }
};

/// One recording: the first file, or with @p metals the second.
int replay(const std::string& path, bool metals) {
  const bool solids = path.find("solids") != std::string::npos;  // docs/RISK.md V1263
  SolidScene other;
  if (solids) { other.build(); }
  const bool cold = path.find("cold") != std::string::npos;  // below 1 keV (docs/RISK.md V1078)
  int low = 0, low_crossed = 0;
  const int show = std::getenv("STEPS_SHOW") != nullptr ? std::atoi(std::getenv("STEPS_SHOW")) : 2;
  auto blocks = std::make_unique<step_blocks::Blocks>();
  if (!blocks->build(metals)) { std::printf("FAIL: the materials\n"); return 1; }
  const data::Material<real_t>* mats = blocks->table.m;
  const int n_mats = blocks->table.count;
  auto sb_ = std::make_unique<data::SBTableSet<real_t>>();
  data::HostTable<data::BremsTable<real_t>> bt_(n_mats);
  data::HostTable<em::RangeTable<real_t>> rt_(n_mats);
  data::HostTable<em::EmElementSelectors<real_t>> elements_(n_mats);
  auto &sb = *sb_;
  auto &bt = *bt_;
  auto &rt = *rt_;
  auto &elements = *elements_;
  data::HostTable<em::UrbanTable<real_t>> urban(n_mats);
  data::HostTable<em::WentzelLeptonTable<real_t>> wv(n_mats);
  data::HostTable<em::LeptonLambdaTables<real_t>> lt(n_mats);
  int zs[16 * data::kMaxElements], nz = 0;
  for (int j = 0; j < n_mats; ++j) { const auto& m = mats[j]; for (int i = 0; i < m.n_elements; ++i) { zs[nz++] = static_cast<int>(m.z[i] + 0.5); } }
  if (!data::load_sb_tables<real_t>(host::default_sb_dir(), zs, nz, sb)
      || !host::make_element_selectors<real_t>(mats, n_mats, elements)
      || !em::build_lepton_lambda_tables<real_t>(mats, n_mats, sb, *lt)) {
    std::printf("FAIL: no Geant4 data\n");
    return 1;
  }
  data::build_brems_tables<real_t>(mats, sb, bt, n_mats);
  em::build_range_table<real_t>(mats, rt, &sb, n_mats);
  em::build_urban_table<real_t>(mats, n_mats, *urban);
  em::build_wentzel_lepton_table<real_t>(mats, n_mats, *wv);

  Scene<real_t> scene{};
  scene.geometry = geom::Geometry<real_t>{blocks->vol, 4, 0};
  if (solids) { scene.geometry = geom::Geometry<real_t>{other.vol.data(), static_cast<int>(other.vol.size()), 0, other.store}; }
  geom::Volume<real_t> few[3]{};
  const bool alone = solids && std::getenv("STEPS_ALONE") != nullptr;
  if (alone) { scene.geometry.volumes = few; scene.geometry.n_volumes = 3; }
  scene.materials = mats;
  scene.elements = &elements;
  scene.range_table = &rt;
  scene.brems = &bt;
  scene.sb = &sb;
  scene.msc = urban.get();
  scene.wv_lepton = wv.get();
  scene.lepton_lambda = lt.get();

  std::ifstream in(path);
  std::string line;
  if (!std::getline(in, line)) {
    std::printf("FAIL: no %s\n", path.c_str());
    return 1;
  }
  const auto rests = step_ends::read_rests();
  std::map<std::string, Tally> tally;
  int steps = 0, wrong = 0, beyond = 0, turned = 0, kept_wrong = 0, carried = 0;
  struct { unsigned long long step = 0; std::string who; real_t kept[4] = {}; } last;
  while (std::getline(in, line)) {
    std::vector<std::string> f;
    std::stringstream ss(line);
    for (std::string c; std::getline(ss, c, ',');) { f.push_back(c); }
    if (f.size() != 51 && f.size() != 55) { continue; }  // the older recordings have no energies kept
    auto v = [&](int i) { return std::strtod(f[i].c_str(), nullptr); };
    const bool positron = f[1] == "e+", face = f[4] == "1";
    const double e = v(3);
    TrackState<real_t> p{};
    p.species = positron ? ParticleType::kPositron : ParticleType::kElectron;
    p.dir = Vec3<real_t>{v(8), v(9), v(10)};
    p.pos = Vec3<real_t>{v(5), v(6), v(7)};
    if (face) { p.pos = p.pos + geom::kPushDistance<real_t>() * p.dir; }
    p.ekin = e;
    p.volume = solids ? other.volume_of(f[2], v(5)) : blocks->volume_of(f[2], v(5));
    const int began_in = p.volume;
    if (alone) {  // STEPS_ALONE=1: what is wrong with this solid itself, and not with another one far away
      const int pair = 1 + 2 * ((began_in - 1) / 2);
      const geom::Volume<real_t> three[3] = {other.vol[0], other.vol[pair], other.vol[pair + 1]};
      std::copy(three, three + 3, few);
      p.volume = 1 + (began_in - pair);
    }
    // Scattering at a round face can turn a track back: Geant4 then takes one step of no length in the volume beyond, while the port asks for the volume after
    // the turn and is never there (P52). A step that the port cannot begin is left out, and counted.
    if (solids && face && geom::locate(scene.geometry, p.pos) != p.volume) { ++turned; continue; }
    p.begin(p.pos, p.dir, p.ekin, 0, 0u, ProcessId::fNotDefined, p.volume, 1);
    p.msc_tlimit = face ? 0 : v(19);
    p.msc_tlimitmin = v(20);
    if (f.size() == 55) {
      const double kept[4] = {v(51), v(52), v(53), v(54)};
      p.mfp_lepton_ioni() = kept[0];
      p.mfp_brem() = kept[1];
      p.mfp_annihil() = kept[2] > 0 ? kept[2] : -1;
      p.mfp_lepton_coulomb() = kept[3];
      // What the port kept at the end of the line before, if that was the step before of the same track;
      // into another material nothing may come along.
      if (std::strtoull(f[0].c_str(), nullptr, 10) == last.step + 1 && f[1] == last.who) {
        for (int i = 0; i < 4; ++i) {
          Tally& y = tally[i == 0 ? "energy kept, eIoni" : i == 1 ? "energy kept, eBrem" : i == 2 ? "energy kept, annihil" : "energy kept, CoulombScat"];
          const double d = relative(std::max(last.kept[i], 0.0), kept[i]);
          ++y.n;
          carried += kept[i] > 0;
          if (d <= 1e-7) { y.worst = std::max(y.worst, d); continue; }
          ++y.bad;
          ++kept_wrong;
        }
      }
      last.step = 0;
    }
    Tape t;
    t.step = std::strtoull(f[0].c_str(), nullptr, 10);
    int k = 0;
    for (int i : {11, 13, 15, 17}) { if (v(i) >= 0) { t.left[k++] = v(i); t.distance = std::min(t.distance, v(i) * v(i + 1)); } }
    // One number after the rejection's. Geant4 draws none for the element where there is one element only.
    if (mats[scene.geometry.volumes[p.volume].material].n_elements == 1 && f[27] == "eBrem") { t.spare = 1; }
    Emitter em_;
    StepReport<real_t> r;
    real_t deposit = 0;
    TrackState<real_t> far = p;
    const bool alive = step_lepton(scene, p, positron, t, em_, deposit, r);
    const bool stopped = alive && !(p.ekin > 0);
    last = {t.step, f[1], {p.mfp_lepton_ioni(), p.mfp_brem(), p.mfp_annihil(), p.mfp_lepton_coulomb()}};
    double handed_far = -1;
    if (t.handed >= 0) {  // the same step with every interaction far away
      Tape u;
      u.step = t.step;
      for (double& l : u.left) { l = 500; }
      Emitter none;
      StepReport<real_t> rest;
      real_t nothing = 0;
      step_lepton(scene, far, positron, u, none, nothing, rest);
      handed_far = u.handed;
    }
    ++steps;

    double e_post = v(31);
    low += e < em::kElectronTrackingCut<real_t>();
    low_crossed += e < em::kElectronTrackingCut<real_t>() && f[27] == "Transportation";
    const double dep = v(30);
    const int n_sec = std::atoi(f[42].c_str());
    // An annihilation with no products did not happen: it was rejected, or the loss had taken all the energy.
    const bool ends = f[27] == "annihil" && n_sec > 0, lives = !ends && v(31) > 0, still = !ends && v(31) == 0;
    if (ends) { p.ekin = 0; e_post = 0; }  // the track ends there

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
    // Geant4 asks for the safety only as far as the step could go (G4VoxelSafety, maxLength), and a volume further away may be
    // left out of it. In a gas that can decide whether the electron is far from any face, and so whether it is displaced.
    // The other way round too: with daughters in its volume Geant4's safety is no more than the distance to the edge of the voxel
    // (G4VoxelNavigation::ComputeVoxelSafety), here the plane x = -1000 of the world.
    if (relative(v(21), r.safety) > 1e-6 && t.n[kScatter] != std::atoi(f[39].c_str())) {
      ++beyond;
      // Here every solid has its water around it and nothing else in reach, so that is no excuse.
      if (solids) { check(("solid: " + other.name[began_in]).c_str(), 1, 0); ++wrong; }
      continue;
    }
    check("process", mine == f[27] ? 0 : 1, 0);
    check(v(28) == 0 ? "status, left the world" : "status", step_ends::same_status(r.status, p.volume, std::atoi(f[28].c_str())) ? 0 : 1, 0);
    // The recording has no track status: of stops.csv, a positron without energy is fStopButAlive and an electron is fStopAndKill.
    if (p.volume != geom::kOutsideWorld) {
      check(still ? "track status, stopped" : "track status", alive == (lives || (positron && !ends)) && stopped == (positron && !ends && !lives) ? 0 : 1, 0);
    }
    if (stopped) {
      p.advance(r.true_length, e, units::electron_mass_c2<real_t>());  // as the kernel does
      const char* unfit = step_ends::unfit_to_wait(p);
      check(unfit != nullptr ? unfit : "stopped: fit to wait", unfit != nullptr ? 1 : 0, 0);
      Philox<real_t> own(static_cast<unsigned int>(t.step), 1u, 0xB19Du);
      Emitter made;
      StepReport<real_t> last_one;
      real_t nothing = 0;
      const bool more = step_lepton(scene, p, positron, own, made, nothing, last_one);
      const char* differs = step_ends::rest_differs(rests.at("e+"), last_one, more, false, made.child_count, nothing);
      if (differs == nullptr && (made.child_count != 2u || relative(made.sec[0].e, units::electron_mass_c2<real_t>()) > 1e-12)) { differs = "at rest: two photons of the electron's mass"; }
      check(differs != nullptr ? differs : "the step at rest", differs != nullptr ? 1 : 0, 0);
    }
    if (t.handed >= 0) { check("limit does not know the distance", relative(t.handed, handed_far), 0); }
    check("draws, step limit", t.n[kLimit] == std::atoi(f[38].c_str()) ? 0 : 1, 0);
    check("true length", relative(r.true_length, v(29)), 1e-7);
    check("energy lost", std::fabs(deposit - dep) / std::max(dep, 1e-3), 1e-6);
    check("energy after", relative(p.ekin, e_post), 1e-7);
    // Urban's path along z is lambda*(1 - exp(-tau)); in a gas tau is 1e-6 to 1e-5, and one last bit of the exponential moves
    // the displacement, 0.73*sqrt(t^2 - z^2), by more than the push at a face does.
    const double t_z = v(25) - v(26);
    const double bit = t_z > 0 ? 0.73 * v(25) * (v(25) * v(25) / (2 * t_z)) * 1.2e-16 / std::sqrt(t_z * (v(25) + v(26))) : 0;
    check("position (mm)", distance(p.pos, Vec3<real_t>{v(32), v(33), v(34)}), 3e-7 + std::min(bit, 1e-6));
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
    if (solids) { check(("solid: " + other.name[began_in]).c_str(), what.empty() ? 0 : 1, 0); }
    if (what.empty()) { continue; }
    ++wrong;
    Tally& y = tally[what];
    if (y.shown++ < show) {
      std::printf("  %s (%.2g): step %s %s %s %.6g MeV face %d; Geant4 %s t %.9g dep %.9g E %.9g at %.9g %.9g %.9g draws %s/%s/%s/%s tl %.6g -> %.6g safety %.6g range %.6g doverra %.4g\n"
                  "      port %s t %.9g dep %.9g E %.9g at %.9g %.9g %.9g draws %d/%d/%d/%d tl %.6g\n",
                  what.c_str(), size, f[0].c_str(), f[1].c_str(), f[2].c_str(), e, face, f[27].c_str(), v(29), v(30), v(31), v(32),
                  v(33), v(34), f[38].c_str(), f[39].c_str(), f[40].c_str(), f[41].c_str(), v(19), v(22), v(21), v(24),
                  urban->row(r.material).coeffs.doverra, mine.c_str(), r.true_length, deposit, p.ekin, p.pos.x, p.pos.y, p.pos.z,
                  t.n[kLimit], t.n[kScatter], t.n[kLoss], t.n[kPost], p.msc_tlimit);
    }
  }
  for (const auto& kv : tally) {
    std::printf("%s %-28s %6d compared, %5d differ, the others within %.1e\n", kv.second.bad == 0 ? "pass" : "FAIL", kv.first.c_str(),
                kv.second.n, kv.second.bad, kv.second.worst);
  }
  if (carried > 0) { std::printf("%d energies of a majorant carried into a step\n", carried); }
  if (cold) { std::printf("begun below 1 keV: %d, and %d of them crossed a face\n", low, low_crossed); }
  const bool ok = (!cold || (low > 1000 && low_crossed > 50)) && steps > (cold || solids ? 5000 : 10000) && wrong == 0 && kept_wrong == 0 && beyond < 20 && turned < 60;
  if (beyond > 0) { std::printf("left out: %d steps with a displacement that the reach of Geant4's safety decides\n", beyond); }
  if (turned > 0) { std::printf("left out: %d steps of no length in a volume that the port's track does not enter\n", turned); }
  std::printf("%s: %d steps, %d not Geant4's\n", ok ? "PASS" : "FAIL", steps, wrong);
  return ok ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc > 1) { return replay(argv[1], argc > 2 && std::string(argv[2]) == "metals"); }
  int bad = 0;
  for (const bool metals : {false, true}) {
    std::printf("%s\n", metals ? "lead, aluminium, polyethylene" : "water, bone");
    bad += replay(metals ? "ref/oracle/lepton_steps_metals.csv" : "ref/oracle/lepton_steps.csv", metals);
    std::printf("with the energies and lengths that Geant4 keeps\n");
    bad += replay(metals ? "ref/oracle/lepton_steps_metals_kept.csv" : "ref/oracle/lepton_steps_kept.csv", metals);
  }
  std::printf("below 1 keV\n");
  bad += replay("ref/oracle/lepton_steps_cold.csv", false);
  std::printf("in and beside solids of every kind\n");
  bad += replay("ref/oracle/lepton_steps_solids.csv", false);
  std::printf("%s\n", bad == 0 ? "PASS" : "FAIL");
  return bad == 0 ? 0 : 1;
}
