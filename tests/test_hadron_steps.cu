// P52 (docs/RISK.md V1066): whole steps of muons, charged hadrons and ions, `step_hadron` against the running QBBC's own
// G4SteppingManager, as tests/test_lepton_steps.cu does it for e- and e+.
//
// `ref/settings/hadron_steps.cc` writes the steps: beams of thirteen species and three nuclei in air, water and bone and
// the charged secondaries they make. A step starts with what Geant4's processes kept from the one before - the energy each
// one's majorant was taken at, Urban's limit, the numbers of interaction lengths left - and has to end the same: the
// process, the length, the energy and direction the continuous part leaves, whether the discrete process's candidate was
// kept, the delta ray, the scatter off a nucleus, the photon or pair of a muon, and the energies kept for the next step.
// What an inelastic or muon-nuclear interaction makes, and a decay, is other tests' matter; that it happens is this one's.
//
// Usage: test_hadron_steps [oracle csv]. Host only.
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
#include "host/hadron_lambda_upload.cuh"
#include "host/hadronic_upload.cuh"
#include "physics/em/hadron_range.cuh"
#include "physics/scene.cuh"
#include "physics/stepper.cuh"

using namespace g4gpu;
using real_t = double;
namespace hxs = g4gpu::hadronic::xs;
namespace el = g4gpu::physics::hadronic::elastic;

namespace {

enum Part : int { kLengths = 0, kLimit = 1, kScatter = 2, kLoss = 3, kPost = 4 };
/// The recorder's order, which is the order step_hadron draws in.
enum Slot : int { kIoni = 0, kDecay, kCoul, kElastic, kInelastic, kMuNuc, kMuBrem, kMuPair, kSlots };

struct Tape {
  std::uint64_t step = 0, x = 0;
  Part part = kLengths;
  double left[kSlots] = {};
  double distance = 1e30;  ///< to the next interaction, in Geant4's step (mm)
  mutable double handed = -1;  ///< the path Urban's limit was asked with
  int lengths = 0;
  int n[5] = {};
  __host__ __device__ void start(Part p) {
    part = p;
    x = (step * 8 + p) * 0x9E3779B97F4A7C15ull ^ 0x5252525252525252ull;
  }
  __host__ __device__ real_t uniform() {
    if (part == kLengths && n[kLengths] == lengths) { start(kPost); }
    const int i = n[part]++;
    if (part == kLengths) { return std::exp(-left[i]); }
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
/// CLHEP's RandGamma::genGamma, shape a and scale 1. The port's `g4_gamma` has the same distribution by another algorithm
/// (Marsaglia and Tsang), so the same numbers give another deviate; for the comparison of a step it is exchanged for
/// Geant4's, and `same_gamma` compares the two distributions.
inline double clhep_gamma(double a, SubTape& rng) {
  if (a < 1) {
    const double b = 1.0 + 0.36788794412 * a;
    for (;;) {
      const double p = b * rng.uniform();
      if (p <= 1.0) {
        const double g = std::exp(std::log(p) / a);
        if (std::log(rng.uniform()) <= -g) { return g; }
      } else {
        const double g = -std::log((b - p) / a);
        if (std::log(rng.uniform()) <= (a - 1.0) * std::log(g)) { return g; }
      }
    }
  }
  const double ss = a - 0.5, s = std::sqrt(ss), d = 5.656854249 - 12.0 * s;
  double v1, v12;
  do {
    v1 = 2.0 * rng.uniform() - 1.0;
    const double v2 = 2.0 * rng.uniform() - 1.0;
    v12 = v1 * v1 + v2 * v2;
  } while (v12 > 1.0);
  double t = v1 * std::sqrt(-2.0 * std::log(v12) / v12);
  double x = s + 0.5 * t;
  if (t >= 0.0) { return x * x; }
  double u = rng.uniform();
  if (d * u <= t * t * t) { return x * x; }
  const double r = 1.0 / a;
  const double q0 = ((((((((0.0001710320 * r - 0.0004701849) * r + 0.0006053049) * r + 0.0003340332) * r - 0.0003349403) * r
                          + 0.0015746717) * r + 0.0079849875) * r + 0.0208333723) * r + 0.0416666664) * r;
  const double b = a > 13.022 ? 1.77 : (a > 3.686 ? 1.654 + 0.0076 * ss : 0.463 + s - 0.178 * ss);
  const double si = a > 13.022 ? 0.75 : (a > 3.686 ? 1.68 / s + 0.275 : 1.235);
  const double c = a > 13.022 ? 0.1515 / s : (a > 3.686 ? 0.062 / s + 0.024 : 0.195 / s - 0.079 + 0.016 * s);
  auto q_of = [&](double y) {
    const double v = y / (s + s);
    if (std::fabs(v) > 0.25) { return q0 - s * y + 0.25 * y * y + (ss + ss) * std::log(1.0 + v); }
    return q0 + 0.5 * y * y * ((((((((0.104089866 * v - 0.112750886) * v + 0.110368310) * v - 0.124385581) * v + 0.142873973) * v
                                   - 0.166677482) * v + 0.199999867) * v - 0.249999949) * v + 0.333333333) * v;
  };
  if (x > 0.0 && std::log(1.0 - u) <= q_of(t)) { return x * x; }
  for (;;) {
    double e, sign_u;
    do {
      e = -std::log(rng.uniform());
      u = rng.uniform();
      u = u + u - 1.0;
      sign_u = u > 0 ? 1.0 : -1.0;
      t = b + (e * si) * sign_u;
    } while (t <= -0.71874483771719);
    const double q = q_of(t);
    if (q <= 0.0) { continue; }
    const double w = q > 0.5 ? std::exp(q) - 1.0
                             : ((((((0.000247453 * q + 0.001353826) * q + 0.008345522) * q + 0.041664508) * q + 0.166666848) * q
                                 + 0.499999994) * q + 1.0) * q;
    if (c * u * sign_u <= w * std::exp(e - 0.5 * t * t)) {
      x = s + 0.5 * t;
      return x * x;
    }
  }
}
template <>
__host__ __device__ inline double g4_gamma<double, SubTape>(double a, SubTape& rng) { return clhep_gamma(a, rng); }

template <>
__host__ __device__ inline double urban_step_limit_heavy<double, Tape>(const UrbanCoeffs<double>& c, double lambda0, double facrange,
                                                                       double kinetic, double mass, double range, double safety,
                                                                       double t_path, Tape& rng, double& tlimit) {
  rng.start(kLimit);
  SubTape s{&rng};
  const double r = limit_with_distance(rng, t_path, [&](double d) {
    return urban_step_limit_heavy(c, lambda0, facrange, kinetic, mass, range, safety, d, s, tlimit);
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
__host__ __device__ inline double sample_ion_fluctuation<double, Tape>(const data::Material<double>& m, const ParticleDef<double>& pd,
                                                                       double kinetic, double tcut, double tmax, double length,
                                                                       double mean_loss, double eff_charge_square, Tape& rng) {
  rng.start(kLoss);
  SubTape s{&rng};
  const double r = sample_ion_fluctuation(m, pd, kinetic, tcut, tmax, length, mean_loss, eff_charge_square, s);
  rng.start(kPost);
  return r;
}
template <>
__host__ __device__ inline MscResult<double> urban_sample_scattering<double, Tape>(
    const data::Material<double>& m, const UrbanCoeffs<double>& c, double lambda0, const Vec3<double>& old_dir, double t_path,
    double z_path, double kinetic, double current_kinetic, bool lat_displacement, double mass, double charge, bool is_positron,
    double t_small, Tape& rng, double lambda_end) {
  rng.start(kScatter);
  SubTape s{&rng};
  const auto r = urban_sample_scattering(m, c, lambda0, old_dir, t_path, z_path, kinetic, current_kinetic, lat_displacement, mass,
                                         charge, is_positron, t_small, s, lambda_end);
  rng.start(kPost);
  return r;
}
template <>
__host__ __device__ inline WentzelScatterResult<double> wv_sample_scattering<double, Tape>(
    const data::Material<double>& m, const ParticleDef<double>& pd, ParticleType type, const WentzelMscState<double>& st,
    const WentzelElementXs<double>& els, double cut, double cos_theta_lim, const Vec3<double>& old_dir, bool lat_displacement,
    Tape& rng) {
  rng.start(kScatter);
  SubTape s{&rng};
  const auto r = wv_sample_scattering(m, pd, type, st, els, cut, cos_theta_lim, old_dir, lat_displacement, s);
  rng.start(kPost);
  return r;
}
}  // namespace g4gpu::em

namespace {

struct Emitter {
  Vec3<real_t> pos{};
  int volume = 0, event = 0, last_secondary = -1;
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

/// The process of the port's report and Geant4's name of one, as one of a few words. Geant4 calls a step that multiple
/// scattering cut "msc" and one the loss cut after the ionisation; to the port both are the continuous part.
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
    case ProcessId::fTransportation: return "boundary";
    case ProcessId::fIonisation: return "ionisation";
    case ProcessId::fBremsstrahlung: return "muBrems";
    case ProcessId::fPairProdByCharged: return "muPairProd";
    case ProcessId::fCoulombScattering: return "CoulombScat";
    case ProcessId::fHadronElastic: return "elastic";
    case ProcessId::fHadronInelastic: return "inelastic";
    case ProcessId::fMuonNuclear: return "muonNuclear";
    case ProcessId::fDecay: return "Decay";
    default: return "?";
  }
}
std::string name_of(const std::string& g4) {
  auto ends = [&](const char* e) { const std::string x = e; return g4.size() >= x.size() && g4.compare(g4.size() - x.size(), x.size(), x) == 0; };
  if (g4 == "Transportation") { return "boundary"; }
  if (g4 == "msc" || ends("Ioni")) { return "ionisation"; }
  if (ends("Elastic")) { return "elastic"; }
  if (ends("Inelastic")) { return "inelastic"; }
  return g4;
}

/// The species and, for a nucleus, its (Z, A); false for what the port does not transport (an isomer).
bool species_of(const std::string& name, int z, int a, ParticleType& t, unsigned short& za) {
  static const std::map<std::string, ParticleType> known = {
      {"proton", ParticleType::kProton}, {"anti_proton", ParticleType::kAntiProton}, {"pi+", ParticleType::kPionPlus},
      {"pi-", ParticleType::kPionMinus}, {"kaon+", ParticleType::kKaonPlus}, {"kaon-", ParticleType::kKaonMinus},
      {"mu+", ParticleType::kMuonPlus}, {"mu-", ParticleType::kMuonMinus}, {"deuteron", ParticleType::kDeuteron},
      {"triton", ParticleType::kTriton}, {"He3", ParticleType::kHe3}, {"alpha", ParticleType::kAlpha}};
  const auto it = known.find(name);
  za = 0;
  if (it != known.end()) { t = it->second; return true; }
  if (name.find('[') != std::string::npos || z < 1) { return false; }
  t = ParticleType::kGenericIon;
  za = ion_za_of(z, a);
  return true;
}

/// The tables `transport_run` uploads for the hadronic side, in host memory.
struct Hadronic {
  std::unique_ptr<hxs::BggNucleonTable<real_t>> nucleon = std::make_unique<hxs::BggNucleonTable<real_t>>();
  std::unique_ptr<hxs::BggPionTable<real_t>> pion_el = std::make_unique<hxs::BggPionTable<real_t>>();
  std::unique_ptr<hxs::BggPionTable<real_t>> pion_in = std::make_unique<hxs::BggPionTable<real_t>>();
  std::unique_ptr<el::HeEnergyGrid<real_t>> grid = std::make_unique<el::HeEnergyGrid<real_t>>();
  std::unique_ptr<el::HeBoundary<real_t>> bnd = std::make_unique<el::HeBoundary<real_t>>();
  std::vector<short> slot;
  std::vector<el::HeElasticData<real_t>> he;
  data::ParticleXsTable<real_t> pxs[5];
  hxs::PxsDataSet<real_t> set[5];
  host::EmExtraHostTables<real_t> extra;
  std::vector<int> refused = std::vector<int>(static_cast<int>(had::HadronicRefusal::kNumHadronicRefusals), 0);
  std::vector<double> refused_e = std::vector<double>(refused.size(), 0.0);
  had::PendingInteraction<real_t> item[2];
  int cursor = 0, cursor_mu = 0;
  had::HadronicWiring<real_t> w{};

  bool build(const data::Material<real_t>* mats, int n_mat) {
    hxs::bgg_build_nucleon_table<real_t>(true, *nucleon, true);
    hxs::bgg_build_pion_table<real_t>(true, *pion_el);
    hxs::bgg_build_pion_table<real_t>(false, *pion_in);
    int n = 0;
    slot.assign(100, -1);
    for (int m = 0; m < n_mat; ++m) {
      for (int i = 0; i < mats[m].n_elements; ++i) {
        const int z = static_cast<int>(mats[m].z[i] + 0.5);
        if (slot[z] < 0) { slot[z] = static_cast<short>(n++); }
      }
    }
    he.resize(static_cast<std::size_t>(n) * had::kHeNumHadrons);
    for (int z = 1; z < 100; ++z) {
      if (slot[z] < 0) { continue; }
      const int a = static_cast<int>(data::atomic_mass<real_t>(z) + real_t(0.5));
      for (int h = 0; h < had::kHeNumHadrons; ++h) {
        const real_t hm = particle_def<real_t>(h == 0 ? ParticleType::kPionPlus : ParticleType::kPionMinus).mass;
        he[static_cast<std::size_t>(slot[z]) * had::kHeNumHadrons + h] =
            el::he_fill_data<real_t>(z, a, data::nuclear_mass<real_t>(a, z), hm, el::he_hadron_type()[h], el::he_hadron_type1()[h],
                                     el::he_hadron_code()[h], false, *grid, *bnd);
      }
    }
    const char* dir[5] = {"proton", "deuteron", "triton", "He3", "alpha"};
    const hxs::Projectile<real_t> who[5] = {hxs::proton<real_t>(), hxs::deuteron<real_t>(), hxs::triton<real_t>(), hxs::he3<real_t>(),
                                            hxs::alpha<real_t>()};
    for (int i = 0; i < 5; ++i) {
      if (!hxs::pxs_load<real_t>(hxs::PxsKind::kParticleInelastic, who[i], host::g4particlexs_subdir(dir[i]), pxs[i], set[i])) { return false; }
      w.inelastic.particle[i] = &set[i];
    }
    w.inelastic.bgg_pion = pion_in.get();
    w.elastic.bgg_nucleon = nucleon.get();
    w.elastic.bgg_pion = pion_el.get();
    w.elastic.he = he.data();
    w.elastic.he_slot_of_z = slot.data();
    w.elastic.he_max_z = 99;
    w.elastic.he_grid = grid.get();
    w.elastic.he_bnd = bnd.get();
    host::build_emextra_host_tables<real_t>(extra, mats, n_mat, false);
    w.emextra = extra.view();
    w.books.count = refused.data();
    w.books.energy = refused_e.data();
    w.queue.items = &item[0];
    w.queue.cursor = &cursor;
    w.emx_queue.items = &item[1];
    w.emx_queue.cursor = &cursor_mu;
    w.queue.capacity = w.emx_queue.capacity = 1;
    return true;
  }
};

/// The port's gamma deviate against CLHEP's, over the shapes the thick-layer fluctuation asks for (0.01 to 4): the counts of
/// a million of each in the 40 intervals that hold 1/40 of CLHEP's. False where chi-square is more than 5 sigma off.
bool same_gamma() {
  constexpr int kN = 1000000, kBins = 40;
  bool ok = true;
  Tape a, b;
  a.step = 1ull << 40;
  b.step = 1ull << 41;
  a.start(kPost);
  b.start(kPost);
  SubTape s{&a};
  std::printf("gamma deviate, chi-square of 40 intervals:");
  for (const double shape : {0.012, 0.05, 0.3, 0.8, 1.0, 1.7, 3.0, 3.9}) {
    std::vector<double> g(kN);
    for (double& x : g) { x = em::clhep_gamma(shape, s); }
    std::sort(g.begin(), g.end());
    int n[kBins] = {};
    for (int i = 0; i < kN; ++i) {
      const double x = em::g4_gamma<double, Tape>(shape, b);
      ++n[std::min<std::ptrdiff_t>(kBins - 1, (std::upper_bound(g.begin(), g.end(), x) - g.begin()) / (kN / kBins))];
    }
    double chi2 = 0;
    for (int k : n) { chi2 += (k - double(kN) / kBins) * (k - double(kN) / kBins) / (2.0 * kN / kBins); }
    std::printf(" %g: %.0f", shape, chi2);
    ok = ok && std::fabs(chi2 - (kBins - 1)) < 5 * std::sqrt(2.0 * (kBins - 1));
  }
  std::printf("%s\n", ok ? "" : " FAIL");
  return ok;
}

struct Tally { int n = 0, bad = 0; double worst = 0; int shown = 0; };

}  // namespace

int main(int argc, char** argv) {
  const std::string path = argc > 1 ? argv[1] : "ref/oracle/hadron_steps_kept.csv";
  const int show = std::getenv("STEPS_SHOW") != nullptr ? std::atoi(std::getenv("STEPS_SHOW")) : 2;
  em::loss_tables_choice() = em::LossTables::k11_1_1;  // the running Geant4 is the released 11.1.1
  static data::Material<real_t> mats[data::kNumMaterials];
  data::build_b1_materials<real_t>(mats);
  static em::EmElementSelectors<real_t> elements;
  static em::ShellTables<real_t> shell;
  auto hrt = std::make_unique<em::HadronRangeTable<real_t>>();
  auto wv = std::make_unique<em::WentzelLeptonTable<real_t>>();
  auto lt = std::make_unique<em::HadronLambdaTables<real_t>>();
  auto had_ = std::make_unique<Hadronic>();
  std::vector<real_t> cuts;
  for (const auto& m : mats) { cuts.push_back(m.cut_electron); }
  em::build_shell_tables(shell);
  em::build_hadron_range_table<real_t>(mats, cuts.data(), *hrt, &shell, data::kNumMaterials);
  em::build_wentzel_lepton_table<real_t>(mats, data::kNumMaterials, *wv);
  if (!host::make_element_selectors<real_t>(mats, data::kNumMaterials, real_t(0.7), elements)
      || !em::build_hadron_lambda_tables<real_t>(mats, data::kNumMaterials, real_t(0.7), *lt)
      || !host::build_hadronic_peaks<real_t>(mats, data::kNumMaterials, *lt) || !had_->build(mats, data::kNumMaterials)) {
    std::printf("FAIL: no Geant4 data\n");
    return 1;
  }

  geom::Volume<real_t> vol[4] = {
      {{geom::SolidType::kBox, {3000, 1000, 1000}}, geom::make_translation<real_t>({0, 0, 0}), 0, data::kAir, 0},
      {{geom::SolidType::kBox, {100, 100, 50}}, geom::make_translation<real_t>({0, 0, 50}), 1, data::kWater, 0},
      {{geom::SolidType::kBox, {100, 100, 15}}, geom::make_translation<real_t>({0, 0, 115}), 1, data::kBoneCompact, 0},
      {{geom::SolidType::kBox, {700, 700, 700}}, geom::make_translation<real_t>({2000, 0, 0}), 1, data::kWater, 0}};
  Scene<real_t> scene{};
  scene.geometry = geom::Geometry<real_t>{vol, 4, 0};
  scene.materials = mats;
  scene.elements = &elements;
  scene.hadron_range = hrt.get();
  scene.hadron_lambda = lt.get();
  scene.wv_lepton = wv.get();
  scene.range_cut = real_t(0.7);

  std::ifstream in(path);
  std::string line;
  if (!std::getline(in, line)) {
    std::printf("FAIL: no %s\n", path.c_str());
    return 1;
  }
  std::map<std::string, Tally> tally;
  std::map<std::string, int> seen, wrong_of;
  int steps = 0, wrong = 0, isomers = 0, rounded = 0;
  // What the port kept at the end of the last line's step, for the next line if it is the next step of that track.
  struct { unsigned long long step = 0; std::string who; real_t kept[4] = {}; int mat = 0; } last;
  while (std::getline(in, line)) {
    std::vector<std::string> f;
    std::stringstream ss(line);
    for (std::string c; std::getline(ss, c, ',');) { f.push_back(c); }
    if (f.size() != 71) { continue; }
    auto v = [&](int i) { return std::strtod(f[i].c_str(), nullptr); };
    auto vec = [&](int i) { return Vec3<real_t>{v(i), v(i + 1), v(i + 2)}; };
    const unsigned long long step = std::strtoull(f[0].c_str(), nullptr, 10);
    ParticleType type;
    TrackState<real_t> p{};
    if (!species_of(f[1], std::atoi(f[2].c_str()), std::atoi(f[3].c_str()), type, p.ion_za)) { ++isomers; continue; }
    const bool face = f[6] == "1", wentzel = em::has_coulomb_scattering(type);
    const double e = v(5);
    p.species = type;
    p.dir = vec(10);
    p.pos = vec(7);
    if (face) { p.pos = p.pos + geom::kPushDistance<real_t>() * p.dir; }
    p.ekin = e;
    p.volume = f[4] == "G4_AIR" ? 0 : (f[4] == "G4_BONE_COMPACT_ICRU" ? 2 : (v(7) > 1000 ? 3 : 1));
    p.begin(p.pos, p.dir, p.ekin, p.volume, 0u, ProcessId::fNotDefined, 0, 1);
    int behind = 0;  // a secondary born on a face belongs to the volume it goes into
    const bool born_on = !face && !(geom::step_to_boundary(scene.geometry, p.volume, p.pos, p.dir, behind) > 0);
    if (born_on) { p.pos = p.pos + geom::kPushDistance<real_t>() * p.dir; }
    auto kept = [&](int slot) { return v(13 + 3 * slot); };
    p.mfp_ioni() = v(70);  // the energy its majorant was computed at; kept_ioni is where the table was read (V1068)
    const bool muon = type == ParticleType::kMuonPlus || type == ParticleType::kMuonMinus;
    const int third = muon ? kMuBrem : kElastic, fourth = muon ? kMuPair : kInelastic;  // the two fields a muon uses for these
    p.mfp_elastic() = kept(third);
    p.mfp_inelastic() = kept(fourth) > 0 ? kept(fourth) : -1;
    if (wentzel) { p.mfp_coulomb() = kept(kCoul); }
    else { p.msc_tlimit = face ? em::kMscAtBoundary<real_t>() : (v(37) > 1e49 ? 0 : v(37)); }
    Tape t;
    t.step = step;
    for (int k = 0; k < kSlots; ++k) {
      if (v(14 + 3 * k) < 0) { continue; }
      t.left[t.lengths++] = v(14 + 3 * k);
      t.distance = std::min(t.distance, v(14 + 3 * k) * v(15 + 3 * k));
    }

    // The number of lengths goes in as exp(-left), and below 1e-8 the logarithm does not give it back to 1e-7. Those steps
    // still show whether Urban's limit was drawn or cut off by the interaction in front of it, which no other step does.
    const bool near = std::any_of(t.left, t.left + t.lengths, [](double l) { return l < 1e-8; });

    std::string what;
    double size = 0;
    const std::string g4 = name_of(f[41]);
    auto check = [&](const char* name, double d, double limit) {
      Tally& y = tally[name];
      ++y.n;
      if (d <= limit) { y.worst = std::max(y.worst, d); return; }
      ++y.bad;
      if (what.empty()) { what = name; size = d; }
    };
    if (last.step + 1 == step && last.who == f[1]) {
      const real_t now[4] = {kept(kIoni), kept(kCoul), kept(third), kept(fourth)};
      const char* const name[4] = {"energy kept, ionisation", "energy kept, CoulombScat", muon ? "energy kept, muBrems" : "energy kept, elastic",
                                   muon ? "energy kept, muPairProd" : "energy kept, inelastic"};
      last.kept[0] = lt->ioni_read_at(em::hadron_ioni_row(type), last.mat, last.kept[0]);
      for (int k = 0; k < 4; ++k) {
        if (k == 1 && !wentzel) { continue; }
        check(name[k], relative(std::max(last.kept[k], 0.0), now[k]), 1e-7);
      }
    }

    Emitter em_;
    StepReport<real_t> r;
    real_t deposit = 0;
    bool queued = false;
    had_->cursor = had_->cursor_mu = 0;
    TrackState<real_t> far = p;
    step_hadron(scene, p, type, had_->w, t, em_, deposit, r, vis::no_capture(), &queued);
    double handed_far = -1;
    if (t.handed >= 0) {  // the same step with every interaction far away
      Tape u;
      u.step = step;
      u.lengths = t.lengths;
      for (double& l : u.left) { l = 500; }
      Emitter none;
      StepReport<real_t> rest;
      real_t nothing = 0;
      bool no = false;
      step_hadron(scene, far, type, had_->w, u, none, nothing, rest, vis::no_capture(), &no);
      handed_far = u.handed;
    }
    if (near) {
      ++rounded;
    } else {
      ++steps;
      ++seen[g4];
      last.step = step;
      last.who = f[1];
      last.kept[0] = p.mfp_ioni();
      last.mat = r.material;
      last.kept[1] = p.mfp_coulomb();
      last.kept[2] = p.mfp_elastic();
      last.kept[3] = p.mfp_inelastic();
    }

    if (t.handed >= 0) { check("limit does not know the distance", relative(t.handed, handed_far), 0); }

    // The rejection is the first number after the step; an interaction that happened drew more, or made something.
    const std::string mine = name_of(r.process);
    const int n_post = std::atoi(f[55].c_str()), n_sec = std::atoi(f[57].c_str());
    const bool model = g4 == "inelastic" || g4 == "muonNuclear";
    const bool happened = model && (n_post > 1 || n_sec > 0) && v(66) > 0;
    const double e_post = happened || g4 == "Decay" ? v(66) : v(45);
    if (near) {
      if (!wentzel && e >= em::kHadronTrackingCut<real_t>()) {
        check("draws, step limit, interaction near", t.n[kLimit] == std::atoi(f[52].c_str()) ? 0 : 1, 0);
      }
    } else if (e < em::kHadronTrackingCut<real_t>()) {
      check("energy lost", relative(deposit, v(44)), 1e-12);
    } else {
      const bool stops = e_post < em::kHadronTrackingCut<real_t>();  // at rest: the port goes on to the decay or the capture
      check("process", (stops && mine == "Decay") || mine == g4 ? 0 : 1, 0);
      check(v(42) == 0 ? "status, left the world" : "status", same_status(r.status, p.volume, std::atoi(f[42].c_str()), stops && !queued && g4 != "Decay") ? 0 : 1, 0);
      check("draws, step limit", t.n[kLimit] == std::atoi(f[52].c_str()) ? 0 : 1, 0);
      check("numbers of lengths used", t.n[kLengths] == t.lengths ? 0 : 1, 0);
      check("true length", std::max(0.0, std::fabs(r.true_length - v(43)) - (born_on ? 1.1 * geom::kPushDistance<real_t>() : 0)) / std::max(v(43), 1e-9), 1e-7);
      if (model) { check("interaction accepted", queued == happened || e_post == 0 ? 0 : 1, 0); }
      if (!happened && g4 != "Decay") {
        // What an elastic scattering leaves below 1 keV Geant4 deposits in one more step, the port in this one.
        const double lost = v(44) + (stops ? e_post : 0);
        check("energy lost", std::fabs(deposit - lost) / std::max(lost, 1e-3), 3e-6);  // He3 to 1.7e-6: its range tables
        if (!stops) {
          check("secondaries", em_.child_count == static_cast<unsigned int>(n_sec) ? 0 : 1, 0);
          for (int i = 0; i < std::min(n_sec, 2); ++i) {
            check("secondary energy", relative(em_.sec[i].e, v(58 + 4 * i)), 1e-6);
            check("secondary direction", distance(em_.sec[i].d, vec(59 + 4 * i)), 1e-6);
          }
        }
      }
      if (!stops) {
        check("energy after", relative(p.ekin, e_post), 2e-7);
        check("direction", distance(p.dir, happened || g4 == "Decay" ? vec(67) : vec(49)), 1e-7);
        check("draws, scattering", t.n[kScatter] == std::atoi(f[53].c_str()) ? 0 : 1, 0);
        check("draws, loss", t.n[kLoss] == std::atoi(f[54].c_str()) ? 0 : 1, 0);
        if (!wentzel && !face && g4 != "boundary") {
          check("Urban's limit for the next", v(39) > 1e49 ? (p.msc_tlimit == 0 ? 0 : 1) : relative(p.msc_tlimit, v(39)), 1e-7);
        }
      }
      check("position (mm)", distance(p.pos, vec(46)), 3e-7);
    }
    if (what.empty()) { continue; }
    ++wrong;
    ++wrong_of[what + ": " + (type == ParticleType::kGenericIon ? std::string("ion") : f[1]) + " " + g4];
    Tally& y = tally[what];
    if (y.shown++ < show) {
      std::printf("  %s (%.2g): step %s %s %s %.6g MeV face %d; Geant4 %s t %.9g dep %.9g E %.9g (along %.9g) at %.9g %.9g %.9g draws %s/%s/%s/%s tl %.6g -> %.6g safety %.6g range %.9g sec %d %.6g\n"
                  "      port %s t %.9g dep %.9g E %.9g at %.9g %.9g %.9g draws %d/%d/%d/%d tl %.6g sec %u %.6g queued %d\n      lengths",
                  what.c_str(), size, f[0].c_str(), f[1].c_str(), f[4].c_str(), e, face, f[41].c_str(), v(43), v(44), v(45), v(66), v(46),
                  v(47), v(48), f[52].c_str(), f[53].c_str(), f[54].c_str(), f[55].c_str(), v(37), v(39), v(38), v(40), n_sec, v(58),
                  mine.c_str(), r.true_length, deposit, p.ekin, p.pos.x, p.pos.y, p.pos.z, t.n[kLimit], t.n[kScatter], t.n[kLoss],
                  t.n[kPost], p.msc_tlimit, em_.child_count, em_.sec[0].e, queued);
      for (int k = 0; k < kSlots; ++k) { if (v(14 + 3 * k) >= 0) { std::printf(" [%d] %.7g kept %.7g", k, v(14 + 3 * k) * v(15 + 3 * k), kept(k)); } }
      std::printf("\n");
    }
  }
  for (const auto& kv : tally) {
    std::printf("%s %-28s %6d compared, %5d differ, the others within %.1e\n", kv.second.bad == 0 ? "pass" : "FAIL", kv.first.c_str(),
                kv.second.n, kv.second.bad, kv.second.worst);
  }
  for (const auto& kv : wrong_of) { std::printf("     %6d  %s\n", kv.second, kv.first.c_str()); }
  std::printf("steps by process:");
  bool all = true;
  for (const char* k : {"boundary", "ionisation", "Decay", "CoulombScat", "elastic", "inelastic", "muonNuclear", "muBrems", "muPairProd"}) {
    std::printf(" %s %d", k, seen[k]);
    all = all && seen[k] >= 20;
  }
  std::printf("; left out %d of isomers and %d with an interaction at less than 1e-8 of its length\n", isomers, rounded);
  const bool gamma = same_gamma();
  const bool ok = gamma && all && steps > 10000 && wrong == 0;
  std::printf("%s: %d steps, %d not Geant4's\n", ok ? "PASS" : "FAIL", steps, wrong);
  return ok ? 0 : 1;
}
