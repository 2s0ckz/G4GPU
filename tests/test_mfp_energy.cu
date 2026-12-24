// P52 (docs/RISK.md V1041): the energies a muon, a hadron and an ion carry for Geant4's integral
// approach, in the four `TrackState` fields they share with other species. Host only: `step_hadron`
// itself, on tracks walked through a water world with a water box and a bone box in it.
//
//  1. THE FOUR FIELDS ARE FREE. With no tables (`Scene::hadron_lambda` null) every species the
//     hadron stepper takes is walked twice, once with the fields as a new track has them and once
//     with a value in each that no code writes, and every step must be the same to the bit - and the
//     value still there at the end. For an Urban species that is msc_tlimitmin and the two ngp_*;
//     its msc_tlimit is Urban's own and is left alone. A model that read a carried tlimitmin, as
//     Urban does for a lepton (docs/RISK.md V66), would take a different step.
//  2. THEY HOLD WHAT GEANT4 HOLDS. With the tables, after every step each field is compared with a
//     copy of the process's `mfpKinEnergy` kept beside it: updated from the energy the step began
//     with, cleared when that process ended the step and when the step entered another MATERIAL -
//     and not when it entered another volume of the same one, which the water box is there for.
//  3. AN INTERACTION HAPPENS AT THE RATE sigma(E), however it was proposed. Every process's ACCEPTED
//     interactions are counted against the cross section integrated along the path walked. The
//     majorant, its energy and the candidates it turns down must all cancel; a candidate accepted
//     too often - never turned down, or proposed again at once with the length it had - does not.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "core/rng.cuh"
#include "data/materials.cuh"
#include "host/element_selectors_upload.cuh"
#include "host/hadron_lambda_upload.cuh"
#include "host/hadronic_upload.cuh"
#include "host/pe_upload.cuh"
#include "host/neutron_upload.cuh"
#include "physics/em/hadron_range.cuh"
#include "physics/em/lepton_lambda.cuh"
#include "physics/scene.cuh"
#include "physics/stepper.cuh"

using real_t = double;
using namespace g4gpu;

namespace {

int g_fails = 0;
data::HostTable<em::EmElementSelectors<real_t>> g_elements_rows(data::kNumMaterials);
em::EmElementSelectors<real_t>& g_elements = *g_elements_rows;

struct CountingEmitter {
  EmitterBooks books{};  // nvcc compiles the device half of step_lepton too, which books what it refuses
  Vec3<real_t> pos{};
  int volume = 0, event = 0;
  unsigned int child_count = 0u;
  int last_secondary = -1;
  double sum = 0;
  double last_ekin = 0;
  __host__ __device__ int push(ParticleType, const Vec3<real_t>& d, real_t e, int,
                               unsigned short = 0) {
    ++child_count;
    last_ekin = double(e);
    sum += double(e) * (1.0 + double(d.x));
    return 0;
  }
  __host__ __device__ int push_nucleus(int z, int a, const Vec3<real_t>& d, real_t e, int ev) {
    return push(particle_type_of_nucleus(z, a), d, e, ev, ion_za_of(z, a));
  }
  real_t parent_time = 0;  // a decay at rest puts its delay here (V1075)
};

struct Beam {
  ParticleType type;
  const char* name;
  real_t ekin;
  unsigned short za;
};
const Beam kBeams[] = {
    {ParticleType::kMuonMinus, "mu-", 300}, {ParticleType::kMuonPlus, "mu+", 120},
    {ParticleType::kPionPlus, "pi+", 200}, {ParticleType::kPionMinus, "pi-", 700},
    {ParticleType::kKaonPlus, "K+", 1200}, {ParticleType::kKaonMinus, "K-", 400},
    {ParticleType::kProton, "proton", 400}, {ParticleType::kAntiProton, "pbar", 300},
    {ParticleType::kAlpha, "alpha", 2000}, {ParticleType::kDeuteron, "deuteron", 500},
    {ParticleType::kTriton, "triton", 900}, {ParticleType::kHe3, "He3", 1500},
    {ParticleType::kGenericIon, "C12", 6000, ion_za_of(6, 12)},
    {ParticleType::kGenericIon, "Fe56", 40000, ion_za_of(26, 56)},
    {ParticleType::kSigmaPlus, "sigma+", 600}, {ParticleType::kSigmaMinus, "sigma-", 600},
    {ParticleType::kXiMinus, "xi-", 600}, {ParticleType::kOmegaMinus, "omega-", 600},
    {ParticleType::kAntiSigmaPlus, "anti_sigma+", 600}, {ParticleType::kAntiXiMinus, "anti_xi-", 600},
    {ParticleType::kAntiSigmaMinus, "anti_sigma-", 600},
    {ParticleType::kAntiOmegaMinus, "anti_omega-", 600},
    {ParticleType::kAntiDeuteron, "anti_d", 500}, {ParticleType::kAntiTriton, "anti_t", 900},
    {ParticleType::kAntiHe3, "anti_He3", 1500}, {ParticleType::kAntiAlpha, "anti_alpha", 2000},
};

TrackState<real_t> new_track(const Beam& b, int i) {
  TrackState<real_t> p{};
  p.species = b.type;
  p.pos = Vec3<real_t>{0, 0, -140};
  p.dir = Vec3<real_t>{0, 0, 1};
  p.ekin = b.ekin;
  p.ion_za = b.za;
  p.volume = 0;
  p.event = i;
  p.msc_tlimit = p.msc_tlimitmin = 0;
  p.begin(p.pos, p.dir, p.ekin, 0, 0u, ProcessId::fNotDefined, 0, 1);
  p.rng_key = 1000u + static_cast<unsigned int>(i) * 7919u;
  p.step = 0u;
  return p;
}

/// One of the three functions behind `em::integral_energy`, as test_hadron_lambda.cu writes them.
double g4_update(em::XsShape s, double epeak, const em::LepTwoPeaks<double>& x, double e, double mfp) {
  const double inv = 1.0 / 0.8;
  auto rising = [&] { return (e * inv < mfp) ? e : mfp; };
  auto falling = [&](double peak, double deep) {
    return (mfp >= deep || e <= mfp) ? std::max(peak, e * 0.8) : mfp;
  };
  switch (s) {
    case em::XsShape::kIncreasing: return rising();
    case em::XsShape::kDecreasing: return (e < mfp && mfp > 1.0) ? std::max(e * 0.8, 1.0) : mfp;
    case em::XsShape::kOnePeak:
      return (e <= epeak) ? rising() : ((e < mfp) ? std::max(epeak, e * 0.8) : mfp);
    case em::XsShape::kTwoPeaks:
      if (e <= x.e1peak) { return rising(); }
      if (e <= x.e1deep) { return falling(x.e1peak, x.e1deep); }
      if (e <= x.e2peak) { return rising(); }
      if (e <= x.e2deep) { return falling(x.e2peak, x.e2deep); }
      if (e <= x.e3peak) { return rising(); }
      return (e <= mfp) ? std::max(x.e3peak, e * 0.8) : mfp;
    default: return mfp;
  }
}

void report_count(const char* name, const char* process, double got, double cand, double want) {
  if (!(want > 0)) { return; }
  const double z = (got - want) / std::sqrt(want);
  const bool ok = std::fabs(z) < 4.5;
  if (!ok) { ++g_fails; }
  std::printf("  %s %-7s %-9s %9.0f accepted of %9.0f candidates, sigma*path %11.1f: %+.2f%%, "
              "%+.2f sigma\n", ok ? "pass" : "FAIL", name, process, got, cand, want,
              100 * (got / want - 1), z);
}

/// Section 3 for e- and e+, whose stepper keeps no energy: the bound is computed at every step from the
/// energy it starts with. Annihilation ends the track; its bound is the model at 0.8 of the energy.
void count_leptons(const data::Material<real_t>* mats) {
  static data::SBTableSet<real_t> sb{};
  int nz = 0;
  const int* zs = host::b1_elements(nz);
  static data::HostTable<data::BremsTable<real_t>> bt_rows(data::kNumMaterials);
  data::BremsTable<real_t>& bt = *bt_rows;
  static data::HostTable<em::RangeTable<real_t>> rt_rows(data::kNumMaterials);
  em::RangeTable<real_t>& rt = *rt_rows;
  data::HostTable<em::UrbanTable<real_t>> urban(data::kNumMaterials);
  data::HostTable<em::WentzelLeptonTable<real_t>> wv(data::kNumMaterials);
  data::HostTable<em::LeptonLambdaTables<real_t>> lt(data::kNumMaterials);
  if (!data::load_sb_tables<real_t>(host::default_sb_dir(), zs, nz, sb)
      || !em::build_lepton_lambda_tables<real_t>(mats, data::kNumMaterials, sb, *lt)) {
    std::printf("  FAIL: the e+- tables\n");
    ++g_fails;
    return;
  }
  data::build_brems_tables<real_t>(mats, sb, bt);
  em::build_range_table<real_t>(mats, rt, &sb);
  em::build_urban_table<real_t>(mats, data::kNumMaterials, *urban);
  em::build_wentzel_lepton_table<real_t>(mats, data::kNumMaterials, *wv);
  struct Walk { bool pos; const char* name; real_t e; int mat; int tracks; };
  const Walk walks[] = {{false, "e- 20", 20, data::kWater, 60000}, {false, "e- 3", 3, data::kBoneCompact, 60000},
                        {true, "e+ 20", 20, data::kBoneCompact, 60000}, {true, "e+ 2", 2, data::kWater, 60000}};
  const char* pn[3] = {"ionis", "brems", "annihil"};
  for (const Walk& w : walks) {
    geom::Volume<real_t> vol[1] = {{{geom::SolidType::kBox, {1e6, 1e6, 1e6}},
                                    geom::make_translation<real_t>({0, 0, 0}), 0, w.mat, 0}};
    Scene<real_t> scene{};
    scene.geometry = geom::Geometry<real_t>{vol, 1, 0};
    scene.materials = mats;
    scene.elements = &g_elements;
    scene.range_table = &rt;
    scene.brems = &bt;
    scene.sb = &sb;
    scene.msc = urban.get();
    scene.wv_lepton = wv.get();
    scene.lepton_lambda = lt.get();
    scene.scoring_volume = 0;
    const Beam b{w.pos ? ParticleType::kPositron : ParticleType::kElectron, w.name, w.e, 0};
    double want[3] = {}, got[3] = {}, cand[3] = {};
    for (int i = 0; i < w.tracks; ++i) {
      TrackState<real_t> p = new_track(b, i);
      p.rng_key = 0x52E00000u + static_cast<unsigned int>(i) * 7919u;
      for (int s = 0; s < 100000 && p.ekin > real_t(0.5) * w.e; ++s) {
        const real_t e0 = p.ekin;
        real_t kept = p.mfp_annihil();
        StepReport<real_t> r;
        CountingEmitter em_;
        em_.pos = p.pos;
        real_t d = 0;
        Philox<real_t> g(p.rng_key, p.step, 0xB19Du);
        const bool alive = step_lepton(scene, p, w.pos, g, em_, d, r);
        // An annihilation leaves nothing behind it but what the step lost before.
        const real_t e1 = e0 - d;
        const double bound = w.pos ? em::annihilation_majorant(mats[w.mat], e0, kept) : 0;
        for (int k = 0; k < 4; ++k) {
          const real_t e = e0 + (e1 - e0) * (k + real_t(0.5)) / 4;
          const double dl = double(r.true_length) / 4;
          want[0] += dl * lt->ioni_post(w.mat, w.pos, e);
          want[1] += dl * lt->brem_post(w.mat, w.pos, e);
          if (w.pos) { want[2] += dl * std::min(bound, double(em::annihilation_xs(mats[w.mat], e))); }
        }
        if (r.status == StepStatus::fPostStepDoItProc) {
          const int c = (r.process == ProcessId::fIonisation)       ? 0
                        : (r.process == ProcessId::fBremsstrahlung) ? 1
                        : (r.process == ProcessId::fAnnihilation)   ? 2
                                                                    : -1;
          if (c >= 0) { cand[c] += 1; got[c] += (em_.child_count > 0) ? 1 : 0; }
        }
        if (!alive) { break; }
        ++p.step;
      }
    }
    for (int c = 0; c < 3; ++c) { report_count(w.name, pn[c], got[c], cand[c], want[c]); }
  }
  // Urban's model takes dE/dx from the summed table that also makes the loss (V1059), so the bremsstrahlung table's own
  // dE/dx has no say in a step: with one that is half as large again every step is the same to the last bit.
  {
    static data::HostTable<data::BremsTable<real_t>> wrong_rows(data::kNumMaterials);
    data::BremsTable<real_t>& wrong = *wrong_rows;
    std::memcpy(static_cast<void*>(&wrong), &bt, bt_rows.bytes());
    for (int m = 0; m < data::kNumMaterials; ++m) { for (auto& c : wrong.row(m).dedx) { for (real_t& v : c) { v *= real_t(1.5); } } }
    geom::Volume<real_t> vol[1] = {{{geom::SolidType::kBox, {1e6, 1e6, 1e6}},
                                    geom::make_translation<real_t>({0, 0, 0}), 0, data::kWater, 0}};
    Scene<real_t> scene{};
    scene.geometry = geom::Geometry<real_t>{vol, 1, 0};
    scene.materials = mats;
    scene.elements = &g_elements;
    scene.range_table = &rt;
    scene.sb = &sb;
    scene.msc = urban.get();
    scene.wv_lepton = wv.get();
    scene.lepton_lambda = lt.get();
    int steps = 0, in_band = 0, moved = 0;
    for (int i = 0; i < 2000; ++i) {
      TrackState<real_t> p[2];
      for (auto& t : p) { t = new_track(Beam{ParticleType::kElectron, "e-", 50, 0}, i); }
      for (int s = 0; s < 40; ++s) {
        const real_t range = rt.lookup(data::kWater, false, p[0].ekin);
        bool alive = true;
        real_t length = 0;
        for (int o = 0; o < 2; ++o) {
          scene.brems = o == 0 ? &bt : &wrong;
          StepReport<real_t> r;
          CountingEmitter em_;
          real_t d = 0;
          Philox<real_t> g(p[o].rng_key, p[o].step, 0xB19Du);
          alive = step_lepton(scene, p[o], false, g, em_, d, r) && alive;
          ++p[o].step;
          length = r.true_length;
        }
        ++steps;
        in_band += length > real_t(0.01) * range && length <= real_t(0.05) * range;
        if (std::memcmp(&p[0].dir, &p[1].dir, sizeof p[0].dir) != 0 || p[0].ekin != p[1].ekin) { ++moved; break; }
        if (!alive) { break; }
      }
    }
    const bool ok = moved == 0 && in_band > 1000;
    if (!ok) { ++g_fails; }
    std::printf("  %s Urban's dE/dx: %d steps, %d of them where the model asks for it, %d tracks moved by a wrong brems dE/dx\n",
                ok ? "pass" : "FAIL", steps, in_band, moved);
  }
  // step_lepton takes the element from the selector (V1050). With the table saying "always hydrogen" and
  // then "always oxygen", the photons must be of the two mean energies the cross sections of the two give.
  real_t kbar[2] = {}, expect[2] = {};
  double se[2] = {};
  const data::Material<real_t>& water = mats[data::kWater];
  const real_t e0 = 20;
  for (int o = 0; o < 2; ++o) {
    auto& sel = g_elements.row(data::kWater).brem[0][0];
    for (real_t& s : sel.share[0]) { s = (o == 0) ? real_t(1) : real_t(-1); }
    geom::Volume<real_t> vol[1] = {{{geom::SolidType::kBox, {1e6, 1e6, 1e6}},
                                    geom::make_translation<real_t>({0, 0, 0}), 0, data::kWater, 0}};
    Scene<real_t> scene{};
    scene.geometry = geom::Geometry<real_t>{vol, 1, 0};
    scene.materials = mats;
    scene.elements = &g_elements;
    scene.range_table = &rt;
    scene.brems = &bt;
    scene.sb = &sb;
    scene.msc = urban.get();
    scene.wv_lepton = wv.get();
    scene.lepton_lambda = lt.get();
    const Beam b{ParticleType::kElectron, "e-", e0, 0};
    double n = 0, sum = 0, sum2 = 0, at = 0;
    for (int i = 0; i < 400000; ++i) {
      TrackState<real_t> p = new_track(b, i);
      StepReport<real_t> r;
      CountingEmitter em_;
      real_t d = 0;
      Philox<real_t> g(0x52F00000u + static_cast<unsigned int>(i) * 7919u, 0u, 0xB19Du);
      step_lepton(scene, p, false, g, em_, d, r);
      if (r.process != ProcessId::fBremsstrahlung || em_.child_count == 0) { continue; }
      n += 1;
      at += p.ekin + em_.last_ekin;  // the energy the photon was drawn at
      sum += em_.last_ekin;
      sum2 += em_.last_ekin * em_.last_ekin;
    }
    kbar[o] = sum / n;
    se[o] = std::sqrt((sum2 / n - kbar[o] * kbar[o]) / n);
    const real_t e = at / n, etot = e + units::electron_mass_c2<real_t>();
    const real_t dc = data::migdal_constant<real_t>() * water.electron_density * etot * etot;
    const auto& el = sb.elements[sb.z_to_index[o == 0 ? 1 : 8]];
    expect[o] = (data::sb_brem_loss(el, e, e, dc, false) - data::sb_brem_loss(el, e, water.cut_gamma, dc, false))
                / data::sb_xsection(el, e, water.cut_gamma, dc, false);
  }
  for (int o = 0; o < 2; ++o) {
    const double z = (kbar[o] - expect[o]) / se[o];
    const bool ok = std::fabs(z) < 4.5;
    if (!ok) { ++g_fails; }
    std::printf("  %s e- 20 in water, every photon from %s: mean %.4f MeV, the cross sections say %.4f, %+.2f sigma\n",
                ok ? "pass" : "FAIL", o == 0 ? "hydrogen" : "oxygen", kbar[o], expect[o], z);
  }
}

struct CountingRng {
  Philox<real_t> g;
  int n = 0;
  __host__ __device__ real_t uniform() { ++n; return g.uniform(); }
};

/// Section 3. One material, no boundary, and no multiple scattering, so that a change of direction IS
/// an accepted elastic scatter; an accepted ionisation, muBrems or muPairProd leaves a
/// secondary, an accepted inelastic a queue entry. Coulomb scatters have a test of their own below: the
/// form factor's rejection leaves most of the accepted ones with no change of direction. The integral of sigma along the realised path is the
/// count's compensator, whatever ended each step, so (count - integral)/sqrt(integral) is unit normal.
/// The energy inside a step is taken linear, and the walk stops at half the beam's energy, where a step
/// loses 15% at most and the curvature is worth under 1e-3 of sigma.
///
/// For the hadronic processes the rate is min(sigma(E), sigma(E_kept)) and not sigma(E): the deuteron,
/// the triton and the ions are `fHadIncreasing` in Geant4, their cross section falls with energy, and the
/// kept value is then no bound - nothing is turned down and the rate lags. That is Geant4's number.
void count_against_sigma(const data::Material<real_t>* mats, const em::HadronRangeTable<real_t>& hrt,
                         const em::HadronLambdaTables<real_t>& lt, had::HadronicWiring<real_t> had,
                         int& qcursor) {
  std::printf("3. accepted interactions against sigma integrated along the path\n");
  struct Walk { Beam b; int mat; int tracks; };
  const Walk walks[] = {
      {{ParticleType::kPionPlus, "pi+", 200}, data::kWater, 60000},
      {{ParticleType::kPionMinus, "pi-", 300}, data::kBoneCompact, 40000},
      {{ParticleType::kKaonPlus, "K+", 1200}, data::kWater, 8000},
      {{ParticleType::kKaonMinus, "K-", 400}, data::kWater, 12000},
      {{ParticleType::kProton, "proton", 400}, data::kWater, 12000},
      {{ParticleType::kTriton, "triton", 900}, data::kWater, 10000},
      {{ParticleType::kAlpha, "alpha", 2000}, data::kBoneCompact, 8000},
      {{ParticleType::kGenericIon, "C12", 6000, ion_za_of(6, 12)}, data::kWater, 6000},
      {{ParticleType::kMuonMinus, "mu-", 30000}, data::kBoneCompact, 6000},
  };
  long coul_n = 0, coul_kept = 0;
  const char* pn[6] = {"ionis", "", "elastic", "inelastic", "brems", "pair"};
  for (const Walk& w : walks) {
    const Beam& b = w.b;
    geom::Volume<real_t> vol[1] = {{{geom::SolidType::kBox, {1e6, 1e6, 1e6}},
                                    geom::make_translation<real_t>({0, 0, 0}), 0, w.mat, 0}};
    Scene<real_t> scene{};
    scene.geometry = geom::Geometry<real_t>{vol, 1, 0};
    scene.materials = mats;
    scene.elements = &g_elements;
    scene.hadron_range = &hrt;
    scene.hadron_lambda = &lt;
    scene.processes.multiple_scattering = false;
    const data::Material<real_t>& mm = mats[w.mat];
    const bool ion = b.type == ParticleType::kGenericIon;
    const int z = ion ? ion_z_of(b.za) : 0, a = ion ? ion_a_of(b.za) : 0;
    const em::SteppedHadron<real_t> h =
        ion ? em::stepped_ion<real_t>(z, a) : em::stepped_hadron<real_t>(b.type);
    const int row = em::hadron_ioni_row(b.type);
    const bool mu = is_muon(b.type);
    const int pk = em::hadron_peak_row(b.type);
    const auto sh = static_cast<em::XsShape>(static_cast<int>(had::hadronic_shape_of(b.type)));
    const em::LepTwoPeaks<double> no{};
    double want[6] = {}, got[6] = {}, cand[6] = {};
    for (int i = 0; i < w.tracks; ++i) {
      TrackState<real_t> p = new_track(b, i);
      p.rng_key = 0x52000000u + static_cast<unsigned int>(i) * 7919u;
      double kept[2] = {DBL_MAX, DBL_MAX};
      for (int s = 0; s < 100000 && p.ekin > real_t(0.5) * b.ekin; ++s) {
        const real_t e0 = p.ekin;
        const Vec3<real_t> d0 = p.dir;
        double bound[2] = {0, 0};
        hadronic::xs::MaterialXs<real_t> mxs{};
        if (!mu) {
          for (int j = 0; j < 2; ++j) {
            const em::HadXsPeaks<real_t>* t = (j == 0) ? lt.row(w.mat).elastic : lt.row(w.mat).inelastic;
            const em::XsShape* shapes = (j == 0) ? lt.elastic_shape : lt.inelastic_shape;
            kept[j] = (pk >= 0) ? g4_update(shapes[pk], t[pk].epeak, t[pk].peaks, e0, kept[j])
                                : g4_update(sh, 0, no, e0, kept[j]);
            const real_t ek = real_t(kept[j]);
            bound[j] = (j == 0) ? had::elastic_xs_per_volume<real_t>(had.elastic, mm, b.type, ek, mxs, z, a)
                                : had::inelastic_xs_per_volume<real_t>(had.inelastic, mm, b.type, ek, z,
                                                                       a, mxs);
          }
        }
        StepReport<real_t> r;
        CountingEmitter em_;
        em_.pos = p.pos;
        real_t d = 0;
        qcursor = 0;
        Philox<real_t> g(p.rng_key, p.step, 0xB19Du);
        // The energy before the interaction is what the along-step loss (the deposit) left.
        const bool alive = step_hadron(scene, p, b.type, had, g, em_, d, r);
        const real_t e1 = e0 - d;
        const int nk = 4;
        for (int k = 0; k < nk; ++k) {
          const real_t e = e0 + (e1 - e0) * (k + real_t(0.5)) / nk;
          const double dl = double(r.true_length) / nk;
          want[0] += dl * lt.ioni_post(mm, h, row, w.mat, e, e0);
          if (mu) {
            want[4] += dl * lt.lam(lt.row(w.mat).rad_brem[0], e);
            want[5] += dl * lt.lam(lt.row(w.mat).rad_pair[0], e);
          } else {
            want[2] += dl * std::min(bound[0], double(had::elastic_xs_per_volume<real_t>(
                                                   had.elastic, mm, b.type, e, mxs, z, a)));
            want[3] += dl * std::min(bound[1], double(had::inelastic_xs_per_volume<real_t>(
                                                   had.inelastic, mm, b.type, e, z, a, mxs)));
          }
        }
        if (r.status == StepStatus::fPostStepDoItProc) {
          const bool turned = p.dir.x != d0.x || p.dir.y != d0.y || p.dir.z != d0.z;
          // Too rare for section 2: the Coulomb scatter's kept energy is forgotten here too.
          if (r.process == ProcessId::fCoulombScattering && alive) {
            ++coul_n;
            coul_kept += (p.mfp_coulomb() > real_t(0)) ? 1 : 0;
          }
          int c = -1;
          bool acc = false;
          switch (r.process) {
            case ProcessId::fIonisation: c = 0; acc = em_.child_count > 0; break;
            case ProcessId::fHadronElastic: c = 2; acc = turned; break;
            case ProcessId::fHadronInelastic: c = 3; acc = qcursor > 0; break;
            case ProcessId::fBremsstrahlung: c = 4; acc = em_.child_count > 0; break;
            case ProcessId::fPairProdByCharged: c = 5; acc = em_.child_count > 0; break;
            default: break;
          }
          if (c >= 0) { cand[c] += 1; got[c] += acc ? 1 : 0; }
          if (c == 2 || c == 3) { kept[c - 2] = DBL_MAX; }
        }
        if (!alive) { break; }
        ++p.step;
      }
    }
    for (int c = 0; c < 6; ++c) { report_count(b.name, pn[c], got[c], cand[c], want[c]); }
  }
  count_leptons(mats);
  if (coul_n < 100 || coul_kept != 0) { ++g_fails; }
  std::printf("  %s CoulombScat ended %ld steps and kept its energy on %ld\n",
              (coul_n < 100 || coul_kept != 0) ? "FAIL" : "pass", coul_n, coul_kept);
  // CoulombScat's own rejection, `coulomb_apply` with a rate at the step's end a third of the bound:
  // a scatter turned down has drawn one uniform and an accepted one more.
  Scene<real_t> scene{};
  scene.materials = mats;
  scene.elements = &g_elements;
  scene.hadron_range = &hrt;
  const Beam pi = kBeams[2];
  int accepted = 0;
  const int n = 100000;
  for (int i = 0; i < n; ++i) {
    TrackState<real_t> p = new_track(pi, i);
    p.volume = -1;
    CountingRng g{Philox<real_t>(0x52C0u + 7919u * static_cast<unsigned int>(i), 1u, 0xB19Du), 0};
    CountingEmitter em_;
    StepReport<real_t> r;
    real_t d = 0;
    coulomb_apply(scene, p, pi.type, data::kWater, real_t(3e-3), g, em_, d, r, real_t(1e-3));
    accepted += (g.n > 1) ? 1 : 0;
  }
  const double zz = (accepted - n / 3.0) / std::sqrt(n * (1.0 / 3.0) * (2.0 / 3.0));
  if (std::fabs(zz) > 4.5) { ++g_fails; }
  std::printf("  %s pi+     coul      %9d accepted of %9d, a third of them wanted: %+.2f sigma\n",
              std::fabs(zz) > 4.5 ? "FAIL" : "pass", accepted, n, zz);
}


/// Section 4. A beam that comes out of vacuum, or of air, into water: the delta electrons of the first 2 cm, in
/// layers, against sigma integrated along the path. A track that brings the vacuum's cross section with it
/// has none until it has lost a fifth of its energy (P60 had that in the hybrid: -0.32% of a 150 MeV proton's
/// dose), and section 2 compares the kept energies but not what is made of them. Counting is the sharper
/// measure: with all of them missing the dose of these 2 cm
/// was 0.8% low, so 1% of them is 0.01% of it.
void count_behind_a_face(const em::ShellTables<real_t>& shell, had::HadronicWiring<real_t> had) {
  std::printf("4. delta electrons of a beam entering water\n");
  static data::Material<real_t> mats[data::kNumMaterials];
  data::build_b1_materials<real_t>(mats);
  const int kVacuum = data::kA150Tissue;  // G4_Galactic in its place
  const int zs[1] = {1};
  const real_t w[1] = {real_t(1)};
  mats[kVacuum] = data::from_weight_fractions<real_t>(real_t(1e-25), 1, zs, w, real_t(21.8));
  data::set_state<real_t>(mats[kVacuum], data::MaterialState::kGas);
  data::set_cuts<real_t>(mats[kVacuum], real_t(0.00099), real_t(0.00099), real_t(0.00099));
  static data::HostTable<em::HadronRangeTable<real_t>> hrt_rows(data::kNumMaterials);
  em::HadronRangeTable<real_t>& hrt = *hrt_rows;
  static data::HostTable<em::HadronLambdaTables<real_t>> lt_rows(data::kNumMaterials);
  em::HadronLambdaTables<real_t>& lt = *lt_rows;
  std::vector<real_t> cuts(data::kNumMaterials);
  for (int i = 0; i < data::kNumMaterials; ++i) { cuts[i] = mats[i].cut_electron; }
  em::build_hadron_range_table<real_t>(mats, cuts.data(), hrt, &shell, data::kNumMaterials);
  if (!em::build_hadron_lambda_tables<real_t>(mats, data::kNumMaterials, lt)
      || !host::build_hadronic_peaks<real_t>(mats, data::kNumMaterials, lt)) {
    std::printf("  FAIL: tables\n");
    ++g_fails;
    return;
  }
  had.hadron_elastic = had.hadron_inelastic = false;
  struct Entry { Beam b; int from; int tracks; };
  const Entry entries[] = {{{ParticleType::kProton, "p 150", 150}, kVacuum, 60000},
                           {{ParticleType::kProton, "p 150", 150}, data::kAir, 60000},
                           {{ParticleType::kGenericIon, "C12 3600", 3600, ion_za_of(6, 12)}, kVacuum, 2000},
                           {{ParticleType::kMuonMinus, "mu- 100", 100}, kVacuum, 40000}};
  constexpr int kLayers = 4;
  const double kLayer = 5;  // mm
  for (const Entry& en : entries) {
    // The world is what the beam comes from, 10 cm of it, and the water is a box from z = 0 on.
    geom::Volume<real_t> vols[2] = {
        {{geom::SolidType::kBox, {500, 500, 500}}, geom::make_translation<real_t>({0, 0, 0}), 0, en.from, 0},
        {{geom::SolidType::kBox, {400, 400, 200}}, geom::make_translation<real_t>({0, 0, 200}), 0,
         data::kWater, 0}};
    Scene<real_t> scene{};
    scene.geometry = geom::Geometry<real_t>{vols, 2, 0};
    scene.materials = mats;
    scene.elements = &g_elements;
    scene.hadron_range = &hrt;
    scene.hadron_lambda = &lt;
    scene.processes.multiple_scattering = false;
    const data::Material<real_t>& water = mats[data::kWater];
    const bool ion = en.b.type == ParticleType::kGenericIon;
    const em::SteppedHadron<real_t> h = ion ? em::stepped_ion<real_t>(ion_z_of(en.b.za), ion_a_of(en.b.za))
                                            : em::stepped_hadron<real_t>(en.b.type);
    const int row = em::hadron_ioni_row(en.b.type);
    double want[kLayers] = {}, got[kLayers] = {};
    for (int i = 0; i < en.tracks; ++i) {
      TrackState<real_t> p = new_track(en.b, i);
      p.pos = Vec3<real_t>{0, 0, -100};
      p.rng_key = 0x52D00000u + static_cast<unsigned int>(i) * 7919u;
      for (int s = 0; s < 100000 && p.pos.z < kLayers * kLayer; ++s) {
        const real_t e0 = p.ekin, z0 = p.pos.z;
        const bool in_water = p.volume == 1;
        StepReport<real_t> r;
        CountingEmitter em_;
        em_.pos = p.pos;
        real_t d = 0;
        Philox<real_t> g(p.rng_key, p.step, 0xB19Du);
        const bool alive = step_hadron(scene, p, en.b.type, had, g, em_, d, r);
        if (in_water) {
          const real_t e1 = e0 - d;
          // The part of the step in each layer: a step here is up to 30 mm long.
          for (int l = 0; l < kLayers; ++l) {
            const double a = std::max(double(z0), l * kLayer), b = std::min(double(p.pos.z), (l + 1) * kLayer);
            const int nk = 4;
            for (int k = 0; k < nk && b > a; ++k) {
              const real_t f = (a + (b - a) * (k + 0.5) / nk - z0) / (p.pos.z - z0);
              want[l] += double(r.true_length) * (b - a) / (p.pos.z - z0) / nk
                         * lt.ioni_post(water, h, row, data::kWater, e0 + (e1 - e0) * f, e0);
            }
          }
          const int at = static_cast<int>(p.pos.z / kLayer);
          if (r.status == StepStatus::fPostStepDoItProc && r.process == ProcessId::fIonisation
              && em_.child_count > 0 && at < kLayers) {
            got[at] += 1;
          }
        }
        if (!alive || p.volume == geom::kOutsideWorld) { break; }
        ++p.step;
      }
    }
    double n = 0, m = 0;
    for (int l = 0; l < kLayers; ++l) {
      const double z = (got[l] - want[l]) / std::sqrt(want[l] > 0 ? want[l] : 1.0);
      const bool ok = want[l] > 1000 && std::fabs(z) < 4.5;
      if (!ok) { ++g_fails; }
      std::printf("  %s %-9s from %-6s %4.0f to %2.0f mm: %8.0f, sigma says %10.1f, %+.2f sigma\n",
                  ok ? "pass" : "FAIL", en.b.name, en.from == kVacuum ? "vacuum" : "air", l * kLayer,
                  (l + 1) * kLayer, got[l], want[l], z);
      n += got[l];
      m += want[l];
    }
    std::printf("       all of it: %+.2f +- %.2f%%\n", 100 * (n / m - 1), 100 / std::sqrt(m));
  }
}

}  // namespace

int main() {
  data::Material<real_t> mats[data::kNumMaterials];
  data::build_b1_materials<real_t>(mats);
  if (!host::make_element_selectors<real_t>(mats, data::kNumMaterials, g_elements)) { return 1; }
  data::HostTable<em::HadronRangeTable<real_t>> hrt(data::kNumMaterials);
  std::vector<real_t> cuts(data::kNumMaterials);
  for (int i = 0; i < data::kNumMaterials; ++i) { cuts[i] = mats[i].cut_electron; }
  static em::ShellTables<real_t> shell;
  em::build_shell_tables(shell);
  em::build_hadron_range_table<real_t>(mats, cuts.data(), *hrt, &shell, data::kNumMaterials);
  data::HostTable<em::WentzelLeptonTable<real_t>> wv(data::kNumMaterials);
  em::build_wentzel_lepton_table<real_t>(mats, data::kNumMaterials, *wv);

  // The water world, a water box at z = -100 +- 20 and a bone box at z = -20 +- 40.
  geom::Volume<real_t> vols[3] = {
      {{geom::SolidType::kBox, {200, 200, 200}},
       geom::make_translation<real_t>({0, 0, 0}), 0, data::kWater, 0},
      {{geom::SolidType::kBox, {150, 150, 20}},
       geom::make_translation<real_t>({0, 0, -100}), 0, data::kWater, 0},
      {{geom::SolidType::kBox, {150, 150, 40}},
       geom::make_translation<real_t>({0, 0, -20}), 0, data::kBoneCompact, 0},
  };
  Scene<real_t> scene{};
  scene.geometry = geom::Geometry<real_t>{vols, 3, 0};
  scene.materials = mats;
  scene.elements = &g_elements;
  scene.hadron_range = hrt.get();
  scene.wv_lepton = wv.get();

  data::HostTable<em::HadronLambdaTables<real_t>> lt(data::kNumMaterials);
  if (!em::build_hadron_lambda_tables<real_t>(mats, data::kNumMaterials, *lt)
      || !host::build_hadronic_peaks<real_t>(mats, data::kNumMaterials, *lt)) {
    std::printf("FAIL: tables\n");
    return 1;
  }
  namespace hxs = g4gpu::hadronic::xs;
  auto bn = std::make_unique<hxs::BggNucleonTable<real_t>>();
  auto bp = std::make_unique<hxs::BggPionTable<real_t>>();
  hxs::bgg_build_nucleon_table<real_t>(true, *bn, true);
  hxs::bgg_build_pion_table<real_t>(true, *bp);
  had::HadronicWiring<real_t> had{};
  had.elastic.bgg_nucleon = bn.get();
  had.elastic.bgg_pion = bp.get();
  std::vector<int> rn(static_cast<int>(had::HadronicRefusal::kNumHadronicRefusals), 0);
  std::vector<double> re(rn.size(), 0.0);
  had.books.count = rn.data();
  had.books.energy = re.data();

  std::printf("1. the four fields, read and written by nobody else\n");
  const real_t kPoison = real_t(37.25);
  for (const Beam& b : kBeams) {
    const bool coul = em::has_coulomb_scattering(b.type);
    long steps = 0, bad = 0;
    for (int i = 0; i < 40; ++i) {
      TrackState<real_t> p = new_track(b, i), q = p;
      q.mfp_ioni() = q.mfp_elastic() = q.mfp_inelastic() = kPoison;
      if (coul) { q.mfp_coulomb() = kPoison; }
      for (int s = 0; s < 400; ++s) {
        StepReport<real_t> rp, rq;
        CountingEmitter ep, eq;
        ep.pos = p.pos; ep.volume = p.volume; eq.pos = q.pos; eq.volume = q.volume;
        real_t dp = 0, dq = 0;
        Philox<real_t> gp(p.rng_key, p.step, 0xB19Du), gq(q.rng_key, q.step, 0xB19Du);
        const bool ap = step_hadron(scene, p, b.type, had, gp, ep, dp, rp);
        const bool aq = step_hadron(scene, q, b.type, had, gq, eq, dq, rq);
        ++steps;
        const bool same = ap == aq && p.ekin == q.ekin && dp == dq && p.pos.x == q.pos.x
                          && p.pos.y == q.pos.y && p.pos.z == q.pos.z && p.dir.x == q.dir.x
                          && rp.true_length == rq.true_length && ep.sum == eq.sum
                          && p.msc_tlimit == (coul ? real_t(0) : q.msc_tlimit);
        const bool kept = q.mfp_ioni() == kPoison && q.mfp_elastic() == kPoison
                          && q.mfp_inelastic() == kPoison && (!coul || q.mfp_coulomb() == kPoison);
        if (!same || !kept) { ++bad; }
        if (!ap || !aq || p.volume == geom::kOutsideWorld) { break; }
        ++p.step; ++q.step;
      }
    }
    const bool ok = bad == 0 && steps > 40;
    if (!ok) { ++g_fails; }
    std::printf("  %s %-12s %-9s %6ld steps, %ld changed by the carried value\n", ok ? "pass" : "FAIL",
                b.name, uses_wentzel_msc(b.type) ? "WentzelVI" : "Urban", steps, bad);
  }

  // From here on with the inelastic process, whose accepted interactions leave through the queue.
  static data::ParticleXsTable<real_t> tab[6];
  static hxs::PxsDataSet<real_t> ds[6];
  const hxs::Projectile<real_t> pj[5] = {hxs::proton<real_t>(), hxs::deuteron<real_t>(),
                                         hxs::triton<real_t>(), hxs::he3<real_t>(),
                                         hxs::alpha<real_t>()};
  const char* sub[5] = {"proton", "deuteron", "triton", "He3", "alpha"};
  for (int i = 0; i < 5; ++i) {
    if (!hxs::pxs_load<real_t>(hxs::PxsKind::kParticleInelastic, pj[i],
                               host::g4particlexs_subdir(sub[i]), tab[i], ds[i])) {
      std::printf("FAIL: no G4PARTICLEXS for %s\n", sub[i]);
      return 1;
    }
    had.inelastic.particle[i] = &ds[i];
  }
  auto bpi = std::make_unique<hxs::BggPionTable<real_t>>();
  hxs::bgg_build_pion_table<real_t>(false, *bpi);
  had.inelastic.bgg_pion = bpi.get();
  had.hadron_inelastic = true;
  std::vector<had::PendingInteraction<real_t>> qbuf(4);
  int qcursor = 0;
  had.queue.items = qbuf.data();
  had.queue.cursor = &qcursor;
  had.queue.capacity = static_cast<int>(qbuf.size());

  std::printf("2. the carried energies against each process's mfpKinEnergy\n");
  scene.hadron_lambda = lt.get();
  long same_mat = 0, other_mat = 0, in_turned_down = 0;
  for (const Beam& b : kBeams) {
    const bool coul = em::has_coulomb_scattering(b.type);
    const em::SteppedHadron<real_t> h =
        (b.type == ParticleType::kGenericIon)
            ? em::stepped_ion<real_t>(ion_z_of(b.za), ion_a_of(b.za))
            : em::stepped_hadron<real_t>(b.type);
    const double ratio = em::hadron_mass_ratio(h);
    const int row = em::hadron_ioni_row(b.type), pk = em::hadron_peak_row(b.type);
    const auto sh = static_cast<em::XsShape>(static_cast<int>(had::hadronic_shape_of(b.type)));
    const bool has_el = !is_muon(b.type) && had::elastic_channel_has_xs(had::elastic_channel(b.type));
    const bool has_in = !is_muon(b.type) && sh != em::XsShape::kNone;
    // A muon has no hadronic process; muBrems and muPairProd keep their energies in those two fields
    // (V1066), both fEmIncreasing: `el` stands for the brems there and `in` for the pairs.
    const bool mu = is_muon(b.type);
    long in_own = 0;
    const em::LepTwoPeaks<double> no{};
    long steps = 0, bad = 0, held = 0, own = 0;
    for (int i = 0; i < 200; ++i) {
      TrackState<real_t> p = new_track(b, i);
      double io = DBL_MAX, co = DBL_MAX, el = DBL_MAX, in = DBL_MAX;
      for (int s = 0; s < 400; ++s) {
        const int m0 = geom::material_at(scene.geometry, p.volume, p.pos);
        const double e = p.ekin, io0 = io;
        const int v0 = p.volume;
        io = g4_update(lt->ioni_shape[row], lt->row(m0).ioni_epeak[row], no, e * ratio, io);
        if (coul) { co = g4_update(em::XsShape::kIncreasing, 0, no, e, co); }
        if (has_el && sh != em::XsShape::kNone) {
          el = (pk >= 0) ? g4_update(lt->elastic_shape[pk], lt->row(m0).elastic[pk].epeak,
                                     lt->row(m0).elastic[pk].peaks, e, el)
                         : g4_update(sh, 0, no, e, el);
        }
        if (has_in) {
          in = (pk >= 0) ? g4_update(lt->inelastic_shape[pk], lt->row(m0).inelastic[pk].epeak,
                                     lt->row(m0).inelastic[pk].peaks, e, in)
                         : g4_update(sh, 0, no, e, in);
        }
        if (mu) {
          el = g4_update(em::XsShape::kIncreasing, 0, no, e, el);
          in = g4_update(em::XsShape::kIncreasing, 0, no, e, in);
        }
        if (io == io0) { ++held; }
        StepReport<real_t> r;
        CountingEmitter em_;
        em_.pos = p.pos; em_.volume = p.volume;
        real_t d = 0;
        qcursor = 0;
        Philox<real_t> g(p.rng_key, p.step, 0xB19Du);
        const bool alive = step_hadron(scene, p, b.type, had, g, em_, d, r);
        ++steps;
        if (!alive || p.volume == geom::kOutsideWorld) { break; }
        if (r.status == StepStatus::fPostStepDoItProc) {
          if (r.process == ProcessId::fIonisation) { io = DBL_MAX; ++own; }
          if (r.process == ProcessId::fCoulombScattering) { co = DBL_MAX; ++own; }
          if (mu && r.process == ProcessId::fBremsstrahlung) { el = DBL_MAX; ++own; }
          if (mu && r.process == ProcessId::fPairProdByCharged) { in = DBL_MAX; ++own; }
          if (r.process == ProcessId::fHadronElastic) { el = DBL_MAX; ++own; }
          if (r.process == ProcessId::fHadronInelastic) { in = DBL_MAX; ++own; ++in_own; }
        }
        if (p.volume != v0) {
          if (geom::material_at(scene.geometry, p.volume, p.pos) != m0) {
            io = co = el = in = DBL_MAX;
            ++other_mat;
          } else {
            ++same_mat;
          }
        }
        auto eq = [](real_t have, double want) {
          return (want == DBL_MAX) ? !(have > real_t(0)) : (double(have) == want);
        };
        const real_t read_at = lt->ioni_read_at(row, m0, p.mfp_ioni());  // V1068: the track carries the energy it was computed at
        if (!eq(read_at, io) || (coul && !eq(p.mfp_coulomb(), co))
            || !eq(mu ? p.mfp_brem() : p.mfp_elastic(), el) || !eq(mu ? p.mfp_pair() : p.mfp_inelastic(), in)) {
          if (bad < 2) {
            std::printf("  %s step %d: ioni %.6g (%.6g) coul %.6g (%.6g) elastic %.6g (%.6g) "
                        "inelastic %.6g (%.6g)\n",
                        b.name, s, double(p.mfp_ioni()), io, coul ? double(p.mfp_coulomb()) : 0.0, co,
                        double(p.mfp_elastic()), el, double(p.mfp_inelastic()), in);
          }
          ++bad;
        }
        ++p.step;
      }
    }
    in_turned_down += in_own;
    const bool ok = bad == 0 && held > 0 && own > 0;
    if (!ok) { ++g_fails; }
    std::printf("  %s %-12s %6ld steps, %ld wrong; ionisation's value kept on %ld, cleared by a "
                "process %ld times\n", ok ? "pass" : "FAIL", b.name, steps, bad, held, own);
  }
  if (same_mat < 100 || other_mat < 100) { ++g_fails; }
  std::printf("  boundaries: %ld into the same material, %ld into another\n", same_mat, other_mat);
  // An accepted inelastic interaction ends the walk, so the ones seen here were turned down.
  std::printf("  inelastic candidates turned down: %ld\n", in_turned_down);
  if (in_turned_down < 20) { ++g_fails; }

  count_against_sigma(mats, *hrt, *lt, had, qcursor);
  count_behind_a_face(shell, had);
  std::printf("%s: %d failures\n", g_fails == 0 ? "PASS" : "FAIL", g_fails);
  return g_fails == 0 ? 0 : 1;
}
