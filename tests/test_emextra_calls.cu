// The photon's and the leptons' reactions, whole calls replayed against a running Geant4 (P62, docs/RISK.md V975).
//
// The oracle is ref/settings/dump_emextra.cc: 10,000 calls (times its second argument) on given random numbers of G4LowEGammaNuclearModel,
// of G4CascadeInterface for photons on hydrogen and deuterium, and of the electro- and the muon-nuclear model up to 9.9 GeV. Built for 1150 this
// test wants 11.5.0's files, built for 1110 11.1.1's:
//   test_emextra_calls.exe [directory of emextra_calls_*.csv]
//
// Each call must take as many random numbers as Geant4's and make the same particles in the same order, the lepton that goes on among them,
// momenta to 1e-9 of the event's largest energy. A call that differs is replayed with the beam's energy moved by its last digits, as in
// test_bert_calls.
#include "core/g4_physics.hh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/units.cuh"
#include "data/level_data.cuh"
#include "host/g4data.cuh"
#include "physics/hadronic/emextra/lepton_nuclear.cuh"
#include "physics/hadronic/emextra/photon_nuclear.cuh"

using namespace g4gpu;
namespace bert = g4gpu::physics::hadronic::bert;
namespace ee = g4gpu::physics::hadronic::emextra;
namespace hadr = g4gpu::physics::hadronic;

namespace {

struct SplitMixRng {
  std::uint64_t state = 0;
  long count = 0;
  __host__ __device__ double uniform() {
    ++count;
    std::uint64_t x = (state += 0x9E3779B97F4A7C15ull);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    x ^= x >> 31;
    const double u = static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
    return u > 0.0 ? u : 1.0 / 18014398509481984.0;
  }
};

/// What the engine's interaction slot holds for this model (interaction_apply.cuh).
struct Work {
  bert::NucleiModel model;
  bert::BertiniWorkspace ws;
  bert::CollisionOutput global, out, dex, tmp;
  bert::ColliderOutput epo;
  deex::Fragment evap[4096], results[1024], step[512];
  deex::DeexProduct deex_out[1024], preco_out[1024];
  hadr::HadFinalState<double, 856> fs;

  preco::PrecoWorkspace preco() {
    preco::PrecoWorkspace w;
    w.deex = deex::DeexWorkspace{evap, 4096, results, 1024, step, 512, deex_out, 1024};
    w.products = preco_out;
    w.products_capacity = 1024;
    return w;
  }
};

struct Case {
  int model = 0, pdg = 0, tz = 0, ta = 0, alive = 0, n = 0, first = 0;
  double ekin = 0.0, on_ekin = 0.0;
  deex::Vec3d on_dir;
  std::uint64_t seed = 0;
  long n_uniforms = 0;
};
struct Product {
  int z = 0, a = 0, pdg = 0;
  deex::LorentzVector lv;
};

int fails = 0;
void check(bool ok, const std::string& what, const std::string& detail) {
  if (!ok) { ++fails; }
  std::printf("  %-6s %-58s %s\n", ok ? "ok" : "FAIL", what.c_str(), detail.c_str());
}

std::string dir = G4GPU_G4_PHYSICS >= 1150 ? "ref/oracle/bic_11.5.0" : "ref/oracle";
std::vector<std::vector<std::string>> read_csv(const char* name) {
  std::vector<std::vector<std::string>> rows;
  const std::string path = dir + "/" + name;
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) {
    std::printf("FAIL: no %s - run dump_emextra.exe\n", path.c_str());
    std::exit(1);
  }
  static char line[8192];
  bool header = true;
  while (std::fgets(line, sizeof line, f)) {
    if (header) { header = false; continue; }
    std::vector<std::string> cols(1);
    for (const char* p = line; *p && *p != '\n' && *p != '\r'; ++p) {
      if (*p == ',') { cols.emplace_back(); } else { cols.back() += *p; }
    }
    rows.push_back(cols);
  }
  std::fclose(f);
  return rows;
}
double d(const std::string& s) { return std::strtod(s.c_str(), nullptr); }
int i(const std::string& s) { return std::atoi(s.c_str()); }
std::string num(const char* label, double v) {
  char b[96];
  std::snprintf(b, sizeof b, "%s %.3g", label, v);
  return b;
}

hadr::HadProjectile<double> beam(const Case& c) {
  hadr::HadProjectile<double> p;
  p.pdg = c.pdg;
  p.mass = c.model < 2 ? 0.0 : c.model == 2 ? units::electron_mass_c2<double>() : 105.6583715;
  p.charge = c.model < 2 ? 0.0 : c.pdg > 0 ? -1.0 : 1.0;
  p.kin_energy = c.ekin;
  return p;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1) { dir = argv[1]; }
  std::printf("Photons and leptons on nuclei (engine built for %d)\n", g4_physics());
  data::LevelTableStorage levels;
  data::read_all_level_data(
      levels, host::g4photon_evaporation_dir(), data::kLevelZMax,
      [](int Z, int A) { return deex::shell_correction(A, Z); },
      [](int Z, int A) { return deex::level_manager_level_density(Z, A); });
  const data::LevelTable lt = levels.view();
#if G4GPU_G4_PHYSICS >= 1150
  deex::FermiAnPoolStorage st;
  deex::build_fermi_an_pool(st);
  deex::FermiPool pool;
  pool.an = st.view();
#else
  deex::FermiPoolStorage st;
  deex::build_fermi_pool(st, lt);
  const deex::FermiPool pool = st.view();
#endif

  std::vector<Case> cases;
  std::vector<Product> want;
  for (const auto& r : read_csv("emextra_calls_products.csv")) {
    Product p;
    p.z = i(r[1]);
    p.a = i(r[2]);
    p.pdg = i(r[3]);
    p.lv = deex::LorentzVector(d(r[4]), d(r[5]), d(r[6]), d(r[7]));
    want.push_back(p);
  }
  int first = 0;
  for (const auto& r : read_csv("emextra_calls_cases.csv")) {
    Case c;
    c.model = i(r[1]);
    c.pdg = i(r[2]);
    c.ekin = d(r[3]);
    c.tz = i(r[4]);
    c.ta = i(r[5]);
    c.seed = std::strtoull(r[6].c_str(), nullptr, 10);
    c.n_uniforms = std::atol(r[7].c_str());
    c.alive = i(r[8]);
    c.on_ekin = d(r[9]);
    c.on_dir = deex::Vec3d{d(r[10]), d(r[11]), d(r[12])};
    c.n = i(r[13]);
    c.first = first;
    first += c.n;
    cases.push_back(c);
  }
  check(first == static_cast<int>(want.size()) && cases.size() >= 10000, "oracle: products and cases agree", "");

  auto work = std::make_unique<Work>();
  ee::GammaWorkspace ws;
  ws.model = &work->model;
  ws.global_out = &work->global;
  ws.out = &work->out;
  ws.dex_out = &work->dex;
  ws.tmp = &work->tmp;
  ws.epo = &work->epo;
  ws.bert_ws = &work->ws;
  ws.preco = work->preco();
  auto mu_table = std::make_unique<ee::MuVdTable>();
  ee::mu_vd_make_sampling_table(*mu_table, 105.6583715, ee::g_per_mole());

  const char* const one = std::getenv("CALLS_ONE");
  long other = 0, refused = 0, products = 0, rounded = 0, touchy = 0, shaky = 0, loose = 0, undecided = 0, hydrogen = 0, alive_calls = 0, nothing = 0;
  std::map<int, std::pair<long, long>> by;
  double worst = 0.0;
  for (std::size_t k = 0; k < cases.size(); ++k) {
    if (one != nullptr && std::atoi(one) != int(k) + 1) { continue; }
    Case c = cases[k];
    SplitMixRng rng;
    ee::EmExtraRefusal refusal = ee::EmExtraRefusal::kNone;
    ee::NoPhotonReason no_photon = ee::NoPhotonReason::kNone;
    auto& fs = work->fs;
    double off = 0.0;
    bool same = false;
    const auto replay = [&]() {
      rng = SplitMixRng();
      rng.state = c.seed;
      hadr::HadNucleus t;
      t.z = c.tz;
      t.a = c.ta;
      t.l = 0;
      no_photon = ee::NoPhotonReason::kNone;
      const auto p = beam(c);
      if (c.model == 0) {
        refusal = ee::low_e_gamma_apply(p, t, fs, lt, pool, ws.preco, rng).refusal;
      } else if (c.model == 1) {
        refusal = ee::light_target_collide(p, t, fs, bert::default_cascade_params(), ws.bert_ws, *ws.epo, *ws.global_out, rng).refusal;
      } else {
        const ee::LeptonVdResult r = c.model == 2 ? ee::electro_vd_apply(p, t, fs, ws, lt, pool, rng)
                                                  : ee::muon_vd_apply(p, t, fs, *mu_table, ws, lt, pool, rng);
        refusal = r.refusal;
        no_photon = r.no_photon;
      }
      const int alive = fs.status == hadr::HadFinalStateStatus::kIsAlive ? 1 : 0;
      same = rng.count == c.n_uniforms && fs.n_secondaries == c.n && alive == c.alive;
      double scale = 1.0;
      for (int j = 0; same && j < c.n; ++j) {
        const Product& w = want[c.first + j];
        const auto& s = fs.secondaries[j];
        same = w.a > 0 ? w.z == s.z && w.a == s.a : w.pdg == s.pdg;
        scale = std::fmax(scale, w.lv.e);
      }
      off = 0.0;
      if (same && c.alive) {
        off = std::fabs(fs.energy_change - c.on_ekin) / scale;
        const auto& u = fs.momentum_change;
        // The angle comes from a cosine: near zero its last digit is as many more of the sine.
        const double sine = std::sqrt(u.x * u.x + u.y * u.y);
        off = std::fmax(off, std::sqrt(mag2(deex::Vec3d{u.x, u.y, u.z} - c.on_dir)) * std::fmin(1.0, sine / 1e-4));
      }
      for (int j = 0; same && j < c.n; ++j) {

        const Product& w = want[c.first + j];
        const auto& s = fs.secondaries[j];
        const deex::Vec3d q = std::sqrt(s.kin_energy * (s.kin_energy + 2.0 * s.mass)) * s.direction;
        off = std::fmax(off, std::sqrt(mag2(q - w.lv.v)) / scale);
        off = std::fmax(off, std::fabs(s.kin_energy + s.mass - w.lv.e) / scale);
      }
      return same && off <= 1e-9;
    };
    // One last digit of what the model starts from. A lepton's virtual photon comes from the logarithm of its energy: its last digit takes
    // sixteen of the lepton's. A photon on hydrogen or deuterium turns one of those into 1e-8 of a momentum.
    const double scale_of = std::fmax(cases[k].ekin, beam(c).mass), digit = (c.model < 2 ? 1 : 16) * 2.3e-16 * scale_of;

    bool good = replay();
    if (one != nullptr) {
      std::printf("refusal %d, off %.3g; the lepton %.12g (%.12g %.12g %.12g), Geant4 %.12g (%.12g %.12g %.12g)\n", int(refusal), off, fs.energy_change,
                  fs.momentum_change.x, fs.momentum_change.y, fs.momentum_change.z, c.on_ekin, c.on_dir.x, c.on_dir.y, c.on_dir.z);
      for (int j = 0; j < fs.n_secondaries || j < c.n; ++j) {
        if (j < fs.n_secondaries) {
          const auto& s = fs.secondaries[j];
          const deex::Vec3d q = std::sqrt(s.kin_energy * (s.kin_energy + 2.0 * s.mass)) * s.direction;
          std::printf("  port   %d,%d pdg %d  %.12g %.12g %.12g  %.12g\n", s.z, s.a, s.pdg, q.x, q.y, q.z, s.kin_energy + s.mass);
        }
        if (j < c.n) {
          const Product& w = want[c.first + j];
          std::printf("  Geant4 %d,%d pdg %d  %.12g %.12g %.12g  %.12g\n", w.z, w.a, w.pdg, w.lv.v.x, w.lv.v.y, w.lv.v.z, w.lv.e);
        }
      }
    }
    const int own_draws = static_cast<int>(rng.count), own_n = fs.n_secondaries, own_refusal = int(refusal);
    const double own_off = off;
    if (!good && same && other < 100) {
      // The same decisions, momenta further off than 1e-9: a loop of thousands of tries, a breakup just above its threshold. It is rounding if
      // the engine moves itself as far when the beam's energy changes by its last digit.
      const double was = off;
      static std::vector<deex::Vec3d> mine;
      mine.clear();
      const auto momentum = [&](int j) {
        const auto& s = fs.secondaries[j];
        return deex::Vec3d(std::sqrt(s.kin_energy * (s.kin_energy + 2.0 * s.mass)) * s.direction);
      };
      for (int j = 0; j < c.n; ++j) { mine.push_back(momentum(j)); }
      double own = 0.0;
      for (int step = 1; step <= 200; ++step) {
        c.ekin = std::fabs(cases[k].ekin + (step % 2 ? 1.0 : -1.0) * ((step + 1) / 2) * digit);
        replay();
        if (!same) { continue; }
        for (int j = 0; j < c.n; ++j) { own = std::fmax(own, std::sqrt(mag2(momentum(j) - mine[j])) / (c.ekin + beam(c).mass)); }
      }
      c = cases[k];
      replay();
      good = was < 1e-3 && own > 0.1 * was;
      if (good) {
        ++loose;
        off = 0.0;
        std::printf("         case %zu: Geant4's decisions, momenta %.2g off; the beam's last digits move the engine's by %.2g\n", k + 1, was, own);
      } else {
        std::printf("         case %zu: Geant4's decisions, momenta %.2g off, but the beam's last digits move the engine's by %.2g only\n", k + 1, was, own);
      }
    }
    if (!good && other < 100) {  // a broken build differs in thousands: no search for those
      int moved = 0;
      for (int step = 1; !good && step <= 200; ++step) {
        c.ekin = std::fabs(cases[k].ekin + (step % 2 ? 1.0 : -1.0) * ((step + 1) / 2) * digit);
        good = replay();
        if (static_cast<int>(rng.count) != own_draws) { ++moved; }
      }
      if (!good && moved > 100) {  // no event of its own to compare: most last digits give the engine another one
        ++undecided;
        good = true;
        off = 0.0;
        std::printf("         case %zu: the engine makes another event at %d of 200 last digits of the beam energy\n", k + 1, moved);
      } else if (good) {
        ++rounded;
        std::printf("         case %zu: Geant4's when the beam energy changes by %.2g of the larger of itself and the mass\n", k + 1,
                    (c.ekin - cases[k].ekin) / scale_of);
      }
      c = cases[k];
    }
    const double near_off = off;
    if (good) {  // how many of the engine's own events hang on the last digit: the measure of what `rounded` may be
      for (const double e : {digit, -digit}) {
        c.ekin = std::fabs(cases[k].ekin + e);
        if (!replay()) { ++(same ? shaky : touchy); }
      }
      c = cases[k];
      replay();
    }
    products += fs.n_secondaries;
    if (refusal != ee::EmExtraRefusal::kNone) { ++refused; }
    if (no_photon != ee::NoPhotonReason::kNone) { ++nothing; }
    if (c.alive != 0) { ++alive_calls; }
    if (c.ta == 1) { ++hydrogen; }
    ++by[c.model].first;
    if (!good) {
      ++by[c.model].second;
      if (++other <= 40) {
        std::printf("         case %zu: %d of %.4g MeV on (%d,%d): %d random numbers (Geant4 %ld), %d secondaries (%d), refusal %d, off %.2g\n", k + 1,
                    c.pdg, c.ekin, c.tz, c.ta, own_draws, c.n_uniforms, own_n, c.n, own_refusal,
                    own_off);
      }
    } else {
      worst = std::fmax(worst, near_off);
    }
  }
  if (one != nullptr) { return 0; }
  std::printf("%zu calls, %ld secondaries, on hydrogen %ld; the lepton goes on in %ld, %ld times without a photon\n", cases.size(), products, hydrogen, alive_calls,
              nothing);
  for (const auto& b : by) { std::printf("         %-28s %5ld calls, %ld differ\n",
                                      b.first == 0 ? "photon below 200 MeV" : b.first == 1 ? "photon on H1 or H2" : b.first == 2 ? "electron or positron" : "muon", b.second.first, b.second.second); }
  check(other == 0, "same decisions, particles and momenta", num("calls that differ", double(other)));
  std::printf("         moving the energy by one last digit makes another event of %.1f calls and other momenta in %.1f\n", 0.5 * touchy, 0.5 * shaky);
  check(rounded <= 0.5 * touchy + 4 * std::sqrt(0.5 * touchy + 1), "no more differ than one last digit moves", num("calls", double(rounded)));
  check(undecided <= 2, "few events hang on any last digit", num("calls", double(undecided)));
  check(loose <= 0.5 * shaky + 4 * std::sqrt(0.5 * shaky + 1), "no more momenta differ than one last digit moves", num("calls", double(loose)));
  check(worst < 1e-9, "momentum and energy, of the event's largest", num("worst", worst));
  check(refused == 0, "nothing refused", num("refused", double(refused)));
  check(by.size() == 4 && hydrogen > 300 && nothing > 50, "every model, hydrogen, and vertices without a photon", "");
  std::printf("%s\n", fails == 0 ? "PASS" : "FAIL");
  return fails == 0 ? 0 : 1;
}
