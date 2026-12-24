// The Binary cascade of nucleons and pions, whole calls replayed against a running Geant4 (P62, docs/RISK.md V957).
//
// The oracle is ref/settings/bic_calls.cc: 14,000 calls (times its second argument) of G4BinaryCascade::ApplyYourself on given random numbers, p, n, pi+ and
// pi- of 15 to 1,500 MeV on 14 nuclides from H to Pb, and below 15 MeV on eight more. Built for 1150 this test wants 11.5.0's file, built for 1110 11.1.1's:
//   test_bic_calls.exe [directory of bic_calls_*.csv]
//
// Each call must take as many random numbers as Geant4's and make the same nuclides in the same order, momenta to 1e-9 of the event's
// largest energy. A cascade is a chain of a few hundred decisions, so one wrong one shows as another event. Two decisions of Geant4 are
// ties that rounding breaks (docs/RISK.md V950): a call that differs is replayed with the beam's energy moved by its last digits, at most 100
// of 2.3e-16, and must then be Geant4's. How many need that is counted and bounded.
#include "core/g4_physics.hh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>


#include "core/units.cuh"
#include "data/level_data.cuh"
#include "host/g4data.cuh"
#include "physics/hadronic/bic/binary_cascade.cuh"
#include "physics/hadronic/bic/light_ion_reaction.cuh"  // the slot's sizes

using namespace g4gpu;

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
/// One reaction's lists, sized as the engine's interaction slot (bic::kSlot*).
struct Work {
  bic::Nucleon tn[bic::kSlotNucleons];
  deex::Vec3d mom[bic::kSlotNucleons];
  double fermi[bic::kSlotNucleons], flat[bic::kFlatBlock];
  bic::NucleusSortEntry sums[bic::kSlotNucleons];
  double pf[bic::kMaxFieldTable], nf[bic::kMaxFieldTable];
  bic::CascadeTrack pool[bic::kSlotPoolCap];
  bic::imr::CollisionInitialState colls[bic::kSlotCollisionCap];
  bic::BicScratch scratch;
  bic::CascadeProduct products[bic::kSlotProductCap], preco_products[bic::kSlotPrecoCap];
  deex::Fragment evap[64], results[128], step[128];
  deex::DeexProduct deex_out[128], out[256];

  __host__ __device__ bic::BicStorage store(const bic::imr::ConcreteChannel* channels, int n_channels,
                                               bic::CascadeBuffers* buffers) {
    bic::BicStorage s;
    s.nucleons = tn;
    s.scratch.momentum = mom;
    s.scratch.fermi_p = fermi;
    s.scratch.test_sums = sums;
    s.scratch.flat_block = flat;
    s.scratch.capacity = bic::kSlotNucleons;
    s.proton_field = pf;
    s.neutron_field = nf;
    s.field_capacity = bic::kMaxFieldTable;
    s.cascade.pool = pool;
    s.cascade.pool_capacity = bic::kSlotPoolCap;
    s.cascade.collisions = colls;
    s.cascade.collision_capacity = bic::kSlotCollisionCap;
    s.cascade.channels = channels;
    s.cascade.n_channels = n_channels;
    s.cascade.buffers = buffers;
    s.cascade.scratch = &scratch;
    s.cascade.products = products;
    s.cascade.product_capacity = bic::kSlotProductCap;
    s.cascade.preco_products = preco_products;
    s.cascade.preco_capacity = bic::kSlotPrecoCap;
    return s;
  }
  __host__ __device__ preco::PrecoWorkspace preco() {
    preco::PrecoWorkspace w;
    w.deex = deex::DeexWorkspace{evap, 64, results, 128, step, 128, deex_out, 128};
    w.products = out;
    w.products_capacity = 256;
    return w;
  }
};

struct Case {
  int pdg = 0, tz = 0, ta = 0, alive = 0, n = 0, first = 0;
  double ekin = 0.0;
  std::uint64_t seed = 0;
  long n_uniforms = 0;
};
struct Product {
  int z = 0, a = 0, pdg = 0;
  double time = 0.0;  // ns after the reaction, G4HadSecondary::GetTime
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
    std::printf("FAIL: no %s - run dump_bic_calls.exe\n", path.c_str());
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
__host__ __device__ inline physics::hadronic::HadProjectile<double>
beam(const Case& c) {
  physics::hadronic::HadProjectile<double> p;
  p.pdg = c.pdg;
  p.baryon_number = c.pdg == 2212 || c.pdg == 2112 ? 1 : 0;
  p.charge = c.pdg == 2112 ? 0 : (c.pdg == -211 ? -1 : 1);
  p.mass = c.pdg == 2212 ? units::proton_mass_c2<double>() : c.pdg == 2112 ? units::neutron_mass_c2<double>() : bic::pdg_mass_pion_charged();
  p.kin_energy = c.ekin;
  return p;
}
bic::CascadeSpecies species() {
  bic::CascadeSpecies sp;
  sp.proton_mass = units::proton_mass_c2<double>();
  sp.neutron_mass = units::neutron_mass_c2<double>();
  sp.pi_plus_mass = bic::pdg_mass_pion_charged();
  sp.pi_zero_mass = bic::pdg_mass_pion_zero();
  return sp;
}
physics::hadronic::HadNucleus nucleus(const Case& c) {
  physics::hadronic::HadNucleus t;
  t.z = c.tz;
  t.a = c.ta;
  t.l = 0;
  return t;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1) { dir = argv[1]; }
  std::printf("The Binary cascade of nucleons and pions (engine built for %d)\n", g4_physics());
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
  for (const auto& r : read_csv("bic_calls_products.csv")) {
    Product p;
    p.z = i(r[1]);
    p.a = i(r[2]);
    p.pdg = i(r[3]);
    p.lv = deex::LorentzVector(d(r[4]), d(r[5]), d(r[6]), d(r[7]));
    if (r.size() > 8) { p.time = std::fmax(0.0, d(r[8])); } else { p.time = -1.0; }
    want.push_back(p);
  }
  int first = 0;
  for (const auto& r : read_csv("bic_calls_cases.csv")) {
    Case c;
    c.pdg = i(r[1]);
    c.ekin = d(r[2]);
    c.tz = i(r[3]);
    c.ta = i(r[4]);
    c.seed = std::strtoull(r[5].c_str(), nullptr, 10);
    c.n_uniforms = std::atol(r[6].c_str());
    c.alive = i(r[7]);
    c.n = i(r[8]);
    c.first = first;
    first += c.n;
    cases.push_back(c);
  }
  check(first == static_cast<int>(want.size()) && cases.size() >= 8000, "oracle: products and cases agree", "");

  static bic::imr::ConcreteChannel channels[bic::imr::kConcreteChannelCount];
  const int n_channels = bic::imr::build_concrete_channels(channels, bic::imr::kConcreteChannelCount);
  auto work = std::make_unique<Work>();

  // The cross-section tables, every pair, built once: as the engine's drain does.
  auto shared = std::make_unique<bic::CascadeBuffers>();
  {
    const bic::CascadeSpecies sp = species();
    bic::CascadeRefusal cr;
    const int pi[3] = {211, -211, 111}, nu[2] = {2212, 2112};
    for (int a : pi) {
      for (int b : nu) {
        bic::ensure_meson_buffer(*shared, a, b, sp.mass_of(a), sp.mass_of(b), bic::CascadeSpecies::iso3_of(a),
                                 bic::CascadeSpecies::iso3_of(b), sp.pi_plus_mass, sp.proton_mass, cr);
      }
    }
    for (int a : nu) {
      for (int b : nu) {
        bic::ensure_nn_buffer(*shared, channels, n_channels, a, b, sp.mass_of(a), sp.mass_of(b), cr);
      }
    }
  }

  // ---- every call replayed
  long other = 0, refused = 0, products = 0, rounded = 0, touchy = 0, precompound = 0, hydrogen = 0, cascade = 0, alive_calls = 0;
  long by[4][2] = {};
  double worst = 0.0;
  long late = 0, wrong_time = 0;
  for (std::size_t k = 0; k < cases.size(); ++k) {
    Case c = cases[k];
    SplitMixRng rng;
    bic::BicFinalState fs;
    bic::BicRefusal ref;
    bic::BicReport rep;
    double off = 0.0;
    const auto replay = [&]() {
      rng = SplitMixRng();
      rng.state = c.seed;
      fs = bic::BicFinalState();
      ref = bic::BicRefusal();
      rep = bic::BicReport();
      bic::BicStorage store = work->store(channels, n_channels, shared.get());
      bic::apply_yourself(beam(c), nucleus(c), lt, pool, work->preco(), store, rng, fs, ref, rep);
      const int alive = fs.status == physics::hadronic::HadFinalStateStatus::kIsAlive ? 1 : 0;
      bool same = rng.count == c.n_uniforms && fs.n_secondaries == c.n && alive == c.alive;
      double scale = 1.0;
      for (int j = 0; same && j < c.n; ++j) {
        const Product& w = want[c.first + j];
        const auto& s = fs.secondaries[j];
        same = w.z == s.z && w.a == s.a && (w.a > 0 || w.pdg == s.pdg);
        scale = std::fmax(scale, w.lv.e);
      }
      off = 0.0;
      for (int j = 0; same && j < c.n; ++j) {
        const Product& w = want[c.first + j];
        const auto& s = fs.secondaries[j];
        const deex::Vec3d q = std::sqrt(s.kin_energy * (s.kin_energy + 2.0 * s.mass)) * s.direction;
        off = std::fmax(off, std::sqrt(mag2(q - w.lv.v)) / scale);
        off = std::fmax(off, std::fabs(s.kin_energy + s.mass - w.lv.e) / scale);
      }
      return same && off <= 1e-9;
    };
    bool good = replay();
    if (!good && std::getenv("CALLS_SHOW") != nullptr) {
      for (int j = 0; j < fs.n_secondaries; ++j) {
        const auto& s = fs.secondaries[j];
        const deex::Vec3d q = std::sqrt(s.kin_energy * (s.kin_energy + 2.0 * s.mass)) * s.direction;
        std::printf("           port %d,%d pdg %d  %.12g %.12g %.12g  %.12g\n", s.z, s.a, s.pdg, q.x, q.y, q.z, s.kin_energy + s.mass);
      }
    }
    const int own_draws = static_cast<int>(rng.count), own_n = fs.n_secondaries;
    if (!good && other < 40) {  // a broken build differs in thousands: no search for those
      for (int step = 1; !good && step <= 200; ++step) {
        c.ekin = cases[k].ekin * (1.0 + (step % 2 ? 1.0 : -1.0) * ((step + 1) / 2) * 2.3e-16);
        good = replay();
      }
      if (good) {
        ++rounded;
        std::printf("         case %zu: Geant4's when the beam energy changes by %.2g of itself\n", k + 1, c.ekin / cases[k].ekin - 1.0);
      }
      c = cases[k];
    }
    const double own_off = off;
    for (int j = 0; good && j < c.n; ++j) {
      const double t = want[c.first + j].time;
      late += t > 1e-4;
      wrong_time += std::fabs(fs.secondaries[j].time - t) > 1e-6;
    }
    if (good) {  // how many of Geant4's own events hang on the last digit: the measure of what `rounded` may be
      for (const double e : {1.0 + 2.3e-16, 1.0 - 2.3e-16}) {
        c.ekin = cases[k].ekin * e;
        if (!replay()) { ++touchy; }
      }
      c = cases[k];
      replay();
    }
    products += fs.n_secondaries;
    if (ref.any()) { ++refused; }
    if (c.alive != 0) { ++alive_calls; }
    if (c.ta == 1) { ++hydrogen; }
    else if (rep.inner_tries == 0) { ++precompound; }
    else { ++cascade; }
    const int kind = c.pdg == 2212 ? 0 : c.pdg == 2112 ? 1 : c.pdg == 211 ? 2 : 3;
    ++by[kind][0];
    if (!good) {
      ++by[kind][1];
      if (++other <= 12) {
        std::printf("         case %zu: %d of %.4g MeV on (%d,%d): %d random numbers (Geant4 %ld), %d secondaries (%d)\n", k + 1, c.pdg, c.ekin,
                    c.tz, c.ta, own_draws, c.n_uniforms, own_n, c.n);
      }
    } else {
      worst = std::fmax(worst, own_off);
    }
  }
  std::printf("%zu calls, %ld secondaries: cascade %ld, precompound alone %ld, on hydrogen %ld; %ld without a reaction\n", cases.size(), products,
              cascade, precompound, hydrogen, alive_calls);
  const char* const kName[] = {"proton", "neutron", "pi+", "pi-"};
  for (int k = 0; k < 4; ++k) { std::printf("         %-8s %5ld calls, %ld differ\n", kName[k], by[k][0], by[k][1]); }
  check(other == 0, "same decisions, nuclides and momenta", num("calls that differ", double(other)));
  std::printf("         moving the energy by one last digit, up and down, makes another event of %ld and of %ld calls\n", (touchy + 1) / 2, touchy / 2);
  // As many as one last digit changes, and four sigma: the compilers' arithmetic is no worse than that.
  check(rounded <= 0.5 * touchy + 4 * std::sqrt(0.5 * touchy + 1), "no more differ than one last digit moves", num("calls", double(rounded)));
  check(worst < 1e-9, "momentum and energy, of the event's largest", num("worst", worst));
  // How long the levels lived before the photon and the nucleus left (docs/RISK.md V954); a file without times is an old one: ref/oracle/run.bat.
  check(late > 1000 && wrong_time == 0, "when each is born, to 1e-6 ns", num("later than 0.1 ps", double(late)) + num("; not Geant4's", double(wrong_time)));
  check(refused == 0, "nothing refused", num("refused", double(refused)));
  check(cascade > 5000 && precompound > 500 && hydrogen > 300, "every road is taken", "");
  std::printf("%s\n", fails == 0 ? "PASS" : "FAIL");
  return fails == 0 ? 0 : 1;
}
