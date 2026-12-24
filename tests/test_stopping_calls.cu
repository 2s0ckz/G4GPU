// Captures and annihilations at rest, whole calls replayed against a running Geant4 (docs/RISK.md V973).
//
// The oracle is ref/settings/dump_stopping.cc: 10,000 calls (times its second argument) of G4HadronStoppingProcess::AtRestDoIt on given
// random numbers, of the process QBBC gives each particle: mu-, pi-, K-, Sigma-, Xi-, Omega-, antibaryons and antinuclei in ten materials. The
// choice of the atom and the isotope, the atomic cascade, a muon's decay in orbit, Bertini or FTFP and the de-excitation. Built for 1150 this test
// wants 11.5.0's files, built for 1110 11.1.1's:
//   test_stopping_calls.exe [directory of stopping_calls_*.csv]
//
// had::run_at_rest is called as the engine's kernel does. Every call must take as many random numbers as Geant4's and make the same particles in
// the same order, momenta to 1e-9 of the event's largest energy. FTFP's own last digits (tests/test_ftfp_calls.cu) leave at
// most one call in 200 of the antiparticles another event.
#include "core/g4_physics.hh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <vector>

// The ties of a nucleus of three: how many this call met, and which of them to break the other way.
namespace tie {
inline int met = 0;
inline unsigned turn = 0;
}  // namespace tie
__host__ __device__ inline bool reduce_sum_closer(double off, double best) {
#ifndef __CUDA_ARCH__
  if (std::fabs(off - best) <= 1e-9 * (1.0 + best)) {
    const bool other_way = tie::met < 32 && ((tie::turn >> tie::met) & 1u);
    ++tie::met;
    return (off < best) != other_way;
  }
#endif
  return off < best;
}
#define G4GPU_TEST_REDUCE_SUM_CLOSER(off, best) reduce_sum_closer(off, best)

#include "core/units.cuh"
#include "data/level_data.cuh"
#include "host/g4data.cuh"
#include "physics/hadronic/interaction_apply.cuh"

using namespace g4gpu;
namespace entry = g4gpu::hadronic::ftf::entry;
namespace hadr = g4gpu::physics::hadronic;
namespace stop = g4gpu::physics::hadronic::stopping;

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

struct Case {
  int pdg = 0, material = 0, n = 0, first = 0;
  double deposit = 0.0;
  std::uint64_t seed = 0;
  long n_uniforms = 0;
};
struct Material {
  std::vector<int> z, n_iso, offset, iso_a;
  std::vector<double> atoms, abundance;
  std::unique_ptr<bool[]> natural;

  hadr::MaterialComposition<double> view() const {
    hadr::MaterialComposition<double> m;
    m.n_elements = static_cast<int>(z.size());
    m.element_z = z.data();
    m.n_atoms_per_volume = atoms.data();
    m.n_isotopes = n_iso.data();
    m.isotope_offset = offset.data();
    m.natural_abundance = natural.get();
    m.isotope_a = iso_a.data();
    m.isotope_abundance = abundance.data();
    return m;
  }
};
struct Product {
  int z = 0, a = 0, pdg = 0;
  double time = 0.0;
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
    std::printf("FAIL: no %s - run dump_stopping.exe\n", path.c_str());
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
  // An antinucleus is -100ZZZAAA0; the others have a row in FTFP's table, the muon with the hadrons.
  const int code = c.pdg < 0 ? -c.pdg : c.pdg, sign = c.pdg < 0 ? -1 : 1;
  if (code > 1000000000) {
    const int a = code / 10 % 1000, z = code / 10000 % 1000;
    p.baryon_number = sign * a;
    p.charge = sign * z;
    p.mass = deex::nuclear_mass(a, z);
  } else {
    const auto* h = data::ftf_find_hadron(c.pdg);
    p.baryon_number = h->baryon;
    p.charge = static_cast<int>(h->charge);
    p.mass = h->mass;
  }
  p.kin_energy = 0.0;
  return p;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1) { dir = argv[1]; }
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("Captures at rest (engine built for %d)\n", g4_physics());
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
  for (const auto& r : read_csv("stopping_calls_products.csv")) {
    Product p;
    p.z = i(r[1]);
    p.a = i(r[2]);
    p.pdg = i(r[3]);
    p.lv = deex::LorentzVector(d(r[4]), d(r[5]), d(r[6]), d(r[7]));
    p.time = d(r[8]);
    want.push_back(p);
  }
  int first = 0;
  for (const auto& r : read_csv("stopping_calls_cases.csv")) {
    Case c;
    c.pdg = i(r[1]);
    c.material = i(r[2]);
    c.seed = std::strtoull(r[3].c_str(), nullptr, 10);
    c.n_uniforms = std::atol(r[4].c_str());
    c.deposit = d(r[5]);
    c.n = i(r[6]);
    c.first = first;
    first += c.n;
    cases.push_back(c);
  }
  check(first == static_cast<int>(want.size()) && cases.size() >= 10000, "oracle: products and cases agree", "");

  std::vector<Material> materials;
  for (const auto& r : read_csv("stopping_calls_materials.csv")) {
    const int m = i(r[0]), z = i(r[1]);
    if (m >= static_cast<int>(materials.size())) { materials.emplace_back(); }
    Material& t = materials[m];
    if (t.z.empty() || t.z.back() != z) {
      if (t.z.empty()) { t.natural = std::make_unique<bool[]>(32); }
      t.natural[t.z.size()] = r[3] == "1";
      t.z.push_back(z);
      t.atoms.push_back(d(r[2]));
      t.offset.push_back(static_cast<int>(t.iso_a.size()));
      t.n_iso.push_back(0);
    }
    ++t.n_iso.back();
    t.iso_a.push_back(i(r[4]));
    t.abundance.push_back(d(r[5]));
  }

  auto slot = std::make_unique<had::InteractionSlot<double>>();
  auto ftf_slot = std::make_unique<entry::Workspace>();
  auto lund = std::make_unique<hadronic::ftf::LundTables<double>>();
  had::InteractionPool<double> slots;
  slots.slots = slot.get();
  slots.n_slots = 1;
  slots.ftf = entry::host_handle(ftf_slot.get(), 1, lund.get());
  slots.fermi = pool;

  const char* const one = std::getenv("CALLS_ONE");  // one case, with its strings and both lists
  long refused = 0, products = 0, exact = 0, same_event = 0, tied = 0, other_ftfp = 0, ftfp = 0, other = 0, loose = 0, in_orbit = 0, twins = 0, mirrored = 0;
  double worst = 0.0, worst_time = 0.0, worst_deposit = 0.0;
  long late = 0;  // products born after the particle stopped
  std::map<int, std::pair<long, long>> by;
  for (std::size_t k = 0; k < cases.size(); ++k) {
    if (one != nullptr && std::atoi(one) != int(k) + 1) { continue; }
    const Case& c = cases[k];
    SplitMixRng rng;
    stop::AtRestResult res;
    had::InteractionOutcome outcome;
    auto& fs = slot->fs;
    const auto is_nucleon = [](int pdg) { return pdg == 2212 || pdg == 2112; };
    const auto text_of = [&]() {
      std::string t = std::to_string(rng.count) + "," + std::to_string(fs.n_secondaries);
      for (int j = 0; j < fs.n_secondaries; ++j) {
        const auto& s = fs.secondaries[j];
        const bool nucleus = had::secondary_is_nucleus(s);
        const int a = nucleus ? s.a : is_nucleon(s.pdg) ? 1 : 0, z = nucleus ? s.z : s.pdg == 2212 ? 1 : 0;
        t += "," + std::to_string(z) + "/" + std::to_string(a) + "/" + std::to_string(a > 0 ? 0 : s.pdg);
      }
      return t;
    };
    std::string wanted = std::to_string(c.n_uniforms) + "," + std::to_string(c.n);
    for (int j = 0; j < c.n; ++j) {
      const Product& w = want[c.first + j];
      wanted += "," + std::to_string(w.z) + "/" + std::to_string(w.a) + "/" + std::to_string(w.pdg);
    }
    std::string made;
    const auto replay = [&](unsigned turn) {
      tie::met = 0;
      tie::turn = turn;
      rng = SplitMixRng();
      rng.state = c.seed;
      outcome = had::run_at_rest<double>(beam(c), materials[c.material].view(), *slot, slots, 0, lt, pool, had::NuclearMassMeV(), rng, res);
      made = text_of();
      return made == wanted;
    };
    bool same = replay(0);
    const int ties = tie::met;
    for (unsigned turn = 1; !same && ties > 0 && turn < (1u << (ties < 4 ? ties : 4)); ++turn) {
      same = replay(turn);
      if (same) { ++tied; }
    }
    if (!same && ties > 0) { replay(0); }
    double off = 0.0, scale = 1.0;
    const auto momentum = [&](int j) {
      const auto& s = fs.secondaries[j];
      return deex::Vec3d(std::sqrt(s.kin_energy * (s.kin_energy + 2.0 * s.mass)) * s.direction);
    };
    if (same) {
      for (int j = 0; j < c.n; ++j) { scale = std::fmax(scale, want[c.first + j].lv.e); }
      // Bertini sorts its products by energy. A Lambda or a Xi that decays at rest gives a pion of one energy: of two such the last digit says
      // which is first. Products of one kind and one energy are compared in either order.
      std::vector<Product> left(want.begin() + c.first, want.begin() + c.first + c.n);
      for (int j = 0; j < c.n; ++j) {
        const auto& s = fs.secondaries[j];
        const auto distance = [&](const Product& w) {
          return std::fmax(std::sqrt(mag2(momentum(j) - w.lv.v)), std::fabs(s.kin_energy + s.mass - w.lv.e)) / scale;
        };
        int best = j;
        for (int q = j + 1; q < c.n; ++q) {
          const bool twin = left[q].z == left[j].z && left[q].a == left[j].a && left[q].pdg == left[j].pdg && std::fabs(left[q].lv.e - left[j].lv.e) < 1e-9 * scale;
          if (twin && distance(left[q]) < distance(left[best])) { best = q; }
        }
        if (best != j) {
          std::swap(left[best], left[j]);
          ++twins;
        }
        off = std::fmax(off, distance(left[j]));
        // The time a track gets, ns after the stop: a decay's products and a capture's wait for it, and the levels of a residual live for a while. -1 ns, a
        // G4HadSecondary that nobody gave a time, is no wait.
        late += left[j].time > 0.0;
        worst_time = std::fmax(worst_time, std::fabs(std::fmax(0.0, s.time) - left[j].time) / std::fmax(1.0, left[j].time));
      }
      worst_deposit = std::fmax(worst_deposit, std::fabs(res.local_deposit_MeV - c.deposit));
      ++same_event;
      if (off <= 1e-9) { ++exact; }
      // G4CollisionOutput::setOnShell gives a last imbalance of energy to two particles, along one axis, and the SIGN of that imbalance, a
      // rounding error when the rest has balanced, says which of two mirrored solutions it takes: seen once in 20,000.
      if (stop::stopping_arm(c.pdg) != stop::NuclearArm::kFritiof) {
        if (off > 1e-9) { ++loose; if (off > 1e-5) { ++mirrored; std::printf("         case %zu: %d on (%d,%d), momenta %.2g off\n", k + 1, c.pdg, res.z, res.a, off); } }
        if (off <= 1e-5) { worst = std::fmax(worst, off); }
      }
    }
    if (one != nullptr) {
      std::printf("Z %d, A %d, %d of the atomic cascade, decay in orbit %d, refusal %d\n", res.z, res.a, res.n_em_cascade, int(res.decayed_in_orbit), int(res.refusal));
      for (int j = 0; j < fs.n_secondaries || j < c.n; ++j) {
        if (j < fs.n_secondaries) {
          const auto& s = fs.secondaries[j];
          const deex::Vec3d q = momentum(j);
          std::printf("  engine %d,%d pdg %d  %.12g %.12g %.12g  %.12g  %.6g ns\n", s.z, s.a, s.pdg, q.x, q.y, q.z, s.kin_energy + s.mass, s.time);
        }
        if (j < c.n) {
          const Product& w = want[c.first + j];
          std::printf("  Geant4 %d,%d pdg %d  %.12g %.12g %.12g  %.12g  %.6g ns\n", w.z, w.a, w.pdg, w.lv.v.x, w.lv.v.y, w.lv.v.z, w.lv.e, w.time);
        }
      }
      std::printf("%s, off %.3g\n", same ? "the same event" : "another event", off);
      return 0;
    }
    products += fs.n_secondaries;
    if (res.refusal != stop::StoppingRefusal::kNone) { ++refused; }
    if (res.decayed_in_orbit) { ++in_orbit; }
    ++by[c.pdg].first;
    if (!same) { ++by[c.pdg].second; }
    const bool by_ftfp = stop::stopping_arm(c.pdg) == stop::NuclearArm::kFritiof;
    if (by_ftfp) { ++ftfp; }
    if (!same) {
      if (by_ftfp) { ++other_ftfp; }
      if ((!by_ftfp && ++other <= 40) || by_ftfp) {
        std::printf("         case %zu: %d in material %d on (%d,%d): %ld random numbers (Geant4 %ld), %d secondaries (%d), refusal %d\n", k + 1, c.pdg,
                    c.material, res.z, res.a, rng.count, c.n_uniforms, fs.n_secondaries, c.n, int(res.refusal));
      }
    }
  }
  std::printf("%zu calls, %ld secondaries, %ld muons decay in orbit\n", cases.size(), products, in_orbit);
  for (const auto& b : by) { std::printf("         %11d %5ld calls, %ld another event\n", b.first, b.second.first, b.second.second); }
  std::printf("         %ld the same event, %ld of them with every momentum within 1e-9; %ld after a tie of a nucleus of three; %ld twins exchanged\n", same_event, exact, tied, twins);
  char text[160];
  check(other == 0, "mu-, pi-, K-, hyperons: the same event", num("another", double(other)));
  std::snprintf(text, sizeof text, "%ld of %ld", other_ftfp, ftfp);
  check(ftfp >= 2000 && 200 * other_ftfp <= ftfp, "antiparticles: another event than Geant4's", text);
  std::snprintf(text, sizeof text, "%ld calls, worst %.2g", loose, worst);
  check(mirrored <= 2, "a pair tuned the other way", num("calls", double(mirrored)));
  check(twins < 100 && 100 * loose <= static_cast<long>(cases.size()) && worst < 1e-5, "the first: momenta further off than 1e-9", text);
  check(late > 1000 && worst_time < 1e-6, "when each product is born", num("late", double(late)) + num(", worst, ns or of itself,", worst_time));
  check(worst_deposit < 1e-9, "the deposit", num("worst, MeV,", worst_deposit));
  check(refused == 0, "nothing refused", num("refused", double(refused)));
  check(by.size() == 12 && in_orbit > 500, "every particle, and muons that decay", "");
  std::printf("%s\n", fails == 0 ? "PASS" : "FAIL");
  return fails == 0 ? 0 : 1;
}
