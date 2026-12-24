// FTFP, whole calls replayed against a running Geant4 (docs/RISK.md V970).
//
// The oracle is ref/settings/dump_ftfp.cc: 12,000 calls of G4TheoFSGenerator::ApplyYourself on given random numbers: the
// strings, their breaking, the resonances' decays, the precompound interface. Nucleons, pions, kaons, hyperons, ions and their antiparticles on H to
// Pb, to 150 GeV, and antibaryons and antinuclei at rest. Built for 1150 this test wants 11.5.0's files, built for 1110 11.1.1's:
//   test_ftfp_calls.exe [directory of ftfp_calls_*.csv]
//
// WHY NOT EVERY CALL AGREES. FTFP turns the last two hadrons of a string by the azimuth of a momentum whose transverse part is rounding alone
// (G4LundStringFragmentation::SplitLast), so that angle is noise, and it decides afterwards what the nucleus captures. Geant4 itself makes another
// event of one call in 25 when a last digit of the beam's energy changes. ftfp_calls_moved.csv has Geant4's events for 20 such changes. So the test
// asks three things of the calls in which the engine draws another number of random numbers or makes other particles:
//   1. they are no more than Geant4's own neighbours: the mean of the 20 plus 4 standard deviations;
//   2. they are calls in which Geant4 changes too. Among 20 changes there is always one that finds a new call; that share is the limit;
//   3. at rest, where the oracle cannot move the beam, at most one call in 200.
// The second found V970: 34 calls where 4 were expected, with the first in order.
//
// One more decision is a tie by algebra: which of two nucleons of a nucleus of THREE is turned round in G4Fancy3DNucleus::ReduceSum
// (tests/test_blir_1150.cu). A call that differs and met such ties is replayed with them broken the other way.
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
#include "physics/hadronic/deexcitation/nuclear_masses.cuh"
#include "physics/hadronic/ftf/ftf_entry.cuh"

using namespace g4gpu;
namespace entry = g4gpu::hadronic::ftf::entry;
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
  entry::Workspace slot;
  hadronic::ftf::LundTables<double> lund;
  deex::Fragment evap[4096], results[1024], step[512];
  deex::DeexProduct deex_out[1024], preco_out[1024];
  hadr::HadFinalState<double, entry::kMaxSecondaries> fs;

  preco::PrecoWorkspace preco() {
    preco::PrecoWorkspace w;
    w.deex = deex::DeexWorkspace{evap, 4096, results, 1024, step, 512, deex_out, 1024};
    w.products = preco_out;
    w.products_capacity = 1024;
    return w;
  }
};

struct Case {
  int pdg = 0, tz = 0, ta = 0, alive = 0, n = 0, first = 0, bz = 0, ba = 0;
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
    std::printf("FAIL: no %s - run dump_ftfp.exe\n", path.c_str());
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
  // An antinucleus is -100ZZZAAA0; the others have a row in FTFP's table.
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
  p.kin_energy = c.ekin;
  return p;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1) { dir = argv[1]; }
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("FTFP (engine built for %d)\n", g4_physics());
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
  for (const auto& r : read_csv("ftfp_calls_products.csv")) {
    Product p;
    p.z = i(r[1]);
    p.a = i(r[2]);
    p.pdg = i(r[3]);
    p.lv = deex::LorentzVector(d(r[4]), d(r[5]), d(r[6]), d(r[7]));
    if (r.size() > 8) { p.time = std::fmax(0.0, d(r[8])); } else { p.time = -1.0; }
    want.push_back(p);
  }
  int first = 0;
  for (const auto& r : read_csv("ftfp_calls_cases.csv")) {
    Case c;
    c.pdg = i(r[1]);
    c.ekin = d(r[2]);
    c.tz = i(r[3]);
    c.ta = i(r[4]);
    c.seed = std::strtoull(r[5].c_str(), nullptr, 10);
    c.n_uniforms = std::atol(r[6].c_str());
    c.alive = i(r[7]);
    c.n = i(r[8]);
    c.bz = i(r[9]);
    c.ba = i(r[10]);
    c.first = first;
    first += c.n;
    cases.push_back(c);
  }
  check(first == static_cast<int>(want.size()) && cases.size() >= 10000, "oracle: products and cases agree", "");

  auto work = std::make_unique<Work>();
  const auto handle = entry::host_handle(&work->slot, 1, &work->lund);
  entry::ResidualDeexcitation dx;
  dx.levels = &lt;
  dx.fermi = &pool;
  dx.preco = work->preco();

  // Geant4's own events when the beam's energy moves by its last digits: case, digits, and the event as `text_of` writes it.
  constexpr int kMoves = 20;
  std::vector<std::vector<std::string>> neighbours(cases.size());
  for (const auto& r : read_csv("ftfp_calls_moved.csv")) {
    std::string event;
    for (std::size_t j = 2; j < r.size(); ++j) { event += (j > 2 ? "," : "") + r[j]; }
    neighbours[i(r[0]) - 1].push_back(event);
  }

  const char* const one = std::getenv("CALLS_ONE");  // one case, with its strings and both lists
  long refused = 0, products = 0, hydrogen = 0, alive_calls = 0, again = 0, exact = 0, same_event = 0, tied = 0;
  long late = 0, wrong_time = 0;  // products born after the reaction, and those of them not born when Geant4's are (docs/RISK.md V954)
  long other = 0, new_call = 0, new_event = 0, other_at_rest = 0, at_rest = 0;
  double expected = 0.0, variance = 0.0, own_new_call = 0.0, own_new_event = 0.0, energy_off = 0.0, worst_energy = 0.0;
  std::map<int, std::pair<long, long>> by;
  for (std::size_t k = 0; k < cases.size(); ++k) {
    if (one != nullptr && std::atoi(one) != int(k) + 1) { continue; }
    const Case& c = cases[k];
    SplitMixRng rng;
    entry::Report res;
    entry::Status status = entry::Status::kRefused;
    auto& fs = work->fs;
    const auto is_nucleon = [](int pdg) { return pdg == 2212 || pdg == 2112; };
    const auto text_of = [&]() {
      std::string t = std::to_string(rng.count) + "," + (fs.status == hadr::HadFinalStateStatus::kIsAlive ? "1" : "0") + "," + std::to_string(fs.n_secondaries);
      for (int j = 0; j < fs.n_secondaries; ++j) {
        const auto& s = fs.secondaries[j];
        const int a = s.a > 0 ? s.a : is_nucleon(s.pdg) ? 1 : 0, z = s.a > 0 ? s.z : s.pdg == 2212 ? 1 : 0;
        t += "," + std::to_string(z) + "/" + std::to_string(a) + "/" + std::to_string(a > 0 ? 0 : s.pdg);
      }
      return t;
    };
    std::string wanted = std::to_string(c.n_uniforms) + "," + std::to_string(c.alive) + "," + std::to_string(c.n);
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
      hadr::HadNucleus t;
      t.z = c.tz;
      t.a = c.ta;
      t.l = 0;
      status = entry::apply(handle, 0, beam(c), t, fs, res, rng, &dx);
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
    double off = 0.0, scale = 1.0, sum = 0.0;
    const auto momentum = [&](int j) {
      const auto& s = fs.secondaries[j];
      return deex::Vec3d(std::sqrt(s.kin_energy * (s.kin_energy + 2.0 * s.mass)) * s.direction);
    };
    if (same) {
      for (int j = 0; j < c.n; ++j) { scale = std::fmax(scale, want[c.first + j].lv.e); }
      for (int j = 0; j < c.n; ++j) {
        const auto& s = fs.secondaries[j];
        const Product& w = want[c.first + j];
        off = std::fmax(off, std::fmax(std::sqrt(mag2(momentum(j) - w.lv.v)), std::fabs(s.kin_energy + s.mass - w.lv.e)) / scale);
        sum += s.kin_energy + s.mass - w.lv.e;
      }
      ++same_event;
      if (off <= 1e-9) {
        ++exact;
        // Of these alone: an event whose residual has another last digit may leave by other levels.
        for (int j = 0; j < c.n; ++j) {
          const double t = want[c.first + j].time;
          late += t > 1e-4;
          wrong_time += std::fabs(fs.secondaries[j].time - t) > 1e-6;
        }
      }
      energy_off += sum;
      worst_energy = std::fmax(worst_energy, std::fabs(sum) / (c.ekin + beam(c).mass));
    }
    if (one != nullptr) {
      const auto& m = work->slot.model;
      for (int j = 0; j < m.n_strings; ++j) {  // in their common rest frame, as G4ExcitedStringDecay prints them
        const auto& x = m.strings[j];
        const auto p = ftf_string_4momentum(x);
        std::printf("  string %d excited %d, %d %d, hadron %d: %.10g %.10g %.10g %.10g\n", j + 1, int(x.excited), x.left, x.right, x.track_pdg, p.v.x, p.v.y,
                    p.v.z, p.e);
      }
      for (int j = 0; j < fs.n_secondaries || j < c.n; ++j) {
        if (j < fs.n_secondaries) {
          const auto& s = fs.secondaries[j];
          const deex::Vec3d q = momentum(j);
          std::printf("  engine %d,%d pdg %d  %.12g %.12g %.12g  %.12g\n", s.z, s.a, s.pdg, q.x, q.y, q.z, s.kin_energy + s.mass);
        }
        if (j < c.n) {
          const Product& w = want[c.first + j];
          std::printf("  Geant4 %d,%d pdg %d  %.12g %.12g %.12g  %.12g\n", w.z, w.a, w.pdg, w.lv.v.x, w.lv.v.y, w.lv.v.z, w.lv.e);
        }
      }
      std::printf("%s; Geant4 changes at %zu of %d last digits, ties %d\n", same ? "the same event" : "another event", neighbours[k].size(), kMoves, ties);
      return 0;
    }
    products += fs.n_secondaries;
    if (status == entry::Status::kRefused || status == entry::Status::kNoWorkspaceSlot) { ++refused; }
    if (res.attempts > 1) { ++again; }
    if (c.alive != 0) { ++alive_calls; }
    if (c.ta == 1) { ++hydrogen; }
    ++by[c.pdg].first;
    if (!same) { ++by[c.pdg].second; }
    if (c.ekin == 0.0) {
      ++at_rest;
      if (!same) { ++other_at_rest; }
      continue;
    }
    const auto& own = neighbours[k];
    const double share = own.size() / double(kMoves);
    expected += share;
    variance += share * (1.0 - share);
    if (own.size() == 1) { own_new_call += 1.0 / kMoves; }  // the one move of 20 that changes this call would have found a new one
    for (const auto& e : own) {
      int seen = 0;
      for (const auto& x : own) { seen += x == e; }
      if (seen == 1) { own_new_event += 1.0 / kMoves; }
    }
    if (!same) {
      ++other;
      bool found = false;
      for (const auto& e : own) { found = found || e == made; }
      if (!found) { ++new_event; }
      if (own.empty() && ++new_call <= 40) {
        std::printf("         case %zu: %d of %.4g MeV on (%d,%d): %ld random numbers (Geant4 %ld), %d secondaries (%d), refusal %d; Geant4 never changes\n",
                    k + 1, c.pdg, c.ekin, c.tz, c.ta, rng.count, c.n_uniforms, fs.n_secondaries, c.n, int(res.refused) + 1000 * int(status));
      }
    }
  }
  std::printf("%zu calls, %ld secondaries, on hydrogen %ld, tried again %ld; %ld without a reaction\n", cases.size(), products, hydrogen, again, alive_calls);
  for (const auto& b : by) { std::printf("         %11d %5ld calls, %ld another event\n", b.first, b.second.first, b.second.second); }
  std::printf("         %ld the same event, %ld of them with every momentum within 1e-9; %ld after a tie of a nucleus of three\n", same_event, exact, tied);
  char text[160];
  const auto limit = [](double mean, double var) { return mean + 4.0 * std::sqrt(var) + 1.0; };
  std::snprintf(text, sizeof text, "%ld; Geant4 against itself %.0f +- %.0f", other, expected, std::sqrt(variance));
  check(other <= limit(expected, variance), "in flight: another event than Geant4's", text);
  std::snprintf(text, sizeof text, "%ld; Geant4 against itself %.1f", new_call, own_new_call);
  check(new_call <= limit(own_new_call, own_new_call), "of these, where Geant4 never changes", text);
  std::snprintf(text, sizeof text, "%ld; Geant4 against itself %.1f", new_event, own_new_event);
  check(new_event <= limit(own_new_event, own_new_event), "of these, an event Geant4 does not make", text);
  std::snprintf(text, sizeof text, "%ld of %ld", other_at_rest, at_rest);
  check(at_rest >= 1000 && 200 * other_at_rest <= at_rest, "at rest: another event than Geant4's", text);
  std::snprintf(text, sizeof text, "%ld of the %ld later than 0.1 ps", wrong_time, late);
  check(late > 1000 && wrong_time == 0, "born at another time than Geant4's, same events", text);
  std::snprintf(text, sizeof text, "mean %.3g MeV, at most %.2g of the beam's", energy_off / same_event, worst_energy);
  check(std::fabs(energy_off / same_event) < 0.05 && worst_energy < 0.02, "the energy of all secondaries, same events", text);
  check(refused == 0, "nothing refused", num("refused", double(refused)));
  check(by.size() == 28 && hydrogen > 300 && again > 50, "every projectile, hydrogen, and second attempts", "");
  std::printf("%s\n", fails == 0 ? "PASS" : "FAIL");
  return fails == 0 ? 0 : 1;
}
