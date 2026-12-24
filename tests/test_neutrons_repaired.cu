// The neutron without the two faults of Geant4 11.1.1 (docs/RISK.md V977), as far as a host program can hold it: the tables, the switch, the line.
//
//   1. the three tables below 20 MeV that begin at 1e-10 eV are those G4NeutronGeneralProcess of 11.1.1 builds itself when it is told
//      SetMinEnergyLimit(1e-10 eV), node for node, in ten materials; the two above are untouched
//   2. read between the nodes they give the cross sections of the three separate processes, of 11.1.1 itself and of 11.4 on: total, elastic, inelastic and capture.
//      Below 0.1 eV, and in the four light materials below 1 keV, to 6e-5 of the total. What is left elsewhere has a name: resonances
//      between nodes 2.3% apart (iodine from 20 to 300 eV, 10% too much in the mean), and above 20 MeV the ten nodes a decade of table 3. Both
//      are the class's own grid, which the repair leaves as it is
//   3. the release's tables do not pass that test: at thermal energy their capture is 200 times too small
//   4. G4GPU_NEUTRONS: repaired without it, 11.1.1 with it, anything else ends the program and is named
//   5. the line of a run
// ref/settings/neutron_repaired.cc writes the three files. How a step is charged, the second repair, is test_neutron_general's section on both orders.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "host/neutron_repair.cuh"

using namespace g4gpu;
namespace hxs = g4gpu::hadronic::xs;

namespace {
int g_fails = 0;
void check(bool ok, const std::string& what) {
  if (!ok) {
    ++g_fails;
    std::printf("FAIL %s\n", what.c_str());
  }
}

template <typename F>
void rows(const char* file, F f) {
  std::FILE* in = std::fopen((std::string("ref/oracle/") + file).c_str(), "r");
  if (in == nullptr) {
    std::printf("FAIL: ref/oracle/%s is missing: ref\\oracle\\run.bat recorders\n", file);
    std::exit(1);
  }
  char line[512];
  int n = 0;
  if (std::fgets(line, sizeof line, in) != nullptr) {
    while (std::fgets(line, sizeof line, in) != nullptr) {
      char* comma = std::strchr(line, ',');
      if (comma == nullptr) { continue; }
      *comma = 0;
      f(line, comma + 1);
      ++n;
    }
  }
  std::fclose(in);
  check(n > 20, std::string(file) + " has lines");
}

template <typename R>
struct Tables {
  std::vector<std::string> names;
  std::vector<data::Material<R>> mats;
  data::ParticleXsTable<R> files[3];
  hxs::PxsDataSet<R> sets[3];
  hxs::NeutronGeneralTable<R> released, repaired;

  int index_of(const char* n) const {
    for (std::size_t i = 0; i < names.size(); ++i) {
      if (names[i] == n) { return static_cast<int>(i); }
    }
    return -1;
  }
  Tables() {
    rows("neutron_repaired_mats.csv", [&](const char* name, const char* rest) {
      if (names.empty() || names.back() != name) {
        names.push_back(name);
        mats.push_back(data::Material<R>{});
        mats.back().n_elements = 0;
      }
      int z = 0;
      double na = 0;
      check(std::sscanf(rest, "%d,%lf", &z, &na) == 2, "a material's line");
      data::Material<R>& m = mats.back();
      m.z[m.n_elements] = static_cast<R>(z);
      m.n_atoms[m.n_elements++] = static_cast<R>(na);
    });
    const std::string dir = host::g4particlexs_subdir("neutron");
    const hxs::PxsKind kinds[3] = {hxs::PxsKind::kNeutronElastic, hxs::PxsKind::kNeutronInelastic, hxs::PxsKind::kNeutronCapture};
    for (int i = 0; i < 3; ++i) { check(hxs::pxs_load<R>(kinds[i], hxs::neutron<R>(), dir, files[i], sets[i]), "G4PARTICLEXS is there"); }
    const int n = static_cast<int>(mats.size());
    hxs::ngp_build_table<R>(sets[0], sets[1], sets[2], mats.data(), n, released);
    hxs::ngp_build_table<R>(sets[0], sets[1], sets[2], mats.data(), n, repaired);
    host::ngp_extend_low<R>(sets[0], sets[1], sets[2], mats.data(), n, host::repaired_min_energy<R>(), repaired);
  }
};

template <typename R>
void check_tables(const char* precision, double tolerance) {
  auto* t = new Tables<R>();
  check(t->mats.size() == 10 && t->repaired.n_low == 1701 && t->released.n_low == 401 && t->repaired.n_high == 71, "ten materials, 1701 and 71 nodes");

  // 1
  double worst_e = 0, worst_v = 0;
  int n = 0, low = 0;
  rows("neutron_repaired_tables.csv", [&](const char* name, const char* rest) {
    int table = 0, j = 0;
    double e = 0, v = 0;
    if (std::sscanf(rest, "%d,%d,%lf,%lf", &table, &j, &e, &v) != 4) { return; }
    const int m = t->index_of(name);
    const hxs::NeutronGeneralTable<R>& g = t->repaired;
    const std::vector<R>& grid = table <= 2 ? g.e_low : g.e_high;
    const std::vector<R>* values[5] = {&g.t0, &g.t1, &g.t2, &g.t3, &g.t4};
    if (m < 0 || j < 0 || j >= static_cast<int>(grid.size())) { check(false, "a node the engine's table does not have"); return; }
    worst_e = std::max(worst_e, std::fabs(double(grid[j]) / e - 1));
    const double ours = double((*values[table])[std::size_t(m) * grid.size() + j]);
    worst_v = std::max(worst_v, std::fabs(ours - v) / ((table == 0 || table == 3) ? v : 1.0));
    ++n;
    low += table <= 2;
  });
  std::printf("%s: %d nodes of G4NeutronGeneralProcess from 1e-10 eV, energies to %.2g, values to %.2g\n", precision, n, worst_e, worst_v);
  check(n == 10 * (3 * 1701 + 2 * 71) && low == 10 * 3 * 1701, "every node of the five tables");
  check(worst_e < tolerance && worst_v < tolerance, "the tables are the class's own");

  // 2 and 3
  const had::NeutronGeneralXs<R> views[2] = {had::neutron_general_view(t->repaired), had::neutron_general_view(t->released)};
  struct Region { const char* name; double limit, mean_limit; double worst[4] = {}, sum[4] = {}; int n = 0; };
  Region regions[] = {{"below 0.1 eV", 6e-5, 4e-5}, {"0.1 eV to 1 keV, light", 6e-5, 1e-5}, {"0.1 eV to 1 keV, Al and heavier", 1e9, 0.05},
                      {"1 keV to 20 MeV", 1e9, 5e-3}, {"above 20 MeV", 0.03, 2e-3}};
  double thermal_repaired = 0, thermal_released = 0, cold = 0;
  rows("neutron_separate_xs.csv", [&](const char* name, const char* rest) {
    double e = 0, g4[4] = {};
    if (std::sscanf(rest, "%lf,%lf,%lf,%lf", &e, &g4[1], &g4[2], &g4[3]) != 4) { return; }
    // Above 20 MeV the general process has no capture at all, and says so.
    if (e > 20) { check(g4[3] < 1e-4 * (g4[1] + g4[2]), "capture above 20 MeV is nothing"); g4[3] = 0; }
    g4[0] = g4[1] + g4[2] + g4[3];
    const int m = t->index_of(name);
    const R k = static_cast<R>(e), lk = std::log(k);
    for (int which = 0; which < 2; ++which) {
      const had::NeutronGeneralXs<R>& x = views[which];
      const double total = x.total(m, k, lk);
      double share[4] = {1, 0, 0, 0};
      if (e <= 20) {
        const double p1 = hxs::phys_vec_log_value(x.t1[m], k, lk), p2 = hxs::phys_vec_log_value(x.t2[m], k, lk);
        share[1] = p1, share[2] = p2 - p1, share[3] = 1 - p2;
      } else {
        share[2] = hxs::phys_vec_log_value(x.t4[m], k, lk), share[1] = 1 - share[2];
      }
      if (std::strcmp(name, "G4_WATER") == 0 && e > 2.4e-8 && e < 2.45e-8) { (which == 0 ? thermal_repaired : thermal_released) = total * share[3] / g4[3]; }
      if (which == 0 && std::strcmp(name, "G4_WATER") == 0 && e > 0.98e-12 && e < 1.02e-12) { cold = total * share[3] / g4[3]; }
      if (which == 1) { continue; }
      const bool light = std::strcmp(name, "G4_WATER") == 0 || std::strcmp(name, "G4_BONE_COMPACT_ICRU") == 0 || std::strcmp(name, "G4_AIR") == 0
                         || std::strcmp(name, "G4_POLYETHYLENE") == 0;
      Region& r = regions[e < 1e-7 ? 0 : e < 1e-3 ? (light ? 1 : 2) : e <= 20 ? 3 : 4];
      ++r.n;
      for (int i = 0; i < 4; ++i) {
        const double d = (total * share[i] - g4[i]) / g4[0];
        r.sum[i] += d;
        r.worst[i] = std::fabs(d) > std::fabs(r.worst[i]) ? d : r.worst[i];
      }
    }
  });
  for (const Region& r : regions) {
    std::printf("  %-32s %5d places, difference over the total, worst (mean):", r.name, r.n);
    const char* const kind[4] = {"total", "elastic", "inelastic", "capture"};
    for (int i = 0; i < 4; ++i) {
      std::printf(" %s %.1e (%.1e)", kind[i], r.worst[i], r.sum[i] / r.n);
    }
    std::printf("\n");
    for (int i = 0; i < 4; ++i) { check(r.n > 500 && std::fabs(r.worst[i]) < r.limit && std::fabs(r.sum[i] / r.n) < r.mean_limit, std::string(r.name) + ": " + kind[i]); }
  }
  std::printf("  capture in water at 0.024 eV over Geant4's separate process: %.6f, with the release's tables %.6f\n", thermal_repaired, thermal_released);
  check(std::fabs(thermal_repaired - 1) < 1e-4, "thermal capture");
  std::printf("  and at 1e-6 eV, below the data files: %.6f\n", cold);
  check(std::fabs(cold - 1) < 1e-4, "capture of a neutron colder than the data files");
  check(thermal_released > 0 && thermal_released < 0.01, "and the release's is the fault");
  delete t;
}

std::string printed(had::NeutronGeneralOrder order, int n_low, bool stepped) {
  std::FILE* f = std::tmpfile();
  host::print_neutrons(order, n_low, stepped, f);
  std::rewind(f);
  char s[512] = {};
  if (std::fgets(s, sizeof s, f) == nullptr) { s[0] = 0; }
  std::fclose(f);
  std::printf("%s", s);
  return s;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc > 1) {  // the child of 4
    std::printf("%s\n", host::neutrons_choice() == host::Neutrons::kRepaired ? "repaired" : "11.1.1");
    return 0;
  }
  check_tables<double>("double", 1e-12);
  check_tables<float>("float", 4e-4);

  // 4: a process of its own each time, because the choice is read once
  const struct { const char* value; int code; const char* says; } asked[] = {
      {"", 0, "repaired"}, {"repaired", 0, "repaired"}, {"11.1.1", 0, "11.1.1"}, {"11.1", 2, "FATAL: G4GPU_NEUTRONS=11.1:"}, {"Repaired", 2, "FATAL: G4GPU_NEUTRONS=Repaired:"}};
  for (const auto& a : asked) {
#ifdef _WIN32
    _putenv_s("G4GPU_NEUTRONS", a.value);
    std::FILE* p = _popen(("\"\"" + std::string(argv[0]) + "\" choice\"").c_str(), "r");
#else
    setenv("G4GPU_NEUTRONS", a.value, 1);
    std::FILE* p = popen(("\"" + std::string(argv[0]) + "\" choice").c_str(), "r");
#endif
    char s[256] = {};
    if (p == nullptr || std::fgets(s, sizeof s, p) == nullptr) { s[0] = 0; }
#ifdef _WIN32
    const int code = p != nullptr ? _pclose(p) : -1;
#else
    const int code = p != nullptr ? WEXITSTATUS(pclose(p)) : -1;
#endif
    check(code == a.code && std::strncmp(s, a.says, std::strlen(a.says)) == 0, std::string("G4GPU_NEUTRONS=\"") + a.value + "\" gives " + s);
  }
  check(host::neutron_order_of(host::Neutrons::kRepaired) == had::NeutronGeneralOrder::kReordered, "repaired is the order of the material the step was in");
  check(host::neutron_order_of(host::Neutrons::k11_1_1) == had::NeutronGeneralOrder::kGeant4_11_1_1, "11.1.1 is its order");

  // 5
  using Order = had::NeutronGeneralOrder;
  check(printed(Order::kReordered, 1701, true).find("neutrons: repaired") == 0, "the default's line");
  check(printed(Order::kGeant4_11_1_1, 401, true).find("neutrons: of Geant4 11.1.1 as released") == 0, "the switch's line");
  check(printed(Order::kGeant4_11_1_1, 1701, true).find("the step up to a boundary as released") != std::string::npos, "one of the two");
  check(printed(Order::kReordered, 401, false).find("capture below 1 keV as released") != std::string::npos, "the other");
  check(printed(Order::kReordered, 1701, false).find("none in this run") != std::string::npos, "no neutron is said too");
  std::printf("%s\n", g_fails == 0 ? "PASS" : "FAILED");
  return g_fails == 0 ? 0 : 1;
}
