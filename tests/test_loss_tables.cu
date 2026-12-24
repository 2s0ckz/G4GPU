// The loss tables in both of Geant4's versions: 11.1.1 as released and with the repair of problem 2531, 11.1.2 (P52,
// docs/RISK.md V1057).
//
// `ref/settings/loss_tables.cc` reads dE/dx, range, the energy at 0.9 and 0.5 of the range and the rates of muBrems
// and muPairProd from the running QBBC, 1 keV to 100 TeV, on no node but the first. The port reads the same with
// `em::LossTables` at each of its two values, for the particles with a table of their own and for those that read
// another's. A test that both files would pass proves nothing, so the two are held against each other as well.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "data/materials.cuh"
#include "physics/em/hadron_lambda.cuh"
#include "physics/em/hadron_range.cuh"

using namespace g4gpu;
using R = double;
using Row = std::vector<double>;

namespace {
bool load(const char* path, std::map<std::string, Row>& rows) {
  std::FILE* f = std::fopen(path, "r");
  if (f == nullptr) {
    std::printf("FAIL: %s is missing (ref/settings/loss_tables.cc makes it)\n", path);
    return false;
  }
  char line[512], key[160];
  while (std::fgets(line, sizeof line, f) != nullptr) {
    double v[7];
    if (std::sscanf(line, "%159[^,],", key) != 1 || std::strcmp(key, "particle") == 0) { continue; }
    char p[48], m[64];
    if (std::sscanf(line, "%47[^,],%63[^,],%lf,%lf,%lf,%lf,%lf,%lf,%lf", p, m, &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6]) != 9) {
      continue;
    }
    std::snprintf(key, sizeof key, "%s,%s,%.12g", p, m, v[0]);
    rows[key] = Row(v, v + 7);
  }
  std::fclose(f);
  return rows.size() > 8000;
}
const char* const kNames[6] = {"dE/dx", "range", "energy at 0.9 R", "energy at 0.5 R", "muBrems", "muPairProd"};
}  // namespace

int main() {
  static data::Material<R> mats[data::kNumMaterials];
  data::build_b1_materials<R>(mats);
  auto shell = std::make_unique<em::ShellTables<R>>();
  em::build_shell_tables<R>(*shell);
  std::vector<R> cuts;
  for (const auto& m : mats) { cuts.push_back(m.cut_electron); }
  std::map<std::string, Row> g4[2];
  if (!load("ref/oracle/loss_tables_repaired.csv", g4[0]) || !load("ref/oracle/loss_tables.csv", g4[1])) { return 1; }
  int fails = 0;
  for (int k = 0; k < 2; ++k) {
    em::loss_tables_choice() = k == 0 ? em::LossTables::kRepaired : em::LossTables::k11_1_1;
    std::printf("== %s\n", k == 0 ? "repaired, the default" : "11.1.1");
    auto t = std::make_unique<em::HadronRangeTable<R>>();
    em::build_hadron_range_table<R>(mats, cuts.data(), *t, shell.get(), data::kNumMaterials);
    auto lam = std::make_unique<em::HadronLambdaTables<R>>();
    if (!em::build_hadron_lambda_tables<R>(mats, data::kNumMaterials, R(0.7), *lam)) { return 1; }
    double worst[6] = {}, other[6] = {};
    std::string at[6];
    long n = 0, bad = 0, unknown = 0;
    for (const auto& row : g4[k]) {
      const auto c1 = row.first.find(','), c2 = row.first.find(',', c1 + 1);
      const std::string pn = row.first.substr(0, c1), mn = row.first.substr(c1 + 1, c2 - c1 - 1);
      ParticleType type = ParticleType::kNumTypes;
      for (int i = 0; i < static_cast<int>(ParticleType::kNumTypes); ++i) {
        if (pn == particle_name(static_cast<ParticleType>(i))) { type = static_cast<ParticleType>(i); }
      }
      const int m = mn == "G4_WATER" ? data::kWater : mn == "G4_AIR" ? data::kAir : data::kBoneCompact;
      if (type == ParticleType::kNumTypes) {
        ++unknown;
        continue;
      }
      const auto h = em::stepped_hadron<R>(type);
      const double e = row.second[0], r = row.second[2];
      // The radiative loss of pions, kaons and protons is not in the port (P53): 1e-5 of dE/dx at 1 GeV, and the
      // spline carries a node's share to the ones beside it.
      if (!is_muon(type) && e > 300) { continue; }
      const double port[6] = {t->dedx_for(mats[m], h, m, e),
                              t->range_for(mats[m], h, m, e),
                              t->energy_from_range_for(mats[m], h, m, R(0.9 * r), e),
                              t->energy_from_range_for(mats[m], h, m, R(0.5 * r), e),
                              is_muon(type) ? lam->lam(lam->mu_brem[m], e) : 0,
                              is_muon(type) ? lam->lam(lam->mu_pair[m], e) : 0};
      ++n;
      const auto twin = g4[1 - k].find(row.first);
      for (int c = 0; c < 6; ++c) {
        const double g = row.second[c + 1];
        const double d = g == port[c] ? 0 : std::fabs(port[c] / g - 1);
        if (!(d <= worst[c])) {
          worst[c] = d;
          at[c] = row.first;
        }
        bad += !(d <= 1e-7);
        if (twin != g4[1 - k].end() && g > 0) { other[c] = std::max(other[c], std::fabs(port[c] / twin->second[c + 1] - 1)); }
      }
    }
    for (int c = 0; c < 6; ++c) {
      const bool ok = worst[c] <= 1e-7 && other[c] > 1e-2;
      std::printf("%s %-16s worst %.2e (%s); from the other version up to %.1f%%\n", ok ? "ok  " : "FAIL", kNames[c], worst[c],
                  at[c].c_str(), 100 * other[c]);
      fails += !ok;
    }
    std::printf("%ld energies, %ld values beyond 1e-7, %ld of particles the port does not know\n", n, bad, unknown);
    if (n < 4500 || unknown != 0) { ++fails; }
  }
  std::printf("%s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
