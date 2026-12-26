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
int material_of(const std::string& name) {
  return name == "G4_WATER" ? data::kWater : name == "G4_AIR" ? data::kAir : data::kBoneCompact;
}
/// Lines `cuts,<material>,gamma,e-,e+` go into the materials.
bool load(const char* path, std::map<std::string, Row>& rows, data::Material<R>* mats) {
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
    if (std::sscanf(line, "cuts,%63[^,],%lf,%lf,%lf", m, &v[0], &v[1], &v[2]) == 4) {
      data::Material<R>& mat = mats[material_of(m)];
      mat.cut_gamma = v[0];
      mat.cut_electron = v[1];
      mat.cut_positron = v[2];
      continue;
    }
    if (std::sscanf(line, "%47[^,],%63[^,],%lf,%lf,%lf,%lf,%lf,%lf,%lf", p, m, &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6]) != 9) {
      continue;
    }
    // The spline swings through zero where a table begins with several of them. A rate below zero is none, in both programs.
    v[5] = std::fmax(v[5], 0);
    v[6] = std::fmax(v[6], 0);
    std::snprintf(key, sizeof key, "%s,%s,%.12g", p, m, v[0]);
    rows[key] = Row(v, v + 7);
  }
  std::fclose(f);
  return rows.size() > 8000;
}
const char* const kNames[6] = {"dE/dx", "range", "energy at 0.9 R", "energy at 0.5 R", "muBrems, hBrems", "muPairProd, hP."};
}  // namespace

int main() {
  static data::Material<R> all[4][data::kNumMaterials];
  for (auto& m : all) { data::build_b1_materials<R>(m); }
  auto shell = std::make_unique<em::ShellTables<R>>();
  em::build_shell_tables<R>(*shell);
  std::map<std::string, Row> g4[4];
  if (!load("ref/oracle/loss_tables_repaired_rad.csv", g4[0], all[0]) || !load("ref/oracle/loss_tables_rad.csv", g4[1], all[1])
      || !load("ref/oracle/loss_tables_cut50.csv", g4[2], all[2])
      || !load("ref/oracle/loss_tables_fine.csv", g4[3], all[3])) { return 1; }
  int fails = 0;
  for (int k = 0; k < 4; ++k) {
    const data::Material<R>* const mats = all[k];
    std::vector<R> cuts;
    for (int m = 0; m < data::kNumMaterials; ++m) { cuts.push_back(mats[m].cut_electron); }
    const int twin_of = k == 0 ? 1 : 0;
    em::loss_tables_choice() = k == 0 || k == 3 ? em::LossTables::kRepaired : em::LossTables::k11_1_1;
    em::step_range_choice() = k == 3 ? em::StepRange::kRepaired : em::StepRange::k11_1_1;
    std::printf("== %s\n", k == 0 ? "repaired" : k == 3 ? "repaired, 50 points per decade: the default" : k == 1 ? "11.1.1" : "11.1.1 with cuts of 50 mm, where pairs are a continuous loss too");
    data::HostTable<em::HadronRangeTable<R>> t(data::kNumMaterials);
    em::build_hadron_range_table<R>(mats, cuts.data(), *t, shell.get(), data::kNumMaterials);
    data::HostTable<em::HadronLambdaTables<R>> lam(data::kNumMaterials);
    if (!em::build_hadron_lambda_tables<R>(mats, data::kNumMaterials, *lam)) { return 1; }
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
      const int m = material_of(mn);
      if (type == ParticleType::kNumTypes) {
        ++unknown;
        continue;
      }
      const auto h = em::stepped_hadron<R>(type);
      const double e = row.second[0], r = row.second[2];
      const int rad = em::radiative_row(type);
      const double port[6] = {t->dedx_for(mats[m], h, m, e),
                              t->range_for(mats[m], h, m, e),
                              t->energy_from_range_for(mats[m], h, m, R(0.9 * r), e),
                              t->energy_from_range_for(mats[m], h, m, R(0.5 * r), e),
                              rad >= 0 ? lam->lam(lam->row(m).rad_brem[rad], e) : 0,
                              rad >= 0 ? lam->lam(lam->row(m).rad_pair[rad], e) : 0};
      ++n;
      const auto twin = g4[twin_of].find(row.first);
      for (int c = 0; c < 6; ++c) {
        const double g = row.second[c + 1];
        const double d = g == port[c] ? 0 : std::fabs(port[c] / g - 1);
        if (!(d <= worst[c])) {
          worst[c] = d;
          at[c] = row.first;
        }
        bad += !(d <= 1e-7);
        if (twin != g4[twin_of].end() && g > 0 && twin->second[c + 1] > 0) { other[c] = std::max(other[c], std::fabs(port[c] / twin->second[c + 1] - 1)); }
      }
    }
    for (int c = 0; c < 6; ++c) {
      const bool same = k == 3 && c > 3;  // the rates keep their own 7 points per decade
      const bool ok = worst[c] <= 1e-7 && (same ? other[c] < 1e-12 : other[c] > (k == 3 ? 5e-3 : 1e-2));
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
