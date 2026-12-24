// G4UrbanFluctuation against the running Geant4 11.1.1, draw by draw: the model that eIoni, muIoni and hIoni have
// in QBBC (docs/RISK.md V929), and G4IonFluctuations for a slow muon.
//
// ref/dump/dump_loss_fluct.cc asks each process for its own model and gives it uniforms made by a formula; this test
// makes the same ones. So a loss agrees to rounding or the code is another one. The one part that cannot be compared
// so is the thick-layer Gamma deviate, for which the port has another algorithm (g4_gamma's comment): those rows are
// counted and left to test_fluctuation.
//
// The port had G4UniversalFluctuation here. That it would not pass is part of the test: the same rows and the same
// histogram are asked of it too, and it must fail them.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/particle.cuh"
#include "core/rng.cuh"
#include "data/materials.cuh"
#include "physics/em/fluctuation.cuh"
#include "physics/em/ion_fluctuation.cuh"

using namespace g4gpu;

namespace {

int fails = 0;
void fail(const std::string& s) {
  std::printf("  FAIL: %s\n", s.c_str());
  ++fails;
}

struct FormulaRng {  // dump_loss_fluct.cc's FormulaEngine
  std::uint64_t key = 0;
  int drawn = 0;
  double uniform() {
    std::uint64_t z = key + 0x9E3779B97F4A7C15ull * static_cast<std::uint64_t>(++drawn);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (static_cast<double>(z >> 11) + 0.5) / 9007199254740992.0;
  }
};

std::vector<std::string> split(const char* line) {
  std::vector<std::string> v(1);
  for (const char* c = line; *c != '\0' && *c != '\n' && *c != '\r'; ++c) {
    if (*c == ',') { v.emplace_back(); } else { v.back() += *c; }
  }
  return v;
}

std::string oracle(const char* name) {
  const char* env = std::getenv("G4GPU_ORACLE");
  return std::string(env != nullptr ? env : "ref/oracle") + "/" + name;
}

ParticleType type_of(const std::string& n) {
  static const std::map<std::string, ParticleType> m = {
      {"e-", ParticleType::kElectron},     {"e+", ParticleType::kPositron},   {"mu-", ParticleType::kMuonMinus},
      {"mu+", ParticleType::kMuonPlus},    {"pi-", ParticleType::kPionMinus}, {"pi+", ParticleType::kPionPlus},
      {"kaon-", ParticleType::kKaonMinus}, {"kaon+", ParticleType::kKaonPlus}, {"proton", ParticleType::kProton},
      {"anti_proton", ParticleType::kAntiProton}};
  const auto it = m.find(n);
  return it == m.end() ? ParticleType::kNumTypes : it->second;
}

struct Tally {
  int compared = 0, gamma = 0, other = 0, universal_same = 0;
  double worst = 0;
};

}  // namespace

int main() {
  auto table = std::make_unique<data::MaterialTable<double>>();
  data::build_b1_materials<double>(table->m);
  table->count = data::kNumMaterials;
  const int z_pb[1] = {82};
  const double one[1] = {1};
  const int lead = data::add_material<double>(*table, 11.35, 1, z_pb, one, 823.0);
  const std::map<std::string, int> mats = {{"G4_AIR", data::kAir}, {"G4_WATER", data::kWater},
                                           {"G4_BONE_COMPACT_ICRU", data::kBoneCompact}, {"G4_Pb", lead}};
  char line[2048];

  std::printf("== the same uniforms, the same losses ==\n");
  FILE* f = std::fopen(oracle("loss_fluct.csv").c_str(), "r");
  if (f == nullptr) {
    fail("cannot open " + oracle("loss_fluct.csv"));
  } else {
    std::map<std::string, Tally> tallies;  // by material/particle/model
    std::uint64_t row = 0;
    if (std::fgets(line, sizeof line, f) == nullptr) { fail("the reference is empty"); }
    for (; std::fgets(line, sizeof line, f) != nullptr; ++row) {
      const auto v = split(line);
      const auto mat = mats.find(v[0]);
      const ParticleType t = type_of(v[1]);
      if (v.size() < 10 || mat == mats.end() || t == ParticleType::kNumTypes) { fail("row not understood: " + v[0] + " " + v[1]); break; }
      const data::Material<double>& m = table->m[mat->second];
      const auto pd = particle_def<double>(t);
      const double e = std::atof(v[3].c_str()), tcut = std::atof(v[4].c_str()), tmax = std::atof(v[5].c_str());
      const double length = std::atof(v[6].c_str()), mean = std::atof(v[7].c_str());
      const bool ion = ionisation_fluctuates_as_ion(t, e);
      Tally& y = tallies[v[0] + " " + v[1] + " " + v[2]];
      // The port's choice of model is Geant4's.
      if (v[2] != (ion ? "IonFluc" : "UrbanFluc")) { fail(v[1] + " at " + v[3] + " MeV has " + v[2] + " in Geant4"); }
      bool gamma = false;
      if (ion && e <= em::ion_vavilov_threshold<double>(pd)) {
        double siga = em::ion_dispersion<double>(m, pd, e, tcut, tmax, length, pd.charge * pd.charge);
        const double b2 = em::ion_beta2<double>(e, pd.mass), g = (e - mean) / pd.mass + 1;
        if (mean > 0.2 * e) {
          const double b = std::max(1 - 1 / (g * g), 0.2 * b2), x = b / b2;
          siga *= 0.25 * (1 + x) * (1 / (x * x * x) + (1 / b - 0.5) / (1 / b2 - 0.5));
        }
        const double sn = mean / std::sqrt(siga);
        gamma = sn < 2 && sn > 0.1;
      } else if (pd.mass > units::electron_mass_c2<double>() && mean >= 10 * tcut && tmax <= 2 * tcut) {
        const double b2 = em::ion_beta2<double>(e, pd.mass);
        const double siga = std::sqrt((tmax / b2 - 0.5 * tcut) * units::twopi_mc2_rcl2<double>() * length * m.electron_density);
        gamma = mean / siga < 2 && mean >= 1e-5;
      }
      if (gamma) { ++y.gamma; continue; }
      for (std::size_t i = 0; 8 + 2 * i + 1 < v.size(); ++i) {
        const double want = std::atof(v[8 + 2 * i].c_str());
        const int drawn = std::atoi(v[9 + 2 * i].c_str());
        FormulaRng rng{(row * 64 + i) << 20}, same = rng;
        const double q2 = pd.charge * pd.charge;
        const double got = ion ? em::sample_ion_fluctuation<double>(m, pd, e, tcut, tmax, length, mean, q2, rng)
                               : em::sample_fluctuation<double>(m, pd, e, tcut, tmax, length, mean, q2, rng);
        const double dev = want == 0 ? std::fabs(got) : std::fabs(got / want - 1);
        ++y.compared;
        y.worst = std::max(y.worst, dev);
        if (!(dev < 1e-9) || rng.drawn != drawn) { ++y.other; }
        const double uni = em::sample_universal_fluctuation<double>(m, pd, e, tcut, tmax, length, mean, q2, same);
        if (std::fabs(uni - want) <= 1e-9 * want && same.drawn == drawn) { ++y.universal_same; }
      }
    }
    std::fclose(f);
    std::printf("  %-42s %8s %8s %11s %9s %s\n", "material, particle, Geant4's model", "losses", "unlike", "worst", "gammas",
                "the universal model has the same");
    int urban = 0, universal = 0;
    for (const auto& [name, y] : tallies) {
      std::printf("  %-42s %8d %8d %11.2e %9d %d\n", name.c_str(), y.compared, y.other, y.worst, y.gamma, y.universal_same);
      if (y.other != 0) { fail(name + ": " + std::to_string(y.other) + " losses are not Geant4's to 1e-9"); }
      if (name.find("UrbanFluc") != std::string::npos) { urban += y.compared; universal += y.universal_same; }
    }
    if (tallies.size() < 30 || urban < 10000) { fail("too few rows were compared"); }
    // Thick layers and cuts below the mean excitation are the same in both; the rest must not be.
    std::printf("  of %d losses of G4UrbanFluctuation the universal model gives %d\n", urban, universal);
    if (universal > urban * 7 / 10) { fail("this comparison cannot tell the two models apart"); }
  }

  std::printf("== 1 MeV electrons, 0.1 mm of water ==\n");
  f = std::fopen(oracle("loss_fluct_hist.csv").c_str(), "r");
  if (f == nullptr) {
    fail("cannot open " + oracle("loss_fluct_hist.csv"));
  } else {
    double tcut = 0, tmax = 0, length = 0, mean = 0;
    int n = 0;
    std::vector<int> want(60, 0);
    if (std::fgets(line, sizeof line, f) == nullptr) { fail("the reference is empty"); }
    while (std::fgets(line, sizeof line, f) != nullptr) {
      int b = 0, count = 0;
      if (std::sscanf(line, "%lf,%lf,%lf,%lf,%d,%d,%d", &tcut, &tmax, &length, &mean, &n, &b, &count) == 7) { want[b] = count; }
    }
    std::fclose(f);
    const auto pd = particle_def<double>(ParticleType::kElectron);
    const auto chi2 = [&](auto&& sample, int* used) {
      std::vector<int> got(60, 0);
      Philox<double> rng(929u, 0u, 7u);
      for (int i = 0; i < n; ++i) { ++got[std::min(59, static_cast<int>(1000 * sample(rng)))]; }
      double c = 0;
      for (int b = 0; b < 60; ++b) {
        if (got[b] + want[b] < 20) { continue; }
        const double d = got[b] - want[b];
        c += d * d / (got[b] + want[b]);
        ++*used;
      }
      return c;
    };
    int k = 0, ku = 0;
    const auto& water = table->m[data::kWater];
    const double c = chi2([&](auto& r) { return em::sample_fluctuation<double>(water, pd, 1.0, tcut, tmax, length, mean, 1.0, r); }, &k);
    const double u = chi2([&](auto& r) { return em::sample_universal_fluctuation<double>(water, pd, 1.0, tcut, tmax, length, mean, 1.0, r); }, &ku);
    std::printf("  chi2 of %d bins of 1 keV, %d losses a side: %.1f; of the universal model %.1f of %d\n", k, n, c, u, ku);
    if (n < 100000 || !(c < k + 4 * std::sqrt(2.0 * k))) { fail("the distribution is not Geant4's"); }
    if (u < 10 * ku) { fail("this histogram cannot tell the two models apart"); }
  }

  std::printf("%s (%d failures)\n", fails ? "FAILED" : "PASSED", fails);
  return fails ? 1 : 0;
}
