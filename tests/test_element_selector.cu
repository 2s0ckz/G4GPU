// P52 (docs/RISK.md V1050): the element of a compound an interaction happens on, against Geant4's choice.
//
// ref/dump/dump_element_selector.cc gives, at 41 energies per model, the uniform at which SelectTargetAtom of
// QBBC's own model passes from one element to the next. The port's selector is asked the same question, by the
// same bisection on the function the stepper calls. Here for eBrem's two models, e- and e+.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>

#include "data/brems_data.cuh"
#include "data/materials.cuh"
#include "host/pe_upload.cuh"
#include "physics/em/lepton_lambda.cuh"

using namespace g4gpu;
using real_t = double;

int main(int argc, char** argv) {
  const std::string path = (argc >= 2) ? argv[1] : "ref/oracle/element_selector.csv";
  FILE* f = std::fopen(path.c_str(), "r");
  if (f == nullptr) {
    std::printf("FAIL: no %s\n", path.c_str());
    return 1;
  }
  static data::Material<real_t> mats[data::kNumMaterials];
  data::build_b1_materials<real_t>(mats);
  const std::map<std::string, int> names = {
      {"G4_AIR", 0}, {"G4_WATER", 1}, {"G4_A-150_TISSUE", 2}, {"G4_BONE_COMPACT_ICRU", 3}};
  int nz = 0;
  const int* zs = host::b1_elements(nz);
  static data::SBTableSet<real_t> sb{};
  if (!data::load_sb_tables<real_t>(host::default_sb_dir(), zs, nz, sb)) {
    std::printf("FAIL: no Seltzer-Berger tables\n");
    return 1;
  }
  static em::LeptonLambdaTables<real_t> t;
  if (!em::build_lepton_lambda_tables<real_t>(mats, data::kNumMaterials, sb, t)) {
    std::printf("FAIL: the tables could not be built\n");
    return 1;
  }
  char line[512], part[16], proc[32], mat[64];
  int rows = 0, bad = 0, printed = 0, wrong_z = 0;
  double worst[2] = {0, 0}, worst_z2 = 0;
  const bool have_header = std::fgets(line, sizeof line, f) != nullptr;
  while (have_header && std::fgets(line, sizeof line, f) != nullptr) {
    int model = 0, i = 0, z = 0;
    double cut = 0, e = 0, want = 0;
    if (std::sscanf(line, "%15[^,],%31[^,],%d,%63[^,],%lf,%lf,%d,%d,%lf", part, proc, &model, mat, &cut, &e, &i, &z,
                    &want)
        != 9) {
      continue;
    }
    if (std::strcmp(proc, "eBrem") != 0) { continue; }
    const auto it = names.find(mat);
    if (it == names.end()) { continue; }  // the dump program has materials B1 does not
    const int im = it->second;
    const data::Material<real_t>& m = mats[im];
    if (static_cast<int>(m.z[i] + 0.5) != z) { ++wrong_z; }
    const bool pos = std::strcmp(part, "e+") == 0;
    // Each model is asked over its own range; at 1 GeV exactly both have an answer, and the port's
    // dispatch gives that energy to the first, as G4RegionModels::SelectIndex does.
    const auto& sel = t.brem_elm[pos ? 1 : 0][model][im];
    double a = 0, b = 1;
    for (int s = 0; s < 60; ++s) {
      const double c = 0.5 * (a + b);
      const bool dispatch = !(model == 1 && e <= data::kSeltzerBergerLimit<double>());
      const int k = dispatch ? t.brem_element(im, pos, e, c) : sel.select(e, std::log(e), c);
      (k <= i ? a : b) = c;
    }
    ++rows;
    const double d = std::fabs(a - want);
    if (d > worst[model]) { worst[model] = d; }
    if (d > 1e-9) {
      ++bad;
      if (printed++ < 8) {
        std::printf("  FAIL %s model %d %s %.6g MeV element %d: %.9f, Geant4 %.9f\n", part, model, mat, e, i, a,
                    want);
      }
    }
    double tot = 0, cum = 0;
    for (int k = 0; k < m.n_elements; ++k) {
      tot += m.z[k] * m.z[k] * m.n_atoms[k];
      if (k <= i) { cum = tot; }
    }
    worst_z2 = std::fmax(worst_z2, std::fabs(cum / tot - want));
  }
  std::fclose(f);
  std::printf("%d thresholds: worst difference %.2e (Seltzer-Berger), %.2e (relativistic); Z^2 would be off by "
              "%.3f\n",
              rows, worst[0], worst[1], worst_z2);
  const bool ok = rows >= 2 * 2 * 41 * 16 && bad == 0 && wrong_z == 0;
  std::printf("%s: %d of %d thresholds off, %d elements out of order\n", ok ? "PASS" : "FAIL", bad, rows, wrong_z);
  return ok ? 0 : 1;
}
