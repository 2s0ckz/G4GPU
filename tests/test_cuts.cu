// The range-cut -> energy converter (`data::convert_cut_gamma`, `convert_cut_electron`) against the production cuts of a
// running QBBC, at its default range cut of 0.7 mm.
//
// Until docs/RISK.md V1071 this test printed ratios and returned 0 whatever they were, so a grid that began at 1 keV instead of
// 0.99 keV stood unseen: 3e-5 in water, 4e-4 for a photon in lead. Host only.
#include <algorithm>
#include <cmath>
#include <cstdio>

#include "core/rng.cuh"
#include "physics/stepper.cuh"
#include "step_blocks.cuh"

using namespace g4gpu;

namespace {
struct Row {
  const char* name;
  double cut[3];  ///< photon, e-, e+ (MeV)
  double tolerance;
};
/// Geant4 11.1.1: the first four from ref/oracle/cuts.csv, nine digits; the others from lepton_steps.exe's list of couples.
const Row kRows[] = {{"G4_AIR", {0.00099, 0.00099, 0.00099}, 1e-12},
                     {"G4_WATER", {0.00252520505, 0.277632595, 0.270822571}, 3e-9},
                     {"G4_A-150_TISSUE", {0.00228342803, 0.301330518, 0.293732854}, 3e-9},
                     {"G4_BONE_COMPACT_ICRU", {0.00393604038, 0.398359696, 0.386305646}, 3e-9},
                     {"G4_Pb", {0.0946952361393071, 1.00699304794139, 0.94693633143982}, 1e-12},
                     {"G4_Al", {0.00584706524447764, 0.461189862654428, 0.445100358802346}, 1e-12},
                     {"G4_POLYETHYLENE", {0.00197594847121311, 0.277610840889033, 0.271043244870324}, 1e-12}};
}  // namespace

int main() {
  int bad = 0;
  data::MaterialTable<double> table{};
  std::printf("%-22s %16s %16s %16s   worst\n", "material", "photon", "e-", "e+");
  for (const Row& r : kRows) {
    const int i = step_blocks::add_nist(table, r.name);
    if (i < 0) { ++bad; std::printf("FAIL: no %s\n", r.name); continue; }
    const data::Material<double>& m = table.m[i];
    const double mine[3] = {m.cut_gamma, m.cut_electron, m.cut_positron};
    double worst = 0;
    for (int k = 0; k < 3; ++k) { worst = std::max(worst, std::fabs(mine[k] / r.cut[k] - 1)); }
    const bool ok = worst <= r.tolerance;
    std::printf("%-22s %16.12g %16.12g %16.12g   %.1e%s\n", r.name, mine[0], mine[1], mine[2], worst, ok ? "" : "  FAIL");
    if (!ok) { ++bad; }
  }
  std::printf("%s\n", bad == 0 ? "PASS" : "FAIL");
  return bad == 0 ? 0 : 1;
}
