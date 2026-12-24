// What a program that makes its own materials gets here, against what Geant4 11.1.1 makes of the same lines (docs/RISK.md V1134, V1135).
//
// ref/own_materials/materials.inc is compiled into this test and into a Geant4 program, whose output is ref/own_materials/g4_materials.txt: elements with
// their own molar mass, compounds by atoms and by mass, a compound inside another, gases with their own temperature and pressure, an element twice. The
// second part is the mass of volumes with daughters, and every unit and constant that both have. No other test makes a material: they take NIST's.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "g4/G4LogicalVolume.hh"
#include "g4/G4Material.hh"
#include "g4/G4PVPlacement.hh"
#include "g4/G4PhysicalConstants.hh"
#include "g4/G4Solids.hh"
#include "g4/G4SystemOfUnits.hh"

namespace {
#include "../ref/own_materials/materials.inc"

std::map<std::string, std::vector<double>> g_port;
// masses_and_units.inc prints; here its numbers are kept.
template <typename... T>
void keep(const char* format, T... v) {
  std::string name(format);
  name.resize(name.find(' '));
  g_port[name] = {static_cast<double>(v)...};
}
namespace std_kept { template <typename... T> void printf(const char* f, T... v) { keep(f, v...); } }
#define std std_kept
#include "../ref/own_materials/masses_and_units.inc"
#undef std

const char* const kColumns[] = {"I", "electrons", "C", "x0", "x1", "a", "m", "delta0", "radiation length", "invA23", "Fermi energy", "f2", "e1"};
}  // namespace

int main() {
  using namespace g4gpu;
  masses_and_units();
  for (const G4Material* m : make()) {
    static data::MaterialTable<double> t;
    t.count = 0;
    const auto& x = t[m->Build(t, 0.7)];
    auto& v = g_port[m->GetName()];
    v = {x.mean_excitation / eV, x.electron_density, x.c_density, x.x0_density, x.x1_density, x.a_density, x.m_density, x.delta0_density, x.radiation_length,
         x.inv_a23, x.fermi_energy, x.f2_fluct, x.e1_fluct};
    for (int k = 0; k < x.n_elements; ++k) {
      v.push_back(x.z[k]);
      v.push_back(x.n_atoms[k]);
    }
  }
  const char* tree = std::getenv("G4GPU_ORACLE");
  std::ifstream f(tree != nullptr ? std::string(tree) + "/../own_materials/g4_materials.txt" : "ref/own_materials/g4_materials.txt");
  if (!f) { f.open("ref/own_materials/g4_materials.txt"); }
  int lines = 0, wrong = 0;
  double worst = 0;
  for (std::string line; std::getline(f, line);) {
    std::istringstream in(line);
    std::string name;
    in >> name;
    std::vector<double> want;
    for (double d; in >> d;) { want.push_back(d); }
    if (want.empty()) { continue; }
    ++lines;
    const std::vector<double>& got = g_port[name];
    std::string bad = got.size() != want.size() ? " has " + std::to_string(got.size()) + " numbers and Geant4 " + std::to_string(want.size()) : "";
    for (std::size_t k = 0; bad.empty() && k < want.size(); ++k) {
      const double off = want[k] == 0 ? std::fabs(got[k]) : std::fabs(got[k] / want[k] - 1);
      // Eleven digits of the twelve printed.
      if (off > 1e-11) { bad = std::string(" ") + (want.size() > 13 ? (k < 13 ? kColumns[k] : "element") : "") + " " + std::to_string(got[k]) + ", Geant4 " + std::to_string(want[k]); }
      else if (off > worst) { worst = off; }
    }
    if (!bad.empty()) { ++wrong; std::printf("  FAIL: %s:%s\n", name.c_str(), bad.c_str()); }
  }
  // A scene of more materials than the 32 it could have until V1139: every volume names its own.
  {
    const G4Material* some[4] = {make()[0], make()[1], make()[2], make()[3]};
    data::MaterialTable<double> t;
    int off = 0;
    for (int i = 0; i < 300; ++i) { off += some[i % 4]->Build(t, 0.7) != i; }
    for (int i = 0; i < t.count; ++i) { off += std::fabs(t[i].density * (g / cm3) / some[i % 4]->GetDensity() - 1) > 1e-14; }
    if (t.count != 300 || off != 0) { ++wrong; std::printf("  FAIL: 300 materials: %d in the table, %d not where they belong\n", t.count, off); }
  }
  // 25 materials, the masses and 114 units: a file that was not found or was cut short is no pass.
  if (lines != 140) { ++wrong; std::printf("  FAIL: %d lines of Geant4's instead of 140\n", lines); }
  std::printf("test_own_materials: %d lines, %d wrong, the others within %.1e: %s\n", lines, wrong, worst, wrong == 0 ? "OK" : "FAILED");
  return wrong == 0 ? 0 : 1;
}
