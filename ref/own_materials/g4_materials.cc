// Prints what Geant4 makes of materials.inc, of some masses and of the units: the reference of tests/test_own_materials.cu (docs/RISK.md V1134, V1135).
//   cmake -S ref/own_materials -B <dir> -G "Visual Studio 16 2019" -A x64 -DGeant4_DIR=<install>/lib/cmake/Geant4, then run it with > ref/own_materials/g4_materials.txt
// `interface` prints what interface.inc makes, the reference g4_interface.txt (without the warnings at its top); `isotopes` the numbers of src/data/isotope_masses.hh.
#include <array>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <sstream>
#include <string>
#include <vector>
#include "G4ASTARStopping.hh"
#include "G4Box.hh"
#include "G4BraggModel.hh"
#include "G4DataVector.hh"
#include "G4Element.hh"
#include "G4Proton.hh"
#include "G4IonisParamMat.hh"
#include "G4LogicalVolume.hh"
#include "G4Isotope.hh"
#include "G4Material.hh"
#include "G4NistManager.hh"
#include "G4PSTARStopping.hh"
#include "G4PVPlacement.hh"
#include "G4PhysicalConstants.hh"
#include "G4SystemOfUnits.hh"
#include "materials.inc"
#include "masses_and_units.inc"
/// PSTAR and ASTAR of the materials that have them: these are asked first for a proton below 2 MeV and an alpha below 8.
std::vector<std::array<double, 4>> measured_stopping() {
  G4PSTARStopping p;
  G4ASTARStopping a;
  p.Initialise();
  a.Initialise();
  std::vector<std::array<double, 4>> v;
  for (const G4Material* m : *G4Material::GetMaterialTable()) {
    const int i = p.GetIndex(m), k = a.GetIndex(m);
    const double unit = MeV * cm2 / g;
    v.push_back({i < 0 ? 0 : p.GetElectronicDEDX(i, 0.1) / unit, i < 0 ? 0 : p.GetElectronicDEDX(i, 1.5) / unit, k < 0 ? 0 : a.GetElectronicDEDX(k, 0.1) / unit,
                 k < 0 ? 0 : a.GetElectronicDEDX(k, 3.) / unit});
  }
  return v;
}
#include "interface.inc"
int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "interface") == 0) { std::fputs(what_it_says().c_str(), stdout); return 0; }
  if (argc > 1 && std::strcmp(argv[1], "graphite") == 0) {  // the numbers of docs/RISK.md V1213
    for (const char* name : {"G4_GRAPHITE", "G4_C", "G4_GRAPHITE_POROUS"}) {
      const G4Material* m = G4NistManager::Instance()->FindOrBuildMaterial(name);
      G4PSTARStopping p; G4ASTARStopping a; p.Initialise(); a.Initialise();
      G4BraggModel b; G4DataVector cuts(4, 1. * GeV); b.Initialise(G4Proton::Proton(), cuts);
      for (double e : {0.01, 0.05, 0.1, 0.3, 1., 1.9}) { std::printf("%s %g MeV %.6g MeV cm2/g\n", name, e, b.ComputeDEDXPerVolume(m, G4Proton::Proton(), e, 1. * GeV) / m->GetDensity() / (MeV * cm2 / g)); }
    }
    return 0;
  }
  if (argc > 1) {
    for (int z = 1; z < 99; ++z) {
      const G4Element* e = G4NistManager::Instance()->FindOrBuildElement(z);
      std::printf("%s\n", e->GetSymbol().c_str());
      for (int k = 0; k < static_cast<int>(e->GetNumberOfIsotopes()); ++k) {
        std::printf("{%d, %d, %.17g, %.17g}\n", z, e->GetIsotope(k)->GetN(), e->GetIsotope(k)->GetA() / (g / mole), e->GetRelativeAbundanceVector()[k]);
      }
    }
    return 0;
  }
  for (const G4Material* m : make()) {
    const auto* i = m->GetIonisation();
    std::printf("%s %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g", m->GetName().c_str(), i->GetMeanExcitationEnergy() / eV,
                m->GetElectronDensity(), i->GetCdensity(), i->GetX0density(), i->GetX1density(), i->GetAdensity(), i->GetMdensity(), i->GetD0density(), m->GetRadlen(),
                i->GetInvA23(), i->GetFermiEnergy(), i->GetF2fluct(), i->GetEnergy1fluct());
    for (std::size_t k = 0; k < m->GetNumberOfElements(); ++k) { std::printf(" %d %.12g", (*m->GetElementVector())[k]->GetZasInt(), m->GetVecNbOfAtomsPerVolume()[k]); }
    std::printf("\n");
  }
  masses_and_units();
}
