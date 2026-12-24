// Prints what Geant4 makes of materials.inc, of some masses and of the units: the reference of tests/test_own_materials.cu (docs/RISK.md V1134, V1135).
//   cmake -S ref/own_materials -B <dir> -G "Visual Studio 16 2019" -A x64 -DGeant4_DIR=<install>/lib/cmake/Geant4, then run it with > ref/own_materials/g4_materials.txt
#include <cstdio>
#include <vector>
#include "G4Box.hh"
#include "G4Element.hh"
#include "G4IonisParamMat.hh"
#include "G4LogicalVolume.hh"
#include "G4Material.hh"
#include "G4PVPlacement.hh"
#include "G4PhysicalConstants.hh"
#include "G4SystemOfUnits.hh"
#include "materials.inc"
#include "masses_and_units.inc"
int main() {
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
