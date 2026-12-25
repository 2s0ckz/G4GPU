// No. 23 of docs/G4_FINDINGS.md: the density of G4NistManager::ConstructNewIdealGasMaterial against the gas law, and against NIST's own entries for four gases.
#include <cstdio>
#include "G4Material.hh"
#include "G4NistManager.hh"
#include "G4PhysicalConstants.hh"
#include "G4SystemOfUnits.hh"
#include "G4Version.hh"

int main() {
  auto* const nist = G4NistManager::Instance();
  std::printf("%s\n", G4Version.c_str());
  struct Of { const char *name, *nist; std::vector<G4String> elements; std::vector<G4int> atoms; };
  for (const Of& o : {Of{"nitrogen", "G4_N", {"N"}, {2}}, Of{"argon", "G4_Ar", {"Ar"}, {1}}, Of{"methane", "G4_METHANE", {"C", "H"}, {1, 4}}, Of{"carbon dioxide", "G4_CARBON_DIOXIDE", {"C", "O"}, {1, 2}}}) {
    const G4double t = 293.15 * kelvin, p = 1 * atmosphere;
    G4double molecule = 0;
    for (std::size_t i = 0; i < o.elements.size(); ++i) { molecule += o.atoms[i] * nist->GetAtomicMassAmu(o.elements[i]) * amu; }
    const G4double law = molecule * p / (k_Boltzmann * t);
    const G4Material* const m = nist->ConstructNewIdealGasMaterial(o.name, o.elements, o.atoms, true, t, p);
    std::printf("%-15s made %.5f mg/cm3, the gas law %.5f, ratio %.6f; %s %.5f\n", o.name, m->GetDensity() / (mg / cm3), law / (mg / cm3), m->GetDensity() / law, o.nist,
                nist->FindOrBuildMaterial(o.nist)->GetDensity() / (mg / cm3));
  }
  return 0;
}
