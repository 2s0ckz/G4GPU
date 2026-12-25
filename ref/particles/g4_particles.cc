// What Geant4 11.1.1 with QBBC says of every particle that the port has a name for, and of some ions (tests/test_particles.cu; docs/RISK.md V1203).
// g4_particles [table]: with an argument the lines of src/g4/G4ParticleProperties.hh.
#include <cstdio>
#include <cstdlib>
#include <string>
#include "G4Box.hh"
#include "G4IonTable.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4Event.hh"
#include "G4ParticleTable.hh"
#include "G4PrimaryParticle.hh"
#include "G4PrimaryVertex.hh"
#include "G4RunManager.hh"
#include "G4SystemOfUnits.hh"
#include "G4VUserDetectorConstruction.hh"
#include "QBBC.hh"
#include "names.inc"
struct Box : G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* w = new G4LogicalVolume(new G4Box("W", m, m, m), G4NistManager::Instance()->FindOrBuildMaterial("G4_AIR"), "W");
    return new G4PVPlacement(nullptr, {}, w, "W", nullptr, false, 0);
  }
};
int main(int argc, char** argv) {
  G4RunManager rm;
  rm.SetUserInitialization(new Box);
  rm.SetUserInitialization(new QBBC(0));
  rm.Initialize();
  const bool table = argc > 1;
  const auto line = [table](const char* asked, G4ParticleDefinition* d) {
    if (d == nullptr) {
      std::printf(table ? "" : "@ %s none\n", asked);
      return;
    }
    std::printf(table ? "    {\"%s\", \"%s\", \"%s\", %d, %d, %.17g, %.17g, %d, %d, %d, %d, %d, %d, %.17g, %.17g},\n" : "@ %s %s %s %d %d %.17g %.17g %d %d %d %d %d %d %.17g %.17g\n", d->GetParticleName().c_str(), d->GetParticleType().c_str(),
                d->GetParticleSubType().c_str(), d->GetPDGEncoding(), d->GetAntiPDGEncoding(), d->GetPDGCharge(), d->GetPDGLifeTime(), int(d->GetPDGStable()), int(d->IsShortLived()), d->GetPDGiSpin(), d->GetBaryonNumber(),
                d->GetLeptonNumber(), int(d->IsGeneralIon()), d->GetPDGMagneticMoment(), d->GetPDGMass());
    if (!table) { std::printf("@@ %d %d\n", d->GetAtomicNumber(), d->GetAtomicMass()); }
  };
  for (const char* const n : particles::names) { line(n, G4ParticleTable::GetParticleTable()->FindParticle(n)); }
  if (!table) {
    for (const auto& za : particles::ions) {
      auto* const d = G4IonTable::GetIonTable()->GetIon(za[0], za[1], 0.0);
      line("ion", d);
      if (d != nullptr) { std::printf("M %d %d %.17g %.17g %d %s\n", za[0], za[1], G4IonTable::GetIonTable()->GetNucleusMass(za[0], za[1]), G4IonTable::GetIonTable()->GetIonMass(za[0], za[1]), G4IonTable::GetNucleusEncoding(za[0], za[1]), G4IonTable::GetIonTable()->GetIon(G4IonTable::GetNucleusEncoding(za[0], za[1])) == d ? "same" : "other"); }
    }
  }
  if (!table) { particles::primaries([](const char* l) { std::printf("%s\n", l); }); }
  std::fflush(nullptr);
  std::_Exit(0);
}
