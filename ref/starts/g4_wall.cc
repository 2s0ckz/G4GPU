// The scenes of wall.inc in Geant4 11.1.1 with QBBC: g4_wall <wall|cone> <events> <seed>. Prints the mean deposit in the solid, MeV a primary, and its error.
#define WALL_GEANT4
#include <cstdio>
#include <string>

#include "G4Box.hh"
#include "G4Cons.hh"
#include "G4Event.hh"
#include "G4LogicalVolume.hh"
#include "G4MultiFunctionalDetector.hh"
#include "G4NistManager.hh"
#include "G4PSEnergyDeposit.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4PhysicalConstants.hh"
#include "G4RunManager.hh"
#include "G4SDManager.hh"
#include "G4SystemOfUnits.hh"
#include "G4THitsMap.hh"
#include "G4Tubs.hh"
#include "G4UserEventAction.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "QBBC.hh"
#include "Randomize.hh"
#include "wall.inc"

double g_sum = 0, g_square = 0;

struct Primary : G4VUserPrimaryGeneratorAction {
  explicit Primary(bool cone) : cone_(cone), gun_(1) {}
  void GeneratePrimaries(G4Event* event) override {
    gun_.SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle(wall_particle()));
    gun_.SetParticleEnergy(wall_energy());
    wall_primary(cone_, &gun_);
    gun_.GeneratePrimaryVertex(event);
  }
  bool cone_;
  G4ParticleGun gun_;
};

struct End : G4UserEventAction {
  void EndOfEventAction(const G4Event* event) override {
    double e = 0;
    if (auto* const all = event->GetHCofThisEvent()) {
      if (auto* const map = dynamic_cast<G4THitsMap<G4double>*>(all->GetHC(0))) {
        for (const auto& hit : *map->GetMap()) { e += *hit.second / MeV; }
      }
    }
    g_sum += e;
    g_square += e * e;
  }
};

int main(int argc, char** argv) {
  if (argc < 4) { std::printf("g4_wall <wall|cone> <events> <seed>\n"); return 1; }
  const bool cone = std::string(argv[1]) == "cone";
  const int n = std::atoi(argv[2]);
  G4Random::setTheSeed(std::atol(argv[3]));
  G4RunManager run;
  run.SetUserInitialization(new WallDetector(cone));
  auto* const physics = new QBBC(0);
  physics->SetDefaultCutValue(0.7 * mm);
  run.SetUserInitialization(physics);
  run.SetUserAction(new Primary(cone));
  run.SetUserAction(new End);
  run.Initialize();
  run.BeamOn(n);
  const double mean = g_sum / n;
  std::printf("RESULT %s %s %g MeV, %d events, seed %s: %.7g +- %.2g MeV a primary\n", argv[1], wall_particle(), wall_energy() / MeV, n, argv[3], mean, std::sqrt((g_square / n - mean * mean) / n));
}
