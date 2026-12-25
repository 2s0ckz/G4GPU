// What Geant4 11.1.1 does with a program's own G4Run: the expected lines of tests/test_run.cu. One process for each program (argument: its number).
#include <cstdio>
#include <cstdlib>
#include "G4Box.hh"
#include "G4Event.hh"
#include "G4EventManager.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4Run.hh"
#include "G4RunManager.hh"
#include "G4StateManager.hh"
#include "G4SystemOfUnits.hh"
#include "G4UserEventAction.hh"
#include "G4UserRunAction.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "QBBC.hh"
#include "run.inc"
struct Box : G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* w = new G4LogicalVolume(new G4Box("W", m, m, m), G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER"), "W");
    return new G4PVPlacement(nullptr, {}, w, "W", nullptr, false, 0);
  }
};
int main(int argc, char** argv) {
  const int which = argc > 1 ? std::atoi(argv[1]) : 0;
  runs::out = [](const char* l) { std::printf("%% %s\n", l); std::fflush(stdout); };
  std::printf("%% program %d\n", which);
  {
    G4RunManager m;
    m.SetUserInitialization(new Box);
    m.SetUserInitialization(new QBBC(0));
    m.Initialize();
    runs::program(m, which);
  }
  runs::say("done");
}
