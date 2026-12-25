// g4_hits <program>: ref/hits/hits.inc against Geant4 11.1.1. Its own navigator says which volume a point is in, and its own detectors and scorers get a step there. No physics: the
// order of the calls is that of G4EventManager::DoProcessing and G4RunManager::ProcessOneEvent.
#include <cstdlib>
#include "G4Box.hh"
#include "G4Event.hh"
#include "G4Geantino.hh"
#include "G4GeometryManager.hh"
#include "G4HCofThisEvent.hh"
#include "G4LogicalVolume.hh"
#include "G4MultiFunctionalDetector.hh"
#include "G4Navigator.hh"
#include "G4NistManager.hh"
#include "G4PSDoseDeposit.hh"
#include "G4PSEnergyDeposit.hh"
#include "G4PVParameterised.hh"
#include "G4PVPlacement.hh"
#include "G4PVReplica.hh"
#include "G4Run.hh"
#include "G4SDManager.hh"
#include "G4StatDouble.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4PhysicalConstants.hh"
#include "G4THitsMap.hh"
#include "G4TouchableHistory.hh"
#include "G4Track.hh"
#include "G4Transform3D.hh"
#include "G4Tubs.hh"
#include "G4UserEventAction.hh"
#include "G4VPVParameterisation.hh"
#include "G4VSensitiveDetector.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4RunManager.hh"
#include "G4VUserPhysicsList.hh"
#include "hits.inc"

namespace {
/// Geant4 makes no user action before it has a physics list. Nothing is tracked here.
struct NoPhysics : G4VUserPhysicsList {
  void ConstructParticle() override {}
  void ConstructProcess() override {}
};
}  // namespace

int main(int argc, char** argv) {
  hits::out = [](const char* l) { std::printf("%% %s\n", l); std::fflush(stdout); };
  const int program = argc > 1 ? std::atoi(argv[1]) : 0;
  if (program == hits::kPrograms) { hits::maps(); hits::units(); return 0; }

  G4RunManager* const manager = new G4RunManager;
  manager->SetUserInitialization(new NoPhysics);
  hits::Detector detector(program);
  G4VPhysicalVolume* const world = detector.Construct();
  detector.ConstructSDandField();
  G4GeometryManager::GetInstance()->CloseGeometry(true);
  G4Navigator navigator;
  navigator.SetWorldVolume(world);
  G4SDManager* const sd = G4SDManager::GetSDMpointer();

  hits::Sums run;
  hits::Events events;
  int primary = 0;
  for (int e = 0; e < hits::kEvents; ++e) {
    G4Event event(e);
    event.SetHCofThisEvent(sd->PrepareNewEvent());
    events.BeginOfEventAction(&event);
    for (int p = 0; p < hits::primaries(program, e); ++p, ++primary) {
      for (const hits::Left& l : hits::left(primary, 100.)) {
        const G4ThreeVector at(l.x, l.y, l.z);
        G4VPhysicalVolume* const pv = navigator.LocateGlobalPointAndSetup(at, nullptr, false, true);
        G4Track track(new G4DynamicParticle(G4Geantino::Definition(), G4ThreeVector(0, 0, 1), 1.), 0., at);
        track.SetWeight(hits::weight(program, primary));
        G4Step step;
        step.SetTrack(&track);
        track.SetStep(&step);
        step.GetPreStepPoint()->SetTouchableHandle(G4TouchableHandle(navigator.CreateTouchableHistory()));
        step.GetPreStepPoint()->SetMaterial(pv->GetLogicalVolume()->GetMaterial());
        step.GetPreStepPoint()->SetWeight(track.GetWeight());
        step.SetStepLength(1.);
        step.SetTotalEnergyDeposit(l.e);
        if (G4VSensitiveDetector* const d = pv->GetLogicalVolume()->GetSensitiveDetector()) { d->Hit(&step); }
      }
    }
    sd->TerminateCurrentEvent(event.GetHCofThisEvent());
    events.EndOfEventAction(&event);
    run.RecordEvent(&event);
  }
  run.show_all();
  G4GeometryManager::GetInstance()->OpenGeometry();
  std::fflush(stdout);
  std::_Exit(0);
}
