// step_range_physics.hh reaches the worker threads and a loop in main() does not (no. 27 of docs/G4_FINDINGS.md). One particle of 150 MeV per event in water, mean loss only, steps of 2 mm:
//   step_range_threads <none|main|physics> <threads, 0 = serial> [particle]
// 11.1.1 and 11.5.0: a proton ends at 159.396 mm with "none", with "main" in 2 threads the same, with "physics" at 158.477 mm, serial and in 2 threads. mu-: 583.082 and 543.734 mm in 11.1.1, 544.627 and 543.842 in 11.5.0.
#include <cmath>
#include <cstdio>
#include <string>
#include "G4Box.hh"
#include "G4EmParameters.hh"
#include "G4Event.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4RunManagerFactory.hh"
#include "G4StepLimiterPhysics.hh"
#include "G4SystemOfUnits.hh"
#include "G4Threading.hh"
#include "G4Track.hh"
#include "G4UImanager.hh"
#include "G4UserLimits.hh"
#include "G4UserTrackingAction.hh"
#include "G4VUserActionInitialization.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "QBBC.hh"
#include "step_range_physics.hh"
static std::string particle = "proton";
struct Detector : G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* w = new G4LogicalVolume(new G4Box("w", 2 * m, 2 * m, 2 * m), G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER"), "w");
    w->SetUserLimits(new G4UserLimits(2 * mm));
    return new G4PVPlacement(nullptr, G4ThreeVector(), w, "w", nullptr, false, 0);
  }
};
struct Gun : G4VUserPrimaryGeneratorAction {
  void GeneratePrimaries(G4Event* e) override {
    G4ParticleGun g(G4ParticleTable::GetParticleTable()->FindParticle(particle), 1);
    g.SetParticleEnergy(150 * MeV); g.SetParticleMomentumDirection(G4ThreeVector(0, 0, 1)); g.GeneratePrimaryVertex(e);
  }
};
struct Tracking : G4UserTrackingAction {
  void PostUserTrackingAction(const G4Track* t) override { if (t->GetParentID() == 0) { std::printf("MT thread %d: %s of 150 MeV ends at %.3f mm\n", G4Threading::G4GetThreadId(), particle.c_str(), t->GetPosition().z()); std::fflush(stdout); } }
};
struct Actions : G4VUserActionInitialization { void Build() const override { SetUserAction(new Gun); SetUserAction(new Tracking); } };
int main(int argc, char** argv) {
  const std::string how = argc > 1 ? argv[1] : "none"; const int threads = argc > 2 ? std::atoi(argv[2]) : 0;
  if (argc > 3) { particle = argv[3]; }
  auto* run = G4RunManagerFactory::CreateRunManager(threads > 0 ? G4RunManagerType::MTOnly : G4RunManagerType::SerialOnly);
  if (threads > 0) { run->SetNumberOfThreads(threads); }
  run->SetUserInitialization(new Detector);
  auto* physics = new QBBC(0);
  physics->RegisterPhysics(new G4StepLimiterPhysics);
  if (how == "physics") { physics->RegisterPhysics(new StepRangePhysics); }
  physics->SetDefaultCutValue(10 * m);
  run->SetUserInitialization(physics);
  run->SetUserInitialization(new Actions);
  G4EmParameters::Instance()->SetLossFluctuations(false);
  run->Initialize();
  if (how == "main") { for (auto* p : G4LossTableManager::Instance()->GetEnergyLossProcessVector()) { if (p && p->GetProcessName()[0] != 'e') { p->SetDEDXBinning(600); p->SetLinearLossLimit(1e-6); p->SetSpline(true); } } }
  for (const char* off : {"msc", "CoulombScat", "hadElastic", "protonInelastic", "muonNuclear", "muMinusCaptureAtRest", "Decay", "muBrems", "muPairProd", "hBrems", "hPairProd"}) { G4UImanager::GetUIpointer()->ApplyCommand(std::string("/process/inactivate ") + off); }
  run->BeamOn(threads > 0 ? 2 * threads : 1);
  delete run;
}
