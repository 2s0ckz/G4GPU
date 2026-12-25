// e- of 0.3 MeV through 300 mm of air onto five tiles of water beside each other (P52, docs/RISK.md V1078): the energy left in the air and in each
// tile, how many enter each and how wide, and how often the safety Geant4's Urban model asks for decides the lateral displacement
// otherwise than the true distance to the nearest face does. Photons are not followed. tools/air_tiles.cu is the port's side.
//
//   air_tiles <events> <seed>       V1078: 1000000 events with each of the seeds 101 to 104
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "G4Box.hh"
#include "G4Event.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4PVPlacement.hh"
#include "G4ProcessManager.hh"
#include "G4IonisParamMat.hh"
#include "G4Material.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4Track.hh"
#include "G4UserEventAction.hh"
#include "G4UserStackingAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "QBBC.hh"
#include "Randomize.hh"
#define private public
#define protected public
#include "G4EmModelManager.hh"
#include "G4UrbanMscModel.hh"
#include "G4VMscModel.hh"
#include "G4VMultipleScattering.hh"
#undef private
#undef protected
#include "air_tiles.hh"
namespace {
air::Tally T;
double doverra(const G4Material* m) {  // G4UrbanMscModel::InitialiseModelCache; its table is not exported
  const double z = m->GetIonisation()->GetZeffective();
  return 9.6280e-1 - 8.4848e-2 * std::sqrt(z) + 4.3769e-3 * z;
}
G4UrbanMscModel* urban[2] = {};
G4VMultipleScattering* msc[2] = {};
struct Det : G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* n = G4NistManager::Instance();
    auto* w = new G4LogicalVolume(new G4Box("w", air::kWorld, air::kWorld, air::kWorld), n->FindOrBuildMaterial("G4_AIR"), "w");
    auto* top = new G4PVPlacement(nullptr, G4ThreeVector(), w, "w", nullptr, false, 0);
    auto* t = new G4LogicalVolume(new G4Box("t", air::kHalf, air::kHalf, air::kThick), n->FindOrBuildMaterial("G4_WATER"), "t");
    for (int i = 0; i < air::kTiles; ++i) { new G4PVPlacement(nullptr, G4ThreeVector(air::x_of(i), 0, air::kZ), t, "t", w, false, 1 + i); }
    return top;
  }
};
struct Gun : G4VUserPrimaryGeneratorAction {
  void GeneratePrimaries(G4Event* e) override {
    G4ParticleGun g(G4ParticleTable::GetParticleTable()->FindParticle("e-"), 1);
    g.SetParticleEnergy(air::kEnergy);
    g.SetParticlePosition(G4ThreeVector(0.3, -0.2, 0));
    g.SetParticleMomentumDirection(G4ThreeVector(0, 0, 1));
    g.GeneratePrimaryVertex(e);
  }
};
struct Stack : G4UserStackingAction {
  G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* t) override { return std::abs(t->GetDefinition()->GetPDGEncoding()) == 11 ? fUrgent : fKill; }
};
struct Ev : G4UserEventAction { void EndOfEventAction(const G4Event*) override { T.end(); } };
struct St : G4UserSteppingAction {
  void UserSteppingAction(const G4Step* s) override {
    const auto *a = s->GetPreStepPoint(), *b = s->GetPostStepPoint();
    const G4ThreeVector p = a->GetPosition(), q = b->GetPosition();
    const int from = a->GetTouchable()->GetCopyNumber(), to = b->GetPhysicalVolume() != nullptr ? b->GetTouchable()->GetCopyNumber() : -1;
    const int i = s->GetTrack()->GetDefinition()->GetPDGEncoding() == 11 ? 0 : 1;
    T.step(from, to, s->GetTotalEnergyDeposit(), b->GetKineticEnergy(), q.x(), q.y(), s->GetTrack()->GetTrackID() == 1);
    const auto* u = urban[i];
    if (from == 0 && urban[i] != nullptr && msc[i]->isActive && msc[i]->currentModel == u && u->tPathLength >= u->tlimitminfix) {
      const double d = u->currentRange * doverra(a->GetMaterial()), way = air::way(p.x(), p.y(), p.z());
      if (a->GetStepStatus() != fGeomBoundary) { T.decided(d < u->presafety, d < way); }
    }
  }
};
}  // namespace
int main(int argc, char** argv) {
  if (argc < 2) { std::printf("usage: air_tiles <events> [seed]\n"); return 2; }
  G4Random::setTheEngine(new CLHEP::MixMaxRng);
  G4Random::setTheSeed(argc > 2 ? std::atol(argv[2]) : 1);
  G4RunManager run;
  run.SetUserInitialization(new Det);
  run.SetUserInitialization(new QBBC(0));
  run.SetUserAction(new Gun);
  run.SetUserAction(new Stack);
  run.SetUserAction(new Ev);
  run.SetUserAction(new St);
  run.Initialize();
  run.BeamOn(1);  // the models are given to their processes when the first run begins
  T = air::Tally{};
  for (int i = 0; i < 2; ++i) {
    auto* v = G4ParticleTable::GetParticleTable()->FindParticle(i == 0 ? "e-" : "e+")->GetProcessManager()->GetProcessList();
    for (std::size_t k = 0; k < v->size(); ++k) {
      if (auto* m = dynamic_cast<G4VMultipleScattering*>((*v)[static_cast<G4int>(k)])) {
        msc[i] = m;
        for (auto* e : m->modelManager->models) { if (auto* u = dynamic_cast<G4UrbanMscModel*>(e)) { urban[i] = u; } }
      }
    }
  }
  if (urban[0] == nullptr || urban[1] == nullptr) { std::printf("no model\n"); return 1; }
  run.BeamOn(std::atoi(argv[1]));
  T.print("Geant4");
}
