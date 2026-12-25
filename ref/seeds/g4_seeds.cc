// What Geant4 11.1.1 does with a program that seeds the engine in GeneratePrimaries of every event (docs/RISK.md V1208): two runs of 400 photons of 6 MeV into
// water, and the energy that each event leaves. Built like ref/weights; no argument.
#include <cstdio>
#include <set>
#include <string>
#include <vector>
#include "G4Box.hh"
#include "G4Event.hh"
#include "G4EventManager.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4RunManagerFactory.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4UserEventAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VUserActionInitialization.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "QBBC.hh"
#include "Randomize.hh"

namespace {
constexpr int kEvents = 400;
std::vector<double> dose;  // by event; each is written by the one thread that has the event
int seeding = 0;           // 0: none; 1: one seed for all events; 2: a seed by the event's number

struct Water : G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* const w = new G4LogicalVolume(new G4Box("w", 10 * cm, 10 * cm, 10 * cm), G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER"), "w");
    return new G4PVPlacement(nullptr, {}, w, "w", nullptr, false, 0);
  }
};
struct Gun : G4VUserPrimaryGeneratorAction {
  Gun() { gun.SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle("gamma")); gun.SetParticleEnergy(6 * MeV); gun.SetParticleMomentumDirection({0, 0, 1}); }
  void GeneratePrimaries(G4Event* e) override {
    if (seeding != 0) { G4Random::setTheSeed(seeding == 1 ? 4711 : 4711 + e->GetEventID()); }
    gun.SetParticlePosition({(G4UniformRand() - 0.5) * cm, (G4UniformRand() - 0.5) * cm, -10 * cm});
    gun.GeneratePrimaryVertex(e);
  }
  G4ParticleGun gun;
};
struct Steps : G4UserSteppingAction {
  void UserSteppingAction(const G4Step* s) override { sum += s->GetTotalEnergyDeposit(); }
  double sum = 0;
};
struct Events : G4UserEventAction {
  explicit Events(Steps* s) : steps(s) {}
  void BeginOfEventAction(const G4Event*) override { steps->sum = 0; }
  void EndOfEventAction(const G4Event* e) override { dose[static_cast<std::size_t>(e->GetEventID())] = steps->sum; }
  Steps* steps;
};
struct Actions : G4VUserActionInitialization {
  void Build() const override {
    SetUserAction(new Gun);
    auto* const s = new Steps;
    SetUserAction(s);
    SetUserAction(new Events(s));
  }
};
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {  // each in a process of its own
    for (const char* manager : {"serial", "mt1", "mt4", "tasks4"}) {
      for (int s = 0; s < 3; ++s) {
        std::fflush(stdout);
        const std::string me = std::string("\"\"") + argv[0] + "\" " + manager + " " + std::to_string(s) + " | findstr /b /c:\"= \"\"";
        if (std::system(me.c_str()) != 0) { std::printf("= %s %d did not run\n", manager, s); }
      }
    }
    return 0;
  }
  const std::string manager = argv[1];
  seeding = std::atoi(argv[2]);
  auto* const rm = G4RunManagerFactory::CreateRunManager(manager == "serial" ? G4RunManagerType::SerialOnly : manager == "tasks4" ? G4RunManagerType::TaskingOnly : G4RunManagerType::MTOnly);
  const int before = rm->GetNumberOfThreads();
  rm->SetNumberOfThreads(manager == "mt1" ? 1 : 4);
  rm->SetUserInitialization(new Water);
  rm->SetUserInitialization(new QBBC(0));
  rm->SetUserInitialization(new Actions);
  rm->Initialize();
  std::vector<double> run[2];
  for (auto& r : run) {
    dose.assign(kEvents, -1);
    rm->BeamOn(kEvents);
    r = dose;
  }
  int same = 0;
  double sum[2] = {0, 0};
  for (int i = 0; i < kEvents; ++i) { same += run[0][static_cast<std::size_t>(i)] == run[1][static_cast<std::size_t>(i)] && run[0][static_cast<std::size_t>(i)] > 0; sum[0] += run[0][static_cast<std::size_t>(i)]; sum[1] += run[1][static_cast<std::size_t>(i)]; }
  int with_dose = 0;
  for (double d : run[0]) { with_dose += d > 0; }
  std::printf("= %-7s %-26s threads %d at first, then %d; different doses in run 1: %3zu of %d; events with a dose that run 2 repeats: %3d of %3d; MeV/event %.6f %.6f\n", manager.c_str(),
              seeding == 0 ? "no seed" : seeding == 1 ? "one seed in every event" : "a seed by the event's id", before, rm->GetNumberOfThreads(),
              std::set<double>(run[0].begin(), run[0].end()).size(), kEvents, same, with_dose, sum[0] / kEvents, sum[1] / kEvents);
  delete rm;
  return 0;
}
