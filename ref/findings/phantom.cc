// No. 26 of docs/G4_FINDINGS.md: electrons in a phantom with G4PhantomParameterisation's default, SkipEqualMaterials true, against the other ways to describe the same water.
//   phantom <box|param|walls|skip> <events> <seed> [nodisp]
// box: one G4Box. The others are 40 x 40 x 50 cells of 2 mm. param: no regular structure; walls: with SetSkipEqualMaterials(false); skip: as it comes. "nodisp" switches off
// the lateral displacement of multiple scattering in all of them.
// e- of 20 MeV over 60 x 60 mm on 80 x 80 x 100 mm of water in vacuum, 50 mm of water 5 mm behind it. A sensitive detector on the cells counts the hits whose deposit is no number.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "G4Box.hh"
#include "G4Event.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4PVParameterised.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4PhantomParameterisation.hh"
#include "G4RunManagerFactory.hh"
#include "G4SDManager.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4UImanager.hh"
#include "G4UserEventAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VSensitiveDetector.hh"
#include "G4VUserActionInitialization.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4Version.hh"
#include "QBBC.hh"
#include "Randomize.hh"

static std::string mode;
static G4LogicalVolume *cell = nullptr, *back = nullptr;
static double event[2], sum[2], sum2[2];  // in the cells, behind
static long hits_without_a_number = 0;

struct Cells : G4VSensitiveDetector {
  Cells() : G4VSensitiveDetector("cells") {}
  G4bool ProcessHits(G4Step* s, G4TouchableHistory*) override {
    if (!(s->GetTotalEnergyDeposit() >= 0)) { ++hits_without_a_number; }
    return true;
  }
};

struct Detector : G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* const water = G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER");
    auto* const wl = new G4LogicalVolume(new G4Box("World", 300, 300, 300), G4NistManager::Instance()->FindOrBuildMaterial("G4_Galactic"), "World");
    auto* const world = new G4PVPlacement(nullptr, {}, wl, "World", nullptr, false, 0);
    auto* const in = new G4LogicalVolume(new G4Box("In", 40, 40, 50), water, "In");
    auto* const placed = new G4PVPlacement(nullptr, {}, in, "In", wl, false, 0);
    cell = in;
    if (mode != "box") {
      cell = new G4LogicalVolume(new G4Box("Cell", 1, 1, 1), water, "Cell");
      auto* const p = new G4PhantomParameterisation;
      p->SetVoxelDimensions(1, 1, 1);
      p->SetNoVoxels(40, 40, 50);
      std::vector<G4Material*> all = {water};
      p->SetMaterials(all);
      p->SetMaterialIndices(new std::size_t[40 * 40 * 50]());
      p->BuildContainerSolid(placed);
      p->CheckVoxelsFillContainer(40, 40, 50);
      auto* const v = new G4PVParameterised("Cell", cell, in, mode == "param" ? kUndefined : kXAxis, 40 * 40 * 50, p);
      v->SetRegularStructureId(mode == "param" ? 0 : 1);
      if (mode != "skip") { p->SetSkipEqualMaterials(false); }
    }
    back = new G4LogicalVolume(new G4Box("Back", 100, 100, 25), water, "Back");
    new G4PVPlacement(nullptr, {0, 0, 80}, back, "Back", wl, false, 0);
    return world;
  }
  void ConstructSDandField() override {
    auto* const d = new Cells;
    G4SDManager::GetSDMpointer()->AddNewDetector(d);
    SetSensitiveDetector(cell, d);
  }
};

struct Stepping : G4UserSteppingAction {
  void UserSteppingAction(const G4Step* s) override {
    const auto* const l = s->GetPreStepPoint()->GetTouchableHandle()->GetVolume()->GetLogicalVolume();
    if (l == cell) { event[0] += s->GetTotalEnergyDeposit(); }
    if (l == back) { event[1] += s->GetTotalEnergyDeposit(); }
  }
};

struct PerEvent : G4UserEventAction {
  void BeginOfEventAction(const G4Event*) override { event[0] = event[1] = 0; }
  void EndOfEventAction(const G4Event*) override {
    for (int i = 0; i < 2; ++i) { sum[i] += event[i]; sum2[i] += event[i] * event[i]; }
  }
};

struct Gun : G4VUserPrimaryGeneratorAction {
  G4ParticleGun gun{1};
  void GeneratePrimaries(G4Event* e) override {
    gun.SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle("e-"));
    gun.SetParticleEnergy(20 * MeV);
    gun.SetParticleMomentumDirection({0, 0, 1});
    const double x = 30 * (2 * G4UniformRand() - 1), y = 30 * (2 * G4UniformRand() - 1);
    gun.SetParticlePosition({x, y, -250});
    gun.GeneratePrimaryVertex(e);
  }
};

struct Actions : G4VUserActionInitialization {
  void Build() const override { SetUserAction(new Gun); SetUserAction(new PerEvent); SetUserAction(new Stepping); }
};

int main(int argc, char** argv) {
  if (argc < 4) { std::printf("phantom <box|param|walls|skip> <events> <seed> [nodisp]\n"); return 2; }
  mode = argv[1];
  auto* const run = G4RunManagerFactory::CreateRunManager(G4RunManagerType::SerialOnly);
  run->SetUserInitialization(new Detector);
  run->SetUserInitialization(new QBBC(0));
  run->SetUserInitialization(new Actions);
  auto* const ui = G4UImanager::GetUIpointer();
  if (argc > 4 && ui->ApplyCommand("/process/msc/LateralDisplacement false") != 0) { return 1; }
  run->Initialize();
  ui->ApplyCommand("/random/setSeeds " + std::string(argv[3]) + " 77");
  ui->ApplyCommand("/run/beamOn " + std::string(argv[2]));
  const double n = std::atof(argv[2]);
  std::printf("%s %s%s:", G4Version.c_str(), mode.c_str(), argc > 4 ? ", no displacement" : "");
  for (int i = 0; i < 2; ++i) { std::printf(" %s %.3f +- %.3f MeV", i == 0 ? "in" : "behind", sum[i] / n, std::sqrt((sum2[i] / n - sum[i] * sum[i] / n / n) / n)); }
  std::printf("; hits whose deposit is no number: %ld\n", hits_without_a_number);
  delete run;
  return 0;
}
