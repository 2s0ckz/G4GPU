// Solids made of solids on the card, one to four booleans deep (docs/RISK.md V1262). The stepping kernels' way to such a solid calls itself, ptxas cannot add its
// stack up, and with the fixed 16,384 bytes a neutron beside two nested booleans and a photon beside three wrote beyond it: the run ended with "an illegal memory access".
//
// ONE SHAPE, FIVE TIMES: a plate of water with six slots, three pairs of which one slot is turned against the other, in a mother that is turned and shifted.
//   depth 0   the slots are boxes of vacuum placed in the plate: no boolean at all, the answer the others must have
//   depth 1   each pair is one G4UnionSolid of vacuum
//   depth 2-4 the first one, two or three pairs are cut out of the plate, G4SubtractionSolid(G4SubtractionSolid(...), pair), the rest stay placed
// Photons, electrons and neutrons. All runs are in one program, so every Upload has to count anew: the stack must go down again after a deep scene and after a
// beam whose reactions raised it, and up again. What is reserved is read from the driver after every run.
//
//   test_deep_booleans [events]
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "g4/G4Box.hh"
#include "g4/G4Event.hh"
#include "g4/G4LogicalVolume.hh"
#include "g4/G4MultiFunctionalDetector.hh"
#include "g4/G4NistManager.hh"
#include "g4/G4PSEnergyDeposit.hh"
#include "g4/G4PVPlacement.hh"
#include "g4/G4ParticleGun.hh"
#include "g4/G4ParticleTable.hh"
#include "g4/G4RotationMatrix.hh"
#include "g4/G4RunManagerFactory.hh"
#include "g4/G4SDManager.hh"
#include "g4/G4Step.hh"
#include "g4/G4SubtractionSolid.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4UImanager.hh"
#include "g4/G4UnionSolid.hh"
#include "g4/G4UserEventAction.hh"
#include "g4/G4UserSteppingAction.hh"
#include "g4/G4VUserActionInitialization.hh"
#include "g4/G4VUserDetectorConstruction.hh"
#include "g4/G4VUserPrimaryGeneratorAction.hh"
#include "g4/QBBC.hh"
#include "g4/Randomize.hh"

namespace {

int g_depth = 0, g_run = 0;
std::string g_particle = "gamma";
double g_energy = 6;
G4LogicalVolume* g_plate = nullptr;
double g_event = 0, g_sum = 0, g_sum2 = 0;
long g_events = 0;

class Detector : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    G4Material* vac = nist->FindOrBuildMaterial("G4_Galactic");
    auto* wl = new G4LogicalVolume(new G4Box("World", 300 * mm, 300 * mm, 300 * mm), vac, "World");
    auto* world = new G4PVPlacement(nullptr, G4ThreeVector(), wl, "World", nullptr, false, 0, false);
    auto* mr = new G4RotationMatrix;
    mr->rotateX(20 * deg);
    mr->rotateZ(15 * deg);
    auto* ml = new G4LogicalVolume(new G4Box("Mother", 130 * mm, 80 * mm, 80 * mm), vac, "Mother");
    new G4PVPlacement(mr, G4ThreeVector(10 * mm, -7 * mm, 5 * mm), ml, "Mother", wl, false, 0, false);

    // The second slot of a pair is 18 mm beside the first and turned by 30 degrees; they do not touch, so that depth 0 can place them one by one.
    const G4ThreeVector beside(0, 18 * mm, 0);
    auto* turn = new G4RotationMatrix;
    turn->rotateZ(30 * deg);
    auto* pair_turn = new G4RotationMatrix;
    pair_turn->rotateZ(-40 * deg);
    auto* both = new G4RotationMatrix((*turn) * (*pair_turn));
    auto* cut = new G4Box("Cut", 15 * mm, 4 * mm, 51 * mm);
    auto* slot = new G4Box("Slot", 15 * mm, 4 * mm, 50 * mm);
    auto* cuts = new G4UnionSolid("Cuts", cut, cut, turn, beside);
    const int cut_out = g_depth > 1 ? g_depth - 1 : 0;
    const auto at = [](int i) { return G4ThreeVector((-60 + 60 * i) * mm, -10 * mm, 0); };

    G4VSolid* s = new G4Box("Plate", 100 * mm, 50 * mm, 50 * mm);
    for (int i = 0; i < cut_out; ++i) { s = new G4SubtractionSolid("Plate", s, cuts, pair_turn, at(i)); }
    g_plate = new G4LogicalVolume(s, nist->FindOrBuildMaterial("G4_WATER"), "Plate");
    new G4PVPlacement(nullptr, G4ThreeVector(), g_plate, "Plate", ml, false, 0, false);

    if (g_depth > 0) {
      auto* l = new G4LogicalVolume(new G4UnionSolid("Slots", slot, slot, turn, beside), vac, "Slots");
      for (int i = cut_out; i < 3; ++i) { new G4PVPlacement(pair_turn, at(i), l, "Slots", g_plate, false, i, false); }
    } else {
      auto* l = new G4LogicalVolume(slot, vac, "Slot");
      const G4ThreeVector second = pair_turn->inverse() * beside;
      for (int i = 0; i < 3; ++i) {
        new G4PVPlacement(pair_turn, at(i), l, "Slot", g_plate, false, 2 * i, false);
        new G4PVPlacement(both, at(i) + second, l, "Slot", g_plate, false, 2 * i + 1, false);
      }
    }
    return world;
  }
  void ConstructSDandField() override {
    auto* det = new G4MultiFunctionalDetector("plate" + std::to_string(g_run));
    G4SDManager::GetSDMpointer()->AddNewDetector(det);
    det->RegisterPrimitive(new G4PSEnergyDeposit("edep"));
    SetSensitiveDetector(g_plate, det);
  }
};

class Stepping : public G4UserSteppingAction {
  void UserSteppingAction(const G4Step* step) override {
    const auto* v = step->GetPreStepPoint()->GetTouchableHandle()->GetVolume();
    if (v != nullptr && v->GetLogicalVolume() == g_plate) { g_event += step->GetTotalEnergyDeposit() / MeV; }
  }
};

class PerEvent : public G4UserEventAction {
 public:
  void BeginOfEventAction(const G4Event*) override { g_event = 0; }
  void EndOfEventAction(const G4Event*) override {
    g_sum += g_event;
    g_sum2 += g_event * g_event;
    ++g_events;
    g_event = 0;
  }
};

class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  Gun() : gun_(new G4ParticleGun(1)) { gun_->SetParticleMomentumDirection(G4ThreeVector(0, 0, 1)); }
  void GeneratePrimaries(G4Event* e) override {
    gun_->SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle(g_particle));
    gun_->SetParticleEnergy(g_energy * MeV);
    gun_->SetParticlePosition(G4ThreeVector(100 * (2 * G4UniformRand() - 1) * mm, 50 * (2 * G4UniformRand() - 1) * mm, -250 * mm));
    gun_->GeneratePrimaryVertex(e);
  }

 private:
  G4ParticleGun* gun_;
};

class Actions : public G4VUserActionInitialization {
 public:
  void Build() const override {
    SetUserAction(new Gun);
    SetUserAction(new PerEvent);
    SetUserAction(new Stepping);
  }
};

struct Case {
  const char* particle;
  double energy;
  int depth;
};

}  // namespace

int main(int argc, char** argv) {
  const int events = argc > 1 ? std::atoi(argv[1]) : 100000;
  if (std::getenv("G4GPU_STACK_BYTES") != nullptr) {
    std::printf("FAIL: G4GPU_STACK_BYTES is set, and this test is about what the engine reserves by itself\n");
    return 1;
  }
  // Depth 0 comes first for each particle, being the answer. The neutrons are in the middle: their reactions raise the stack, and the photons and electrons
  // after them start with a shallow scene.
  const std::vector<Case> cases = {{"gamma", 6, 0}, {"gamma", 6, 4}, {"gamma", 6, 1}, {"gamma", 6, 3},    {"gamma", 6, 2},    {"neutron", 50, 0}, {"neutron", 50, 4}, {"neutron", 50, 2},
                                   {"neutron", 50, 1}, {"neutron", 50, 3}, {"e-", 20, 0}, {"e-", 20, 4}, {"e-", 20, 2}, {"e-", 20, 3}, {"e-", 20, 1}};
  // What docs/RISK.md V1262 says, in numbers and not through the engine's own function.
  const std::size_t reserve[5] = {16384, 16384, 20480, 24576, 28672};

  auto* rm = G4RunManagerFactory::CreateRunManager(G4RunManagerType::Serial);
  g_particle = cases[0].particle; g_energy = cases[0].energy; g_depth = cases[0].depth;
  rm->SetUserInitialization(new Detector);
  rm->SetUserInitialization(new QBBC);
  rm->SetUserInitialization(new Actions);
  rm->Initialize();
  G4UImanager::GetUIpointer()->ApplyCommand("/random/setSeeds 41 77");

  int failed = 0;
  double want = 0, want_err = 0;
  std::vector<std::string> lines;
  for (const Case& c : cases) {
    g_particle = c.particle; g_energy = c.energy; g_depth = c.depth;
    if (g_run++ > 0) { rm->ReinitializeGeometry(true); }
    g_sum = g_sum2 = 0; g_events = 0;
    rm->BeamOn(events);
    std::size_t limit = 0;
    cudaDeviceGetLimit(&limit, cudaLimitStackSize);
    const double n = static_cast<double>(g_events), mean = g_sum / n, err = std::sqrt((g_sum2 / n - mean * mean) / n);
    if (c.depth == 0) { want = mean; want_err = err; }
    const double sigma = c.depth == 0 ? 0 : (mean - want) / std::sqrt(err * err + want_err * want_err);
    // Neutrons may have more, for their reactions, and never less.
    const bool hadron = std::string(c.particle) == "neutron";
    const bool stack_ok = hadron ? limit >= reserve[c.depth] : limit == reserve[c.depth];
    const bool ok = g_events == events && mean > 0 && std::fabs(sigma) < 4 && stack_ok;
    failed += ok ? 0 : 1;
    char line[240];
    std::snprintf(line, sizeof line, "%s %-7s %3g MeV, %d deep: %.5f +- %.5f MeV a primary, %+.1f sigma from depth 0; %zu bytes of stack, %s %zu", ok ? "ok  " : "FAIL", c.particle, c.energy,
                  c.depth, mean, err, sigma, limit, hadron ? "at least" : "wanted", reserve[c.depth]);
    lines.push_back(line);
    std::fflush(stdout);
  }
  std::printf("\n");
  for (const std::string& l : lines) { std::printf("%s\n", l.c_str()); }
  std::printf("test_deep_booleans: %s\n", failed == 0 ? "OK" : "FAILED");
  delete rm;
  return failed == 0 ? 0 : 1;
}
