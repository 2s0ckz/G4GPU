// The dose of electrons in and behind solids that are not boxes, and in a box and a phantom with such a solid elsewhere, on the card against 11.1.1 (docs/RISK.md V1263, V1243).
//
// Every other dose row with electrons has boxes, trapezoids and whole cones, and there the port was right. In a rod of water it had 22% too much, because a track in a solid without a
// safety of its own had no sideways displacement; and a plain box had 2.3% too much and 29% too little behind it, because a polycone stood 200 mm away. The steps are compared one by one in
// test_lepton_steps and test_hadron_steps. This is the same in the unit a user sees, through the finished kernels.
//
// Geant4's half is P61's program, D:\g4gpu\out\tmp\p61\deep\nested.cc "solid": QBBC, default cuts, seed 41, e- of 20 MeV along +z from z = -250 mm, evenly over a square, water in vacuum; "behind"
// is a box of water of 200 x 200 x 50 mm from z = 55 mm on. The grids have SetSkipEqualMaterials(false).
//
//   test_solid_dose [events]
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
#include "g4/G4PhysicalConstants.hh"
#include "g4/G4Polycone.hh"
#include "g4/G4RunManagerFactory.hh"
#include "g4/G4SDManager.hh"
#include "g4/G4Solids.hh"
#include "g4/G4Step.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4UImanager.hh"
#include "g4/G4UserEventAction.hh"
#include "g4/G4UserSteppingAction.hh"
#include "g4/G4VUserActionInitialization.hh"
#include "g4/G4VUserDetectorConstruction.hh"
#include "g4/G4VUserPrimaryGeneratorAction.hh"
#include "g4/QBBC.hh"
#include "g4/Randomize.hh"

namespace {

struct Case {
  const char* name;
  double half;                 // of the beam's square, mm
  double in, in_err, behind, behind_err;  // MeV a primary, 100,000 primaries of 11.1.1
};
const Case kCases[] = {{"rod, radius 5 mm, 100 mm long", 3, 7.225292, 0.008880, 9.766687, 0.009949},
                       {"cylinder, radius 50 mm, 100 mm long", 30, 17.792509, 0.009264, 0.544615, 0.004642},
                       {"box 80 x 80 x 100 mm, a small polycone 200 mm beside it", 30, 17.279155, 0.010306, 0.928449, 0.006518},
                       {"the box as a grid of 2 mm cells, one total", 30, 17.323148, 0.010369, 0.886686, 0.006341},
                       {"the box as a grid of 5 mm cells, one total", 30, 17.387689, 0.010208, 0.840867, 0.006155}};

int g_case = 0;
G4LogicalVolume* g_part[2] = {};
double g_event[2], g_sum[2], g_sum2[2];
long g_events = 0;

class Detector : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* water = nist->FindOrBuildMaterial("G4_WATER");
    auto* wl = new G4LogicalVolume(new G4Box("World", 300 * mm, 300 * mm, 300 * mm), nist->FindOrBuildMaterial("G4_Galactic"), "World");
    auto* world = new G4PVPlacement(nullptr, G4ThreeVector(), wl, "World", nullptr, false, 0, false);
    G4VSolid* s = nullptr;
    switch (g_case) {
      case 0: s = new G4Tubs("S", 0, 5 * mm, 50 * mm, 0, twopi); break;
      case 1: s = new G4Tubs("S", 0, 50 * mm, 50 * mm, 0, twopi); break;
      case 2: s = new G4Box("S", 40 * mm, 40 * mm, 50 * mm); break;
      case 3: s = new G4VoxelGrid("S", 40 * mm, 40 * mm, 50 * mm, 40, 40, 50); break;
      default: s = new G4VoxelGrid("S", 40 * mm, 40 * mm, 50 * mm, 16, 16, 20); break;
    }
    auto put = [&](G4VSolid* solid, const char* name, const G4ThreeVector& at) {
      auto* l = new G4LogicalVolume(solid, water, name);
      new G4PVPlacement(nullptr, at, l, name, wl, false, 0, false);
      return l;
    };
    g_part[0] = put(s, "In", G4ThreeVector());
    g_part[1] = put(new G4Box("Behind", 100 * mm, 100 * mm, 25 * mm), "Behind", G4ThreeVector(0, 0, 80 * mm));
    if (g_case == 2) {
      const G4double z[] = {-5 * mm, 5 * mm}, r0[] = {0, 0}, r1[] = {5 * mm, 5 * mm};
      put(new G4Polycone("Far", 0, twopi, 2, z, r0, r1), "Far", G4ThreeVector(240 * mm, 0, 0));
    }
    return world;
  }
  void ConstructSDandField() override {
    for (int i = 0; i < 2; ++i) {
      auto* det = new G4MultiFunctionalDetector("sd" + std::to_string(g_case) + (i == 0 ? "in" : "behind"));
      G4SDManager::GetSDMpointer()->AddNewDetector(det);
      det->RegisterPrimitive(new G4PSEnergyDeposit("edep"));
      SetSensitiveDetector(g_part[i], det);
    }
  }
};

class Stepping : public G4UserSteppingAction {
  void UserSteppingAction(const G4Step* step) override {
    const auto* v = step->GetPreStepPoint()->GetTouchableHandle()->GetVolume();
    if (v == nullptr) { return; }
    for (int i = 0; i < 2; ++i) {
      if (v->GetLogicalVolume() == g_part[i]) { g_event[i] += step->GetTotalEnergyDeposit() / MeV; }
    }
  }
};

class PerEvent : public G4UserEventAction {
 public:
  void BeginOfEventAction(const G4Event*) override { g_event[0] = g_event[1] = 0; }
  void EndOfEventAction(const G4Event*) override {
    for (int i = 0; i < 2; ++i) {
      g_sum[i] += g_event[i];
      g_sum2[i] += g_event[i] * g_event[i];
      g_event[i] = 0;
    }
    ++g_events;
  }
};

class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  Gun() : gun_(new G4ParticleGun(1)) {
    gun_->SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle("e-"));
    gun_->SetParticleEnergy(20 * MeV);
    gun_->SetParticleMomentumDirection(G4ThreeVector(0, 0, 1));
  }
  void GeneratePrimaries(G4Event* e) override {
    const double h = kCases[g_case].half;
    const double x = h * (2 * G4UniformRand() - 1), y = h * (2 * G4UniformRand() - 1);
    gun_->SetParticlePosition(G4ThreeVector(x * mm, y * mm, -250 * mm));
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

}  // namespace

int main(int argc, char** argv) {
  const int events = argc > 1 ? std::atoi(argv[1]) : 1000000;
  auto* rm = G4RunManagerFactory::CreateRunManager(G4RunManagerType::Serial);
  rm->SetUserInitialization(new Detector);
  rm->SetUserInitialization(new QBBC);
  rm->SetUserInitialization(new Actions);
  rm->Initialize();
  G4UImanager::GetUIpointer()->ApplyCommand("/random/setSeeds 42 77");

  int failed = 0;
  std::string lines;
  const int n_cases = static_cast<int>(sizeof kCases / sizeof kCases[0]);
  for (g_case = 0; g_case < n_cases; ++g_case) {
    if (g_case > 0) { rm->ReinitializeGeometry(true); }
    for (int i = 0; i < 2; ++i) { g_event[i] = g_sum[i] = g_sum2[i] = 0; }
    g_events = 0;
    rm->BeamOn(events);
    const Case& c = kCases[g_case];
    const double n = static_cast<double>(g_events);
    for (int i = 0; i < 2; ++i) {
      const double want = i == 0 ? c.in : c.behind, want_err = i == 0 ? c.in_err : c.behind_err;
      const double mean = g_sum[i] / n, err = std::sqrt((g_sum2[i] / n - mean * mean) / n);
      const double sigma = (mean - want) / std::sqrt(err * err + want_err * want_err);
      // Ten numbers; one of them beyond 3.5 by chance is one gate in 200.
      const bool ok = g_events == events && std::fabs(sigma) < 3.5;
      failed += ok ? 0 : 1;
      char line[256];
      std::snprintf(line, sizeof line, "%s %-56s %-6s %.4f +- %.4f MeV a primary, 11.1.1 %.4f +- %.4f, %+.2f%%, %+.1f sigma\n", ok ? "ok  " : "FAIL", c.name, i == 0 ? "in" : "behind", mean, err,
                    want, want_err, 100 * (mean / want - 1), sigma);
      lines += line;
    }
  }
  std::printf("\n%stest_solid_dose: %s\n", lines.c_str(), failed == 0 ? "OK" : "FAILED");
  delete rm;
  return failed == 0 ? 0 : 1;
}
