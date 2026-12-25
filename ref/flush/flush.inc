// Energy in volumes that ba89's navigator missed or never let go (docs/RISK.md V1207): a program that Geant4 and this port compile alike (g4_flush.cc and tests/test_flush_dose.cu).
//
// "slices": ten slices, water and acrylic glass in turn, fill a tube of air, whose faces are theirs. "wedge": a piece of 30 degrees of a water cylinder of 400 mm radius, which the beam
// leaves through the face where phi ends, and a box of water behind it. The beam is a disc of 30 mm radius along the slices' axis, or across the wedge at 250 mm radius.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace flush {
inline std::string& scene() { static std::string s = "slices"; return s; }
inline G4ThreeVector beam_from() { const double a = 15 * deg; return scene() == "slices" ? G4ThreeVector(0, 0, -200) : G4ThreeVector(250 * std::cos(a) + 200 * std::sin(a), 250 * std::sin(a) - 200 * std::cos(a), 0); }
inline G4ThreeVector beam_along() { const double a = 15 * deg; return scene() == "slices" ? G4ThreeVector(0, 0, 1) : G4ThreeVector(-std::sin(a), std::cos(a), 0); }

class Detector : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    const auto mat = [](const char* n) { return G4NistManager::Instance()->FindOrBuildMaterial(n); };
    auto* world = new G4LogicalVolume(new G4Box("World", 600, 600, 600), mat("G4_AIR"), "World");
    auto* wp = new G4PVPlacement(nullptr, G4ThreeVector(), world, "World", nullptr, false, 0);
    if (scene() == "slices") {
      auto* tube = new G4LogicalVolume(new G4Tubs("tube", 0, 80, 100, 0, twopi), mat("G4_AIR"), "tube");
      new G4PVPlacement(nullptr, G4ThreeVector(), tube, "tube", world, false, 0);
      for (int i = 0; i < 10; ++i) {
        names.push_back("slice" + std::to_string(i));
        auto* s = new G4LogicalVolume(new G4Tubs("slice", 0, 80, 10, 0, twopi), mat(i % 2 == 0 ? "G4_WATER" : "G4_PLEXIGLASS"), names.back());
        new G4PVPlacement(nullptr, G4ThreeVector(0, 0, -90. + 20 * i), s, names.back(), tube, false, 0);
      }
    } else {
      names = {"wedge", "behind"};
      new G4PVPlacement(nullptr, G4ThreeVector(), new G4LogicalVolume(new G4Tubs("wedge", 100, 400, 100, 0, 30 * deg), mat("G4_WATER"), "wedge"), "wedge", world, false, 0);
      auto* turn = new G4RotationMatrix;
      turn->rotateZ(-15 * deg);
      const G4ThreeVector at = beam_from() + 350. * beam_along();
      new G4PVPlacement(turn, at, new G4LogicalVolume(new G4Box("behind", 50, 50, 50), mat("G4_WATER"), "behind"), "behind", world, false, 0);
    }
    return wp;
  }
  void ConstructSDandField() override {
    for (const std::string& n : names) {
      auto* d = new G4MultiFunctionalDetector("in_" + n);
      G4SDManager::GetSDMpointer()->AddNewDetector(d);
      scorers.push_back(new G4PSEnergyDeposit("energy"));
      d->RegisterPrimitive(scorers.back());
      SetSensitiveDetector(n, d);
    }
  }
  std::vector<std::string> names;
  std::vector<G4PSEnergyDeposit*> scorers;
};
class Source : public G4VUserPrimaryGeneratorAction {
 public:
  explicit Source(const std::string& particle) : gun_(1) {
    gun_.SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle(particle));
    gun_.SetParticleEnergy(particle == "gamma" ? 6 * MeV : 150 * MeV);
    gun_.SetParticleMomentumDirection(beam_along());
  }
  void GeneratePrimaries(G4Event* e) override {
    const double r = 30 * std::sqrt(G4UniformRand()), a = twopi * G4UniformRand();
    const G4ThreeVector across = beam_along().z() == 0 ? G4ThreeVector(0, 0, 1) : G4ThreeVector(1, 0, 0);
    gun_.SetParticlePosition(beam_from() + (r * std::cos(a)) * across + (r * std::sin(a)) * beam_along().cross(across));
    gun_.GeneratePrimaryVertex(e);
  }

 private:
  G4ParticleGun gun_;
};
}  // namespace flush
