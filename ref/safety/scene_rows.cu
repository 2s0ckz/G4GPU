// Two scenes for g4dose, to be named on its nvcc line beside src/scenes/scene_b1.cu, for docs/RISK.md V1270. What they hold comes from the environment:
//
//   lattice    ROW_N blocks of bone, 20 mm wide, at places of a 7 x 7 x 7 lattice in a box of water of 200 mm, placed one by one; a beam of ROW_P (proton)
//              of ROW_E MeV (150) over the box's face. For what a step costs as the daughters grow.
//   discs      a G4PVParameterised of eight discs of bone of growing radius in water, as in example B2b; electrons of ROW_E MeV (3) to all sides from a box of
//              40 x 40 x 70 mm. Geant4 11.1.1 has 1.0124 +- 0.0007 MeV in them, and 1.0258 +- 0.0007 with a safety that asks all the copies.
#include <cmath>
#include <cstdlib>
#include <string>

#include "g4/G4PVParameterised.hh"
#include "scenes/scene_registry.hh"

namespace g4gpu::scenes {
namespace {

double number(const char* name, double otherwise) { return std::getenv(name) != nullptr ? std::atof(std::getenv(name)) : otherwise; }

struct Discs : G4VPVParameterisation {
  static G4ThreeVector at(int i) { return {0, 0, (i - 3.5) * 8 * mm}; }
  static G4double radius(int i) { return (8 + 3 * i) * mm; }
  void ComputeTransformation(const G4int i, G4VPhysicalVolume* v) const override { v->SetTranslation(at(i)); }
  using G4VPVParameterisation::ComputeDimensions;
  void ComputeDimensions(G4Tubs& t, const G4int i, const G4VPhysicalVolume*) const override { t.SetOuterRadius(radius(i)); }
};

class RowDetector : public G4VUserDetectorConstruction {
 public:
  explicit RowDetector(bool discs) : discs_(discs) {}
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto *water = nist->FindOrBuildMaterial("G4_WATER"), *bone = nist->FindOrBuildMaterial("G4_BONE_COMPACT_ICRU");
    auto* world = new G4LogicalVolume(new G4Box("World", 200 * mm, 200 * mm, 200 * mm), nist->FindOrBuildMaterial("G4_AIR"), "World");
    auto* top = new G4PVPlacement(nullptr, G4ThreeVector(), world, "World", nullptr, false, 0);
    const G4double half = discs_ ? 60 * mm : 100 * mm;
    auto* box = new G4LogicalVolume(new G4Box("Water", half, half, half), water, "Water");
    new G4PVPlacement(nullptr, G4ThreeVector(), box, "Water", world, false, 0);
    scored_ = new G4LogicalVolume(discs_ ? static_cast<G4VSolid*>(new G4Tubs("Bone", 0, 10 * mm, 2 * mm, 0, twopi)) : new G4Box("Bone", 10 * mm, 10 * mm, 10 * mm), bone, "Bone");
    if (discs_) {
      new G4PVParameterised("Bone", scored_, box, kZAxis, 8, new Discs);
    } else {
      const int n = static_cast<int>(number("ROW_N", 100));
      for (int i = 0; i < n; ++i) {
        const int cell = i * 130 % 343;  // 130 and 343 have no common factor, so every place is taken once
        new G4PVPlacement(nullptr, G4ThreeVector((cell % 7 - 3) * 28 * mm, (cell / 7 % 7 - 3) * 28 * mm, (cell / 49 - 3) * 28 * mm), scored_, "Bone", box, false, i);
      }
    }
    return top;
  }
  void ConstructSDandField() override {
    auto* det = new G4MultiFunctionalDetector("BoneSD");
    det->RegisterPrimitive(new G4PSEnergyDeposit("edep"));
    SetSensitiveDetector(scored_, det);
  }

 private:
  bool discs_;
  G4LogicalVolume* scored_ = nullptr;
};

class RowPrimary : public G4VUserPrimaryGeneratorAction {
 public:
  explicit RowPrimary(bool discs) : discs_(discs) {
    const char* const name = discs ? "e-" : std::getenv("ROW_P") != nullptr ? std::getenv("ROW_P") : "proton";
    gun_ = new G4ParticleGun(1);
    gun_->SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle(name));
    gun_->SetParticleMomentumDirection(G4ThreeVector(0, 0, 1));
    gun_->SetParticleEnergy(number("ROW_E", discs ? 3 : 150) * MeV);
    if (G4RunManager::Instance() != nullptr) { G4RunManager::Instance()->SetGun(gun_); }
  }
  ~RowPrimary() override { delete gun_; }
  void GeneratePrimaries(G4Event* event) override {
    if (discs_) {
      const G4double c = 2 * G4UniformRand() - 1, f = twopi * G4UniformRand(), s = std::sqrt(1 - c * c);
      const G4double x = 40 * (G4UniformRand() - 0.5), y = 40 * (G4UniformRand() - 0.5), z = 70 * (G4UniformRand() - 0.5);
      gun_->SetParticlePosition(G4ThreeVector(x, y, z));
      gun_->SetParticleMomentumDirection(G4ThreeVector(s * std::cos(f), s * std::sin(f), c));
    } else {
      gun_->SetParticlePosition(G4ThreeVector(196 * (G4UniformRand() - 0.5), 196 * (G4UniformRand() - 0.5), -101));
    }
    gun_->GeneratePrimaryVertex(event);
  }

 private:
  bool discs_;
  G4ParticleGun* gun_ = nullptr;
};

template <bool kDiscs>
void setup(G4RunManager* rm) {
  rm->SetUserInitialization(new RowDetector(kDiscs));
  rm->SetUserAction(new RowPrimary(kDiscs));
  rm->SetCutValue(0.7 * mm);
}
[[maybe_unused]] const AutoRegister kLattice("lattice", setup<false>);
[[maybe_unused]] const AutoRegister kDiscs("discs", setup<true>);

}  // namespace
}  // namespace g4gpu::scenes
