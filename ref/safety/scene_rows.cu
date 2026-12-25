// Three scenes for g4dose, to be named on its nvcc line beside src/scenes/scene_b1.cu, for docs/RISK.md V1270 and docs/SLICES_STEP2.md. The environment
// says what they hold, ROW_N daughters (100) and a beam of ROW_P (proton) of ROW_E MeV (150, for photons take 1):
//
//   aside      ten blocks of bone in the beam and ROW_N - 10 more a quarter of a metre beside it, all in one box of water. The particles do the same for every
//              ROW_N, so the time shows what the number of daughters costs and nothing else. Scored are the ten.
//   layers     a calorimeter: ROW_N plates of bone behind each other in 200 mm of water, half of it bone, all in the beam. The steps grow as well.
//   discs      a G4PVParameterised of eight discs of bone of growing radius in water, as in example B2b; electrons of ROW_E MeV (3) to all sides from a box of
//              40 x 40 x 70 mm. Geant4 11.1.1 has 1.0124 +- 0.0007 MeV in them, and 1.0258 +- 0.0007 with a safety that asks all the copies.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "g4/G4PVParameterised.hh"
#include "scenes/scene_registry.hh"

namespace g4gpu::scenes {
namespace {

enum Kind { kAside, kLayers, kDiscs };

double number(const char* name, double otherwise) { return std::getenv(name) != nullptr ? std::atof(std::getenv(name)) : otherwise; }

struct Discs : G4VPVParameterisation {
  void ComputeTransformation(const G4int i, G4VPhysicalVolume* v) const override { v->SetTranslation(G4ThreeVector(0, 0, (i - 3.5) * 8 * mm)); }
  using G4VPVParameterisation::ComputeDimensions;
  void ComputeDimensions(G4Tubs& t, const G4int i, const G4VPhysicalVolume*) const override { t.SetOuterRadius((8 + 3 * i) * mm); }
};

class RowDetector : public G4VUserDetectorConstruction {
 public:
  explicit RowDetector(Kind kind) : kind_(kind) {}
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto *water = nist->FindOrBuildMaterial("G4_WATER"), *bone = nist->FindOrBuildMaterial("G4_BONE_COMPACT_ICRU");
    auto* world = new G4LogicalVolume(new G4Box("World", 500 * mm, 200 * mm, 200 * mm), nist->FindOrBuildMaterial("G4_AIR"), "World");
    auto* top = new G4PVPlacement(nullptr, G4ThreeVector(), world, "World", nullptr, false, 0);
    const G4double x = kind_ == kDiscs ? 60 * mm : kind_ == kAside ? 350 * mm : 100 * mm, yz = kind_ == kDiscs ? 60 * mm : 100 * mm;
    auto* box = new G4LogicalVolume(new G4Box("Water", x, yz, yz), water, "Water");
    new G4PVPlacement(nullptr, G4ThreeVector(), box, "Water", world, false, 0);
    const int n = static_cast<int>(number("ROW_N", 100));
    if (kind_ == kDiscs) {
      scored_ = new G4LogicalVolume(new G4Tubs("Bone", 0, 10 * mm, 2 * mm, 0, twopi), bone, "Bone");
      new G4PVParameterised("Bone", scored_, box, kZAxis, 8, new Discs);
    } else if (kind_ == kLayers) {
      const G4double pitch = 200 * mm / n;
      scored_ = new G4LogicalVolume(new G4Box("Bone", 90 * mm, 90 * mm, pitch / 4), bone, "Bone");
      for (int i = 0; i < n; ++i) { new G4PVPlacement(nullptr, G4ThreeVector(0, 0, (i + 0.5) * pitch - 100 * mm), scored_, "Bone", box, false, i); }
    } else {
      if (n < 10 || n > 330) { std::printf("\nFATAL: the scene aside takes ROW_N from 10 to 330.\n"); std::exit(2); }
      scored_ = new G4LogicalVolume(new G4Box("Bone", 9 * mm, 9 * mm, 8 * mm), bone, "Bone");
      auto* more = new G4LogicalVolume(new G4Box("Aside", 6 * mm, 6 * mm, 6 * mm), bone, "Aside");
      for (int i = 0; i < 10; ++i) { new G4PVPlacement(nullptr, G4ThreeVector(i % 2 == 0 ? -10 * mm : 10 * mm, 0, (i - 4.5) * 19 * mm), scored_, "Bone", box, false, i); }
      for (int i = 0; i < n - 10; ++i) {
        const int at = i * 129 % 320;  // 129 and 320 have no common factor: 5 x 8 x 8 places, each taken once
        new G4PVPlacement(nullptr, G4ThreeVector((260 + 18 * (at % 5)) * mm, (at / 5 % 8 - 3.5) * 22 * mm, (at / 40 - 3.5) * 22 * mm), more, "Aside", box, false, i);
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
  Kind kind_;
  G4LogicalVolume* scored_ = nullptr;
};

class RowPrimary : public G4VUserPrimaryGeneratorAction {
 public:
  explicit RowPrimary(Kind kind) : kind_(kind) {
    const char* const name = kind == kDiscs ? "e-" : std::getenv("ROW_P") != nullptr ? std::getenv("ROW_P") : "proton";
    gun_ = new G4ParticleGun(1);
    gun_->SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle(name));
    gun_->SetParticleMomentumDirection(G4ThreeVector(0, 0, 1));
    gun_->SetParticleEnergy(number("ROW_E", kind == kDiscs ? 3 : 150) * MeV);
    if (G4RunManager::Instance() != nullptr) { G4RunManager::Instance()->SetGun(gun_); }
  }
  ~RowPrimary() override { delete gun_; }
  void GeneratePrimaries(G4Event* event) override {
    const G4double x = 40 * (G4UniformRand() - 0.5), y = 40 * (G4UniformRand() - 0.5);
    if (kind_ == kDiscs) {
      const G4double c = 2 * G4UniformRand() - 1, f = twopi * G4UniformRand(), s = std::sqrt(1 - c * c);
      gun_->SetParticlePosition(G4ThreeVector(x, y, 70 * (G4UniformRand() - 0.5)));
      gun_->SetParticleMomentumDirection(G4ThreeVector(s * std::cos(f), s * std::sin(f), c));
    } else {
      gun_->SetParticlePosition(G4ThreeVector(x, 0.4 * y, -101 * mm));
    }
    gun_->GeneratePrimaryVertex(event);
  }

 private:
  Kind kind_;
  G4ParticleGun* gun_ = nullptr;
};

template <Kind kKind>
void setup(G4RunManager* rm) {
  rm->SetUserInitialization(new RowDetector(kKind));
  rm->SetUserAction(new RowPrimary(kKind));
  rm->SetCutValue(0.7 * mm);
}
[[maybe_unused]] const AutoRegister kRowAside("aside", setup<kAside>);
[[maybe_unused]] const AutoRegister kRowLayers("layers", setup<kLayers>);
[[maybe_unused]] const AutoRegister kRowDiscs("discs", setup<kDiscs>);

}  // namespace
}  // namespace g4gpu::scenes
