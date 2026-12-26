// A source on a wall, for Geant4 (g4_wall.cc) and for the port (scene_wall.cu): the dose test of docs/RISK.md V1271. "wall": the inner wall of a tube of bone in air, 5 mm thick; "cone": the
// side of the full cone of example B1, of bone in air. Every track begins exactly on the face and goes to any side with the same chance. WALL_P (e-) and WALL_E (3 MeV) say what it is.
#include <cmath>
#include <cstdlib>

constexpr double kTubeR = 20 * mm, kConeA = 20 * mm, kConeB = 40 * mm, kHalfZ = 30 * mm;

inline const char* wall_particle() { return std::getenv("WALL_P") != nullptr ? std::getenv("WALL_P") : "e-"; }
inline double wall_energy() { return (std::getenv("WALL_E") != nullptr ? std::atof(std::getenv("WALL_E")) : 3.) * MeV; }

class WallDetector : public G4VUserDetectorConstruction {
 public:
  explicit WallDetector(bool cone) : cone_(cone) {}
  G4VPhysicalVolume* Construct() override {
    auto* const nist = G4NistManager::Instance();
    auto* const world = new G4LogicalVolume(new G4Box("World", 200 * mm, 200 * mm, 200 * mm), nist->FindOrBuildMaterial("G4_AIR"), "World");
    auto* const top = new G4PVPlacement(nullptr, G4ThreeVector(), world, "World", nullptr, false, 0);
    G4VSolid* const s = cone_ ? static_cast<G4VSolid*>(new G4Cons("Wall", 0, kConeA, 0, kConeB, kHalfZ, 0, twopi)) : new G4Tubs("Wall", kTubeR, kTubeR + 5 * mm, kHalfZ, 0, twopi);
    scored_ = new G4LogicalVolume(s, nist->FindOrBuildMaterial("G4_BONE_COMPACT_ICRU"), "Wall");
    new G4PVPlacement(nullptr, G4ThreeVector(), scored_, "Wall", world, false, 0);
    return top;
  }
  void ConstructSDandField() override {
    auto* const det = new G4MultiFunctionalDetector("WallSD");
#ifdef WALL_GEANT4
    G4SDManager::GetSDMpointer()->AddNewDetector(det);
#endif
    det->RegisterPrimitive(new G4PSEnergyDeposit("edep"));
    SetSensitiveDetector(scored_, det);
  }

 private:
  bool cone_;
  G4LogicalVolume* scored_ = nullptr;
};

inline void wall_primary(bool cone, G4ParticleGun* gun) {
  const double z = 0.98 * kHalfZ * (2 * G4UniformRand() - 1), f = twopi * G4UniformRand();
  const double r = cone ? kConeA + (kConeB - kConeA) * (z + kHalfZ) / (2 * kHalfZ) : kTubeR;
  gun->SetParticlePosition(G4ThreeVector(r * std::cos(f), r * std::sin(f), z));
  const double c = 2 * G4UniformRand() - 1, g = twopi * G4UniformRand(), s = std::sqrt(1 - c * c);
  gun->SetParticleMomentumDirection(G4ThreeVector(s * std::cos(g), s * std::sin(g), c));
}
