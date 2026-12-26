// The scenes "wall" and "cone" of wall.inc for g4dose, to be named on its nvcc line beside src/scenes/scene_b1.cu (docs/RISK.md V1271).
#include "scenes/scene_registry.hh"

namespace g4gpu::scenes {
namespace {
#include "wall.inc"

template <bool kCone>
class WallPrimary : public G4VUserPrimaryGeneratorAction {
 public:
  WallPrimary() {
    gun_ = new G4ParticleGun(1);
    gun_->SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle(wall_particle()));
    gun_->SetParticleEnergy(wall_energy());
    if (G4RunManager::Instance() != nullptr) { G4RunManager::Instance()->SetGun(gun_); }
  }
  ~WallPrimary() override { delete gun_; }
  void GeneratePrimaries(G4Event* event) override {
    wall_primary(kCone, gun_);
    gun_->GeneratePrimaryVertex(event);
  }

 private:
  G4ParticleGun* gun_ = nullptr;
};

template <bool kCone>
void setup(G4RunManager* rm) {
  rm->SetUserInitialization(new WallDetector(kCone));
  rm->SetUserAction(new WallPrimary<kCone>);
  rm->SetCutValue(0.7 * mm);
}
[[maybe_unused]] const AutoRegister kWall("wall", setup<false>);
[[maybe_unused]] const AutoRegister kCone("cone", setup<true>);
}  // namespace
}  // namespace g4gpu::scenes
