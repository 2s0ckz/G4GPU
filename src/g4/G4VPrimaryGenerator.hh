// What G4ParticleGun, G4SingleParticleSource and G4GeneralParticleSource have in common.
#pragma once
class G4Event;

class G4VPrimaryGenerator {
 public:
  virtual ~G4VPrimaryGenerator() = default;
  virtual void GeneratePrimaryVertex(G4Event* event) = 0;
};
