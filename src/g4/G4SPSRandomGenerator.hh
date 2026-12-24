// G4SPSRandomGenerator: the uniform numbers of G4GeneralParticleSource. In Geant4 a histogram can bias each of them, and the primary gets the weight that puts it right.
// The primaries here carry no weight, so a bias is refused by its name.
#pragma once
#include <cmath>
#include "g4/G4Refusal.hh"
#include "g4/G4ThreeVector.hh"
#include "g4/Randomize.hh"
#include "g4/globals.hh"

namespace g4gpu::g4 {

inline constexpr const char* kNoWeights = "Its primaries have weights, and a primary here has none. Draw from the distribution itself: /gps/hist/type user, energy, arb, theta or phi.";

/// A loop that draws until a value fits. 11.1.1 stands still for ever if none does (/gps/ene/min above /gps/ene/max); here the program ends and says so.
class Draws {
 public:
  explicit Draws(const char* what) : what_(what) {}
  void operator()() {
    if (++n_ > 20'000'000) { Refuse(what_, "20,000,000 draws gave none that fits; Geant4 would go on for ever. Look at the limits and at the sizes."); }
  }

 private:
  const char* what_;
  long n_ = 0;
};

}  // namespace g4gpu::g4

class G4SPSRandomGenerator {
 public:
  void SetXBias(const G4ThreeVector&) { Bias("G4SPSRandomGenerator::SetXBias"); }
  void SetYBias(const G4ThreeVector&) { Bias("G4SPSRandomGenerator::SetYBias"); }
  void SetZBias(const G4ThreeVector&) { Bias("G4SPSRandomGenerator::SetZBias"); }
  void SetThetaBias(const G4ThreeVector&) { Bias("G4SPSRandomGenerator::SetThetaBias"); }
  void SetPhiBias(const G4ThreeVector&) { Bias("G4SPSRandomGenerator::SetPhiBias"); }
  void SetEnergyBias(const G4ThreeVector&) { Bias("G4SPSRandomGenerator::SetEnergyBias"); }
  void SetPosThetaBias(const G4ThreeVector&) { Bias("G4SPSRandomGenerator::SetPosThetaBias"); }
  void SetPosPhiBias(const G4ThreeVector&) { Bias("G4SPSRandomGenerator::SetPosPhiBias"); }
  G4double GenRandX() { return G4UniformRand(); }
  G4double GenRandY() { return G4UniformRand(); }
  G4double GenRandZ() { return G4UniformRand(); }
  G4double GenRandTheta() { return G4UniformRand(); }
  G4double GenRandPhi() { return G4UniformRand(); }
  G4double GenRandEnergy() { return G4UniformRand(); }
  G4double GenRandPosTheta() { return G4UniformRand(); }
  G4double GenRandPosPhi() { return G4UniformRand(); }
  G4double GetBiasWeight() const { return 1; }
  void SetVerbosity(G4int) {}

 private:
  [[noreturn]] static void Bias(const char* what) { g4gpu::g4::Refuse(what, g4gpu::g4::kNoWeights); }
};
