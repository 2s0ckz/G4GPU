// G4SPSRandomGenerator: the uniform numbers of G4GeneralParticleSource. A histogram can bias each of them; the primary gets the weight that puts it right.
#pragma once
#include <cmath>
#include <vector>
#include "g4/G4PhysicsFreeVector.hh"
#include "g4/G4Refusal.hh"
#include "g4/G4ThreeVector.hh"
#include "g4/Randomize.hh"
#include "g4/globals.hh"

namespace g4gpu::g4 {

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
  void SetXBias(const G4ThreeVector& p) { bias_[0].Add(p); }
  void SetYBias(const G4ThreeVector& p) { bias_[1].Add(p); }
  void SetZBias(const G4ThreeVector& p) { bias_[2].Add(p); }
  void SetThetaBias(const G4ThreeVector& p) { bias_[3].Add(p); }
  void SetPhiBias(const G4ThreeVector& p) { bias_[4].Add(p); }
  void SetEnergyBias(const G4ThreeVector& p) { bias_[5].Add(p); }
  void SetPosThetaBias(const G4ThreeVector& p) { bias_[6].Add(p); }
  void SetPosPhiBias(const G4ThreeVector& p) { bias_[7].Add(p); }
  /// The weight of the last primary stays where it was, also for the primaries after it: so in 11.1.1.
  void ReSetHist(const G4String& which) {
    static const char* const names[] = {"biasx", "biasy", "biasz", "biast", "biasp", "biase", "biaspt", "biaspp"};
    for (int i = 0; i < 8; ++i) {
      if (which == names[i]) {
        bias_[i] = Bias();
        return;
      }
    }
    G4cout << "Error, histtype not accepted " << G4endl;
  }
  G4double GenRandX() { return Draw(0); }
  G4double GenRandY() { return Draw(1); }
  G4double GenRandZ() { return Draw(2); }
  G4double GenRandTheta() { return Draw(3); }
  G4double GenRandPhi() { return Draw(4); }
  G4double GenRandEnergy() { return Draw(5); }
  G4double GenRandPosTheta() { return Draw(6); }
  G4double GenRandPosPhi() { return Draw(7); }
  void SetIntensityWeight(G4double w) { w_[8] = w; }
  /// Of the last draw of each kind.
  G4double GetBiasWeight() const { return w_[0] * w_[1] * w_[2] * w_[3] * w_[4] * w_[5] * w_[6] * w_[7] * w_[8]; }
  void SetVerbosity(G4int) {}

 private:
  /// A histogram over 0 to 1 from which a random number is drawn instead of evenly.
  struct Bias {
    void Add(const G4ThreeVector& p) {
      points.InsertValues(p.x(), p.y());
      on = true;
    }
    G4PhysicsFreeVector points, sum;
    G4bool on = false;
  };
  G4double Draw(int i) {
    Bias& b = bias_[i];
    if (!b.on) { return G4UniformRand(); }
    // Made once: a point given after the first event changes nothing, as in 11.1.1.
    if (b.sum.GetVectorLength() == 0) {
      const std::size_t n = b.points.GetVectorLength();
      if (n < 2) { g4gpu::g4::Refuse("a bias of /gps/hist with one point", "11.1.1 does not come back from it. A bin needs its lower edge: /gps/hist/point 0 0 before it."); }
      std::vector<G4double> up_to(n);
      for (std::size_t k = 0; k < n; ++k) { up_to[k] = k == 0 ? b.points(0) : b.points(k) + up_to[k - 1]; }
      G4double all = b.points(0);
      for (std::size_t k = 1; k < n; ++k) { all = all + b.points(k); }
      for (std::size_t k = 0; k < n; ++k) { b.sum.InsertValues(b.points.GetLowEdgeEnergy(k), up_to[k] / all); }
    }
    const G4double r = G4UniformRand();
    std::size_t lo = 0, at = b.sum.GetVectorLength() / 2, hi = b.sum.GetVectorLength() - 1;
    while (lo != hi - 1) {
      if (r > b.sum(at)) { lo = at; } else { hi = at; }
      at = lo + (hi - lo + 1) / 2;
    }
    w_[i] = b.sum(at) - b.sum(at - 1);
    w_[i] = (b.sum.GetLowEdgeEnergy(at) - b.sum.GetLowEdgeEnergy(at - 1)) / w_[i];
    return b.sum.GetEnergy(r);
  }
  Bias bias_[8];
  G4double w_[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
};
