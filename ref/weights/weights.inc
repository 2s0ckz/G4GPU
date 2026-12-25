// Dose and error of a source with weights: a program that Geant4 and this port compile alike (g4_weights.cc and tests/test_weighted_dose.cu; docs/RISK.md V1202).
//
// Photons of 0.05 to 10 MeV with a spectrum of E^-2.7 on a box of water, once drawn from the spectrum and once evenly in the logarithm of the energy with weights.
// The dose is the same; its error, and the energy without weights that a stepping action adds up, are not.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace weighted {
class Detector : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* water = G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER");
    auto* air = G4NistManager::Instance()->FindOrBuildMaterial("G4_AIR");
    auto* world = new G4LogicalVolume(new G4Box("World", 30 * cm, 30 * cm, 30 * cm), air, "World");
    auto* wp = new G4PVPlacement(nullptr, G4ThreeVector(), world, "World", nullptr, false, 0);
    auto* box = new G4LogicalVolume(new G4Box("Box", 10 * cm, 10 * cm, 10 * cm), water, "Box");
    new G4PVPlacement(nullptr, G4ThreeVector(), box, "Box", world, false, 0);
    return wp;
  }
  void ConstructSDandField() override {
    auto* d = new G4MultiFunctionalDetector("det");
    G4SDManager::GetSDMpointer()->AddNewDetector(d);
    d->RegisterPrimitive(scorer = new G4PSDoseDeposit("dose"));
    SetSensitiveDetector("Box", d);
  }
  G4PSDoseDeposit* scorer = nullptr;
};
class Source : public G4VUserPrimaryGeneratorAction {
 public:
  void GeneratePrimaries(G4Event* e) override { gps_.GeneratePrimaryVertex(e); }

 private:
  G4GeneralParticleSource gps_;
};
struct Sums {
  double dose = 0, dose_sq = 0, plain = 0, plain_sq = 0, event = 0;
};
inline Sums& sums() { static Sums s; return s; }
class Step : public G4UserSteppingAction {
 public:
  void UserSteppingAction(const G4Step* s) override {
    if (s->GetPreStepPoint()->GetTouchableHandle()->GetVolume()->GetName() == "Box") { sums().event += s->GetTotalEnergyDeposit(); }
  }
};
inline const char* const* commands(bool biased) {
  static const char* const direct[] = {"/gps/particle gamma", "/gps/position 0 0 -20 cm", "/gps/direction 0 0 1", "/gps/ene/type Pow", "/gps/ene/min 50 keV", "/gps/ene/max 10 MeV", "/gps/ene/alpha -2.7", nullptr};
  static const char* const with_weights[] = {"/gps/source/clear", "/gps/source/add 1", "/gps/particle gamma", "/gps/position 0 0 -20 cm", "/gps/direction 0 0 1", "/gps/ene/type Pow", "/gps/ene/min 50 keV", "/gps/ene/max 10 MeV",
                                             "/gps/ene/alpha -2.7", "/gps/ene/biasAlpha -1", nullptr};
  return biased ? with_weights : direct;
}
/// mean and error an event
inline void print(const char* what, double n, double sum, double sq) {
  const double mean = sum / n;
  std::printf("%s %.10g %.4g\n", what, mean, std::sqrt((sq / n - mean * mean) / (n - 1)));
}
}  // namespace weighted
