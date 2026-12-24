// P64: is the spread of a dose over seeds the error a single run states? Through the engine.
//
// The gun is fixed: it draws nothing, so the only randomness is the device's. Twenty seeds of
// 100,000 events each must scatter by what one run's own per-event variance says. Until P64 the
// seeds 1..20 ran the same showers in twenty orders and the scatter was zero (docs/RISK.md V363,
// V1122); a user who averaged them believed in an error 4.5 times too small.
//
//   test_seed_spread [events] [seeds]
//
// Built against the engine of before P64 it fails on the first check; the numbers are in V1122.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "g4/G4NistManager.hh"
#include "g4/G4RunManager.hh"
#include "g4/G4SDManager.hh"
#include "g4/G4Solids.hh"
#include "g4/G4UserActions.hh"

using namespace g4gpu;

namespace {

int g_fails = 0;
void Check(bool ok, const char* what) {
  std::printf("  %-5s %s\n", ok ? "ok:" : "FAIL:", what);
  if (!ok) { ++g_fails; }
}

class Slab : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* world_l = new G4LogicalVolume(new G4Box("World", 200, 200, 200),
                                        nist->FindOrBuildMaterial("G4_AIR"), "World");
    auto* world = new G4PVPlacement(nullptr, G4ThreeVector(), world_l, "World", nullptr, false, 0);
    slab_ = new G4LogicalVolume(new G4Box("Slab", 100, 100, 50),
                                nist->FindOrBuildMaterial("G4_WATER"), "Slab");
    new G4PVPlacement(nullptr, G4ThreeVector(), slab_, "Slab", world_l, false, 0);
    return world;
  }
  void ConstructSDandField() override {
    auto* det = new G4MultiFunctionalDetector("SlabSD");
    det->RegisterPrimitive(new G4PSEnergyDeposit("edep"));
    SetSensitiveDetector(slab_, det);
  }

 private:
  G4LogicalVolume* slab_ = nullptr;
};

class FixedGun : public G4VUserPrimaryGeneratorAction {
 public:
  FixedGun() {
    gun_ = new G4ParticleGun(1);
    gun_->SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle("gamma"));
    gun_->SetParticleMomentumDirection(G4ThreeVector(0, 0, 1));
    gun_->SetParticleEnergy(6.0 * MeV);
    gun_->SetParticlePosition(G4ThreeVector(0, 0, -150));
    if (G4RunManager::Instance() != nullptr) { G4RunManager::Instance()->SetGun(gun_); }
  }
  ~FixedGun() override { delete gun_; }
  void GeneratePrimaries(G4Event* e) override { gun_->GeneratePrimaryVertex(e); }

 private:
  G4ParticleGun* gun_ = nullptr;
};

}  // namespace

int main(int argc, char** argv) {
  const int n = (argc > 1) ? std::atoi(argv[1]) : 100000;
  const int seeds = (argc > 2) ? std::atoi(argv[2]) : 20;
  std::printf("== the spread over seeds is the error of one run ==\n\n");

  auto* rm = new G4RunManager;
  rm->SetUserInitialization(new Slab);
  rm->SetUserAction(new FixedGun);
  rm->Initialize();
  const auto& ps = G4SDManager::GetSDMpointer()->Scorers();

  std::vector<double> mean, var;  // of the deposit per event
  for (int s = 1; s <= seeds; ++s) {
    rm->SetRandomSeed(static_cast<unsigned int>(s));  // and the stream back to its start
    rm->BeamOn(n);
    const double m = ps[0]->total / n;
    mean.push_back(m);
    var.push_back((ps[0]->total_sq / n - m * m) / (n - 1));
    std::printf("  seed %2d: %.9f +- %.6f MeV per event\n", s, m, std::sqrt(var.back()));
  }
  // The position has moved on, so the same seed's next run is new showers - the second BeamOn.
  rm->SetRandomSeed(1u);
  rm->BeamOn(n);
  const double again = ps[0]->total / n;
  rm->BeamOn(n);
  const double second = ps[0]->total / n;

  double m = 0, v = 0;
  for (int i = 0; i < seeds; ++i) { m += mean[i] / seeds; v += var[i] / seeds; }
  double chi2 = 0;
  for (double x : mean) { chi2 += (x - m) * (x - m) / v; }
  const double dof = seeds - 1;
  // Wilson-Hilferty: chi2/dof to the third is normal to well inside what is asked here.
  const double z = (std::cbrt(chi2 / dof) - (1 - 2 / (9 * dof))) / std::sqrt(2 / (9 * dof));
  std::printf("\n  mean %.9f, one run's error %.6f, the scatter's %.6f: chi2 %.2f on %.0f (%+.2f"
              " sigma)\n", m, std::sqrt(v), std::sqrt(chi2 * v / dof), chi2, dof, z);
  Check(std::fabs(z) < 4, "the scatter over seeds is the error of one run");
  // To the rounding of a sum taken in another order, not to the bit.
  Check(std::fabs(again - mean[0]) < 1e-9 * mean[0], "seed 1 again is the same run");
  const double d = (second - again) / std::sqrt(2 * v);
  std::printf("  the second BeamOn differs from the first by %+.2f sigma\n", d);
  Check(std::fabs(second - again) > 1e-6 * again && std::fabs(d) < 4,
        "a second BeamOn is new showers of the same beam");

  std::printf("\n%s (%d failures)\n", g_fails ? "FAILED" : "ALL PASS", g_fails);
  return g_fails ? 1 : 0;
}
