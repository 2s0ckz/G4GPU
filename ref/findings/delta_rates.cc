// No. 29 of docs/G4_FINDINGS.md: the table of the delta rays' rate has 7 points per decade and too few of them come off just above the threshold. Seconds.
//   delta_rates [points per decade]
// The alpha in 11.5.0: G4EmCalculator there multiplies the table with the square of the charge once more; tracked alphas make as many delta rays as in 11.1.1.
// Per beam in water, QBBC with its default cuts: the delta rays it makes until it stops, from G4EmCalculator's table and from the same model asked directly; the energy they would have taken and
// that is therefore not lost; and how much deeper the particle stops for it, on the mean.
#include <cstdio>
#include <cstdlib>
#include "G4Box.hh"
#include "G4EmCalculator.hh"
#include "G4EmParameters.hh"
#include "G4Event.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4ProductionCutsTable.hh"
#include "G4RunManagerFactory.hh"
#include "G4SystemOfUnits.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4Version.hh"
#include "QBBC.hh"

namespace {
class Detector : public G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* const l = new G4LogicalVolume(new G4Box("w", 1 * m, 1 * m, 1 * m), G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER"), "w");
    return new G4PVPlacement(nullptr, G4ThreeVector(), l, "w", nullptr, false, 0);
  }
};
class Gun : public G4VUserPrimaryGeneratorAction {
  void GeneratePrimaries(G4Event* e) override {
    G4ParticleGun g(G4ParticleTable::GetParticleTable()->FindParticle("e-"), 1);
    g.SetParticleEnergy(1 * keV);
    g.GeneratePrimaryVertex(e);
  }
};
}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  auto* const run = G4RunManagerFactory::CreateRunManager(G4RunManagerType::SerialOnly);
  run->SetUserInitialization(new Detector);
  run->SetUserInitialization(new QBBC(0));
  run->SetUserAction(new Gun);
  if (argc > 1) { G4EmParameters::Instance()->SetNumberOfBinsPerDecade(std::atoi(argv[1])); }
  run->Initialize();
  run->BeamOn(1);
  const auto* const water = G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER");
  const double cut = (*G4ProductionCutsTable::GetProductionCutsTable()->GetEnergyCutsVector(1))[0];
  auto& calc = *new G4EmCalculator;  // not deleted: it must not outlive the run manager
  std::printf("DELTA %s, %d points per decade, cut %.4f MeV\n", G4Version.c_str(), G4EmParameters::Instance()->NumberOfBinsPerDecade(), cut);
  const struct { const char *particle, *process; double energies[4]; } beams[] = {{"proton", "hIoni", {100, 150, 200, 230}}, {"alpha", "ionIoni", {500, 600, 880, 1000}}, {"mu-", "muIoni", {20, 50, 100, 200}}};
  for (const auto& b : beams) {
    const auto* const p = G4ParticleTable::GetParticleTable()->FindParticle(b.particle);
    double made = 0, right = 0, kept = 0, deeper = 0, before = 1;
    int next = 0;
    for (double e = 1.01; next < 4; e *= 1.01) {
      const double x = calc.GetCrossSectionPerVolume(e, p, b.process, water), y = calc.ComputeCrossSectionPerVolume(e, p, b.process, water, cut);
      const double all = calc.ComputeElectronicDEDX(e, p, water, 1 * TeV), below = calc.ComputeElectronicDEDX(e, p, water, cut);
      const double way = (e - before) / all, taken = y > 0 && all > below ? (all - below) / y : 0;  // the mean energy of a delta ray
      made += x * way;
      right += y * way;
      kept += (y - x) * taken * way;
      deeper += (y - x) * taken * way / all;
      before = e;
      if (e >= b.energies[next]) {
        std::printf("DELTA %-7s %5.0f MeV: rate %.5f per mm for %.5f; on the whole way %.3f delta rays for %.3f (%+.1f%%), %.1f keV not lost, %.3f mm deeper\n", b.particle, b.energies[next], x * mm, y * mm, made, right,
                    right > 0 ? 100 * (made / right - 1) : 0., kept / keV, deeper / mm);
        ++next;
      }
    }
  }
  delete run;
  return 0;
}
