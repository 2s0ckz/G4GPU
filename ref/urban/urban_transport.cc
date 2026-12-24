// The e+- Urban transport mean free path QBBC's transport uses: `G4VMscModel::
// GetTransportMeanFreePath` of the msc process's own first model, so the 43-node table of
// E^2 sigma and the spline between its nodes, not the parameterisation behind them.
//
// Why a program of its own and not a ref/dump module: the shared dumper has no lead, and lead is
// where table and parameterisation differ most (25% for e+ at 10.5 MeV, docs/RISK.md V80). And
// `G4EmCalculator`, its accessor, cannot be trusted across msc models (dump_electron_hi.cc).
//
// Every line on stdout that starts with "row," is data; run.bat keeps those.
#include "G4Box.hh"
#include "G4Electron.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4Positron.hh"
#include "G4ProcessManager.hh"
#include "G4ProductionCutsTable.hh"
#include "G4RunManagerFactory.hh"
#include "G4SystemOfUnits.hh"
#include "G4VMscModel.hh"
#include "G4VMultipleScattering.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "QBBC.hh"

#include <cmath>
#include <cstdio>
#include <string>

namespace {

const char* const kMaterials[] = {"G4_AIR", "G4_WATER", "G4_A-150_TISSUE", "G4_BONE_COMPACT_ICRU",
                                  "G4_POLYETHYLENE", "G4_Al", "G4_Pb"};

class Det : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* wl = new G4LogicalVolume(new G4Box("World", 1 * m, 1 * m, 1 * m),
                                   nist->FindOrBuildMaterial("G4_Galactic"), "World");
    int i = 0;
    for (const char* name : kMaterials) {
      auto* lv = new G4LogicalVolume(new G4Box(name, 1 * cm, 1 * cm, 1 * cm),
                                     nist->FindOrBuildMaterial(name), name);
      new G4PVPlacement(nullptr, G4ThreeVector(0, 0, (i - 3) * 10 * cm), lv, name, wl, false, i);
      ++i;
    }
    return new G4PVPlacement(nullptr, G4ThreeVector(), wl, "World", nullptr, false, 0);
  }
};

class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  void GeneratePrimaries(G4Event* ev) override {
    G4ParticleGun gun(G4Electron::Electron(), 1);
    gun.SetParticleEnergy(1 * MeV);
    gun.GeneratePrimaryVertex(ev);
  }
};

}  // namespace

int main() {
  auto* rm = G4RunManagerFactory::CreateRunManager(G4RunManagerType::Serial);
  rm->SetUserInitialization(new Det());
  rm->SetUserInitialization(new QBBC(0));
  rm->SetUserAction(new Gun());
  rm->Initialize();
  rm->BeamOn(1);

  const auto* couples = G4ProductionCutsTable::GetProductionCutsTable();
  const G4ParticleDefinition* parts[2] = {G4Electron::Electron(), G4Positron::Positron()};
  for (const G4ParticleDefinition* p : parts) {
    G4VMscModel* model = nullptr;
    const auto* list = p->GetProcessManager()->GetProcessList();
    for (std::size_t i = 0; i < list->size(); ++i) {
      auto* msc = dynamic_cast<G4VMultipleScattering*>((*list)[static_cast<int>(i)]);
      if (msc != nullptr) { model = msc->EmModel(0); }
    }
    if (model == nullptr || model->GetName() != "UrbanMsc") {
      std::printf("FATAL: %s has no UrbanMsc as its first msc model\n",
                  p->GetParticleName().c_str());
      return 1;
    }
    for (std::size_t c = 0; c < couples->GetTableSize(); ++c) {
      const auto* couple = couples->GetMaterialCutsCouple(static_cast<int>(c));
      if (couple->GetMaterial()->GetName() == "G4_Galactic") { continue; }
      model->SetCurrentCouple(couple);
      // 1 keV to 100 MeV. 40 a decade against the table's 7, so five or six fall inside each bin
      // and one in forty on a node.
      for (int k = 0; k <= 200; ++k) {
        const double e = 1e-3 * std::pow(10.0, k / 40.0);
        std::printf("row,%s,%s,%.17g,%.17g\n", couple->GetMaterial()->GetName().c_str(),
                    p->GetParticleName().c_str(), e,
                    model->GetTransportMeanFreePath(p, e * MeV) / mm);
      }
    }
  }
  delete rm;
  return 0;
}
