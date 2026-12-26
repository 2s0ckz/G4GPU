// dE/dx, range, inverse range and the muon's two radiative rates as the running QBBC reads them (P52, docs/RISK.md
// V1057): through GetDEDX, GetRange, GetKineticEnergy and GetLambda of the process, between the nodes and on them.
// With "repair" as second argument the tables are those of 11.1.2 (repair2531.hh).
// With "fine" they have 50 points per decade besides (V1245), the port's default.
// With "cut50" the production cuts are 50 mm, so that the cut for the pairs is above 4 electron masses. Below it no pair is
// a continuous loss, and with cuts of 0.7 mm the radiative losses are 1e-9 of dE/dx: nothing would show their absence.
// With "share": the unrestricted losses by ionisation, bremsstrahlung and pair production of the six hadrons whose last
// two the port left out until V1072.
// With "fine_lambda": the rate of delta rays of muons, hadrons and ions with /process/em/binsPerDecade 50 (V1245), in the form of "lambda".
// With "ions" and "ions_fine": dE/dx, range and squared effective charge of eleven nuclides as ref/dump/dump_ions.cc writes them, with 7 and with 50 points
// per decade (V1245). The first is ion_tables.csv again, for water, bone, air and A-150, and shows that the second differs by the points alone.
// With "lambda": the cross section per mm of every tabulated discrete EM process of a charged particle, GetLambda,
// between the nodes (V1061), and in the same columns dE/dx, range, the energy at half the range and the transport mean
// free path of e- and e+ (V1062).
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "G4Box.hh"
#include "G4EmCalculator.hh"
#include "G4EmCorrections.hh"
#include "G4EmParameters.hh"
#include "G4GenericIon.hh"
#include "G4IonTable.hh"
#include "G4LogicalVolume.hh"
#include "G4LossTableManager.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ProductionCutsTable.hh"
#include "G4RunManager.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPhysicsList.hh"
#include "G4VEmProcess.hh"
#include "G4VMscModel.hh"
#include "G4VMultipleScattering.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "repair2531.hh"

namespace {
const char* const kNames[] = {"G4_WATER", "G4_BONE_COMPACT_ICRU", "G4_AIR"};
bool g_ions = false;
class Block : public G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* w = new G4LogicalVolume(new G4Box("w", 1000, 1000, 1000), nist->FindOrBuildMaterial("G4_AIR"), "w");
    nist->FindOrBuildMaterial("G4_Pb");  // for "share"
    auto* top = new G4PVPlacement(nullptr, G4ThreeVector(), w, "w", nullptr, false, 0);
    for (int i = 0; i < 2; ++i) {
      auto* l = new G4LogicalVolume(new G4Box(kNames[i], 50, 50, 50), nist->FindOrBuildMaterial(kNames[i]), kNames[i]);
      new G4PVPlacement(nullptr, G4ThreeVector(0, 0, -300 + 150 * i), l, kNames[i], w, false, i);
    }
    if (g_ions) {  // a fourth volume for these two files alone: a material more would be a table more in the others
      auto* l = new G4LogicalVolume(new G4Box("a150", 50, 50, 50), nist->FindOrBuildMaterial("G4_A-150_TISSUE"), "a150");
      new G4PVPlacement(nullptr, G4ThreeVector(0, 0, 0), l, "a150", w, false, 2);
    }
    return top;
  }
};
class Gun : public G4VUserPrimaryGeneratorAction {
  void GeneratePrimaries(G4Event* e) override {
    G4ParticleGun g(G4ParticleTable::GetParticleTable()->FindParticle("e-"), 1);
    g.SetParticleEnergy(1);
    g.SetParticlePosition(G4ThreeVector(0, 0, -900));
    g.GeneratePrimaryVertex(e);
  }
};
}  // namespace

int main(int argc, char** argv) {
  const bool ions_fine = argc > 2 && std::string(argv[2]) == "ions_fine";
  g_ions = ions_fine || (argc > 2 && std::string(argv[2]) == "ions");
  G4RunManager run;
  run.SetUserInitialization(new Block);
  auto* list = make_qbbc(argc > 2 && (std::string(argv[2]) == "repair" || std::string(argv[2]) == "fine" || ions_fine), argc > 2 && (std::string(argv[2]) == "fine" || ions_fine));
  if (argc > 2 && std::string(argv[2]) == "cut50") { list->SetDefaultCutValue(50); }
  run.SetUserInitialization(list);
  run.SetUserAction(new Gun);
  const bool fine_lambda = argc > 2 && std::string(argv[2]) == "fine_lambda";
  if (fine_lambda) { G4EmParameters::Instance()->SetNumberOfBinsPerDecade(50); }
  run.Initialize();
  run.BeamOn(1);
  std::FILE* f = argc > 1 ? std::fopen(argv[1], "w") : nullptr;
  if (f == nullptr) { return 1; }
  if (g_ions) {  // ref/dump/dump_ions.cc's nuclides, energies and columns
    struct { int z, a; const char* name; } const nuclides[] = {{3, 7, "Li7"}, {6, 12, "C12"}, {7, 14, "N14"}, {8, 16, "O16"}, {8, 18, "O18"}, {12, 24, "Mg24"},
        {15, 31, "P31"}, {16, 32, "S32"}, {20, 40, "Ca40"}, {26, 56, "Fe56"}, {82, 208, "Pb208"}};
    G4EmCalculator calc;
    const G4ParticleDefinition* generic = G4GenericIon::GenericIon();
    std::fprintf(f, "material,ion,Z,A,mass_MeV,charge,energy_MeV,dedx_MeV_per_mm,range_mm,q2_eff,mass_ratio\n");
    std::fprintf(f, "#,G4GenericIon,0,0,%.17g,%.17g,0,0,0,0,1\n", generic->GetPDGMass(), generic->GetPDGCharge());
    for (const char* mn : {"G4_AIR", "G4_WATER", "G4_A-150_TISSUE", "G4_BONE_COMPACT_ICRU"}) {
      const auto* m = G4NistManager::Instance()->FindOrBuildMaterial(mn);
      for (const auto& n : nuclides) {
        const G4ParticleDefinition* ion = G4ParticleTable::GetParticleTable()->GetIonTable()->GetIon(n.z, n.a, 0.0);
        for (int i = 0; i <= 60; ++i) {
          const double e = 0.01 * std::pow(10.0, i / 12.0);
          const double dedx = calc.GetDEDX(e, ion, m), range = calc.GetRange(e, ion, m);
          const double q2 = G4LossTableManager::Instance()->EmCorrections()->EffectiveChargeSquareRatio(ion, m, e);
          std::fprintf(f, "%s,%s,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n", mn, n.name, n.z, n.a, ion->GetPDGMass(), ion->GetPDGCharge(), e, dedx, range, q2,
                       generic->GetPDGMass() / ion->GetPDGMass());
        }
      }
    }
    std::fclose(f);
    return 0;
  }
  if (argc > 2 && std::string(argv[2]) == "share") {
    G4EmCalculator calc;
    std::fprintf(f, "particle,material,energy,hIoni,hBrems,hPairProd\n");
    for (const char* pn : {"pi+", "pi-", "kaon+", "kaon-", "proton", "anti_proton"}) {
      for (const char* mn : {kNames[0], kNames[1], kNames[2], "G4_Pb"}) {
        for (double e : {3e3, 1e4, 3e4, 1e5, 1e6, 1e7}) {
          std::fprintf(f, "%s,%s,%.17g", pn, mn, e);
          for (const char* process : {"hIoni", "hBrems", "hPairProd"}) {
            const auto* p = G4ParticleTable::GetParticleTable()->FindParticle(pn);
            std::fprintf(f, ",%.17g", calc.ComputeDEDX(e, p, process, G4NistManager::Instance()->FindMaterial(mn), e));
          }
          std::fprintf(f, "\n");
        }
      }
    }
    std::fclose(f);
    return 0;
  }
  if (argc > 2 && std::string(argv[2]) == "passes") {  // the energies where the radiation passes a share of the loss, by bisection
    G4EmCalculator calc;
    std::fprintf(f, "particle,material,passes_0.1%%,passes_1%%,passes_10%%,share_3GeV,share_10GeV,share_100GeV,share_1TeV\n");
    for (const char* pn : {"pi+", "pi-", "kaon+", "kaon-", "proton", "anti_proton"}) {
      for (const char* mn : {"G4_WATER", "G4_POLYETHYLENE", "G4_AIR", "G4_BONE_COMPACT_ICRU", "G4_Al", "G4_Fe", "G4_Cu", "G4_W", "G4_Pb"}) {
        const auto* p = G4ParticleTable::GetParticleTable()->FindParticle(pn);
        const auto* m = G4NistManager::Instance()->FindOrBuildMaterial(mn);
        const auto share = [&](double e) {
          const double i = calc.ComputeDEDX(e, p, "hIoni", m, e), b = calc.ComputeDEDX(e, p, "hBrems", m, e),
                       q = calc.ComputeDEDX(e, p, "hPairProd", m, e);
          return (b + q) / (i + b + q);
        };
        std::fprintf(f, "%s,%s", pn, mn);
        for (double s : {1e-3, 1e-2, 1e-1}) {
          double lo = 1e3, hi = 1e8;
          while (hi / lo > 1.0005) { const double e = std::sqrt(lo * hi); (share(e) < s ? lo : hi) = e; }
          std::fprintf(f, ",%.4g", std::sqrt(lo * hi));
        }
        for (double e : {3e3, 1e4, 1e5, 1e6}) { std::fprintf(f, ",%.4g", share(e)); }
        std::fprintf(f, "\n");
      }
    }
    std::fclose(f);
    return 0;
  }
  if (fine_lambda || (argc > 2 && std::string(argv[2]) == "lambda")) {
    std::fprintf(f, "process,particle,material,energy,lambda\n");
    const auto* couples = G4ProductionCutsTable::GetProductionCutsTable();
    for (const char* pn : {"e-", "e+", "mu-", "mu+", "pi-", "pi+", "kaon-", "kaon+", "anti_proton", "proton", "alpha", "GenericIon"}) {
      if (fine_lambda ? pn[0] == 'e' : std::string(pn) == "alpha" || pn[0] == 'G') { continue; }
      const G4ProcessVector* pv = G4ParticleTable::GetParticleTable()->FindParticle(pn)->GetProcessManager()->GetProcessList();
      for (std::size_t i = 0; i < pv->size() && pn[0] == 'e'; ++i) {
        auto* msc = dynamic_cast<G4VMultipleScattering*>((*pv)[static_cast<G4int>(i)]);
        if (msc == nullptr) { continue; }
        const auto* p = G4ParticleTable::GetParticleTable()->FindParticle(pn);
        auto* loss = G4LossTableManager::Instance()->GetEnergyLossProcess(p);
        for (const char* what : {"dedx", "range", "energy_at_half_range", "msc_mean_free_path"}) {
          for (std::size_t k = 0; k < couples->GetTableSize(); ++k) {
            const auto* c = couples->GetMaterialCutsCouple(static_cast<G4int>(k));
            for (int j = 0; j <= 176; ++j) {
              const double e = 1.03e-3 * std::pow(10.0, j / 16.0);
              double x = what[0] == 'd' ? loss->GetDEDX(e, c) : loss->GetRange(e, c);
              if (what[0] == 'e') { x = loss->GetKineticEnergy(0.5 * x, c); }
              if (what[0] == 'm') {
                G4VMscModel* model = msc->EmModel(e > 100 ? 1 : 0);
                model->SetCurrentCouple(c);
                x = model->GetTransportMeanFreePath(p, e);
              }
              std::fprintf(f, "%s,%s,%s,%.17g,%.17g\n", what, pn, c->GetMaterial()->GetName().c_str(), e, x);
            }
          }
        }
      }
      for (std::size_t i = 0; i < pv->size(); ++i) {
        auto* em = dynamic_cast<G4VEmProcess*>((*pv)[static_cast<G4int>(i)]);
        auto* loss = dynamic_cast<G4VEnergyLossProcess*>((*pv)[static_cast<G4int>(i)]);
        if ((em == nullptr || em->LambdaTable() == nullptr) && (loss == nullptr || loss->LambdaTable() == nullptr)) { continue; }
        if (fine_lambda && (loss == nullptr || !loss->IsIonisationProcess())) { continue; }
        for (std::size_t k = 0; k < couples->GetTableSize(); ++k) {
          const auto* c = couples->GetMaterialCutsCouple(static_cast<G4int>(k));
          for (int j = 0; j <= 176; ++j) {
            const double e = 1.03e-3 * std::pow(10.0, j / 16.0);
            const double x = em != nullptr ? em->GetLambda(e, c, G4Log(e)) : loss->GetLambda(e, c);
            std::fprintf(f, "%s,%s,%s,%.17g,%.17g\n", (*pv)[static_cast<G4int>(i)]->GetProcessName().c_str(), pn,
                         c->GetMaterial()->GetName().c_str(), e, x);
          }
        }
      }
    }
    std::fclose(f);
    return 0;
  }
  std::fprintf(f, "particle,material,energy,dedx,range,energy_at_0.9_range,energy_at_0.5_range,brems,pair\n");
  const auto* pct = G4ProductionCutsTable::GetProductionCutsTable();
  for (std::size_t i = 0; i < pct->GetTableSize(); ++i) {
    const auto* k = pct->GetMaterialCutsCouple(static_cast<G4int>(i));
    const auto energy = [&](int j) { return (*pct->GetEnergyCutsVector(j))[i]; };
    std::fprintf(f, "cuts,%s,%.17g,%.17g,%.17g\n", k->GetMaterial()->GetName().c_str(), energy(0), energy(1), energy(2));
  }
  for (const char* pn : {"mu-", "mu+", "pi-", "pi+", "kaon-", "kaon+", "anti_proton", "proton", "sigma-", "sigma+", "xi-",
                         "omega-", "anti_deuteron", "anti_alpha", "deuteron", "alpha"}) {
    auto* p = G4ParticleTable::GetParticleTable()->FindParticle(pn);
    auto* loss = G4LossTableManager::Instance()->GetEnergyLossProcess(p);
    G4VEnergyLossProcess *brems = nullptr, *pair = nullptr;
    const G4ProcessVector* pv = p->GetProcessManager()->GetProcessList();
    for (std::size_t i = 0; i < pv->size(); ++i) {
      auto* l = dynamic_cast<G4VEnergyLossProcess*>((*pv)[static_cast<G4int>(i)]);
      if (l == nullptr) { continue; }
      const std::string name = l->GetProcessName();
      if (name == "muBrems" || name == "hBrems") { brems = l; }
      if (name == "muPairProd" || name == "hPairProd") { pair = l; }
    }
    for (const char* mn : kNames) {
      const G4MaterialCutsCouple* c = nullptr;
      for (std::size_t i = 0; i < pct->GetTableSize(); ++i) {
        const auto* k = pct->GetMaterialCutsCouple(static_cast<G4int>(i));
        if (k->GetMaterial()->GetName() == mn) { c = k; }
      }
      for (int k = 0; k <= 176; ++k) {  // 16 a decade: on no node but the first
        const double e = 1e-3 * std::pow(10.0, k / 16.0);
        const double r = loss->GetRange(e, c);
        std::fprintf(f, "%s,%s,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n", pn, mn, e, loss->GetDEDX(e, c), r,
                     loss->GetKineticEnergy(0.9 * r, c), loss->GetKineticEnergy(0.5 * r, c),
                     brems != nullptr ? brems->GetLambda(e, c) : 0, pair != nullptr ? pair->GetLambda(e, c) : 0);
      }
    }
  }
  std::fclose(f);
  return 0;
}
