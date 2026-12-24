// What G4NeutronGeneralProcess of 11.1.1 reads with its lower limit put to 1e-10 eV, and what the three separate processes read, which Geant4 has
// had again by default since 11.4 (docs/RISK.md V977): the reference of the engine's repaired neutrons.
//
//   neutron_repaired <directory>            the general process, repaired: neutron_repaired_tables.csv   material,table,index,energy,value
//   neutron_repaired <directory> separate   hadElastic, neutronInelastic and nCapture as processes of their own: neutron_separate_xs.csv
//                                           material,energy,elastic,inelastic,capture per mm, between the nodes of the tables
//
// Both write neutron_repaired_mats.csv: material,Z,atoms per mm3. tests/test_neutrons_repaired.cu reads all three. MeV and mm.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "G4Box.hh"
#include "G4CrossSectionDataStore.hh"
#include "G4DynamicParticle.hh"
#include "G4HadronicParameters.hh"
#include "G4HadronicProcess.hh"
#include "G4LogicalVolume.hh"
#include "G4Material.hh"
#include "G4Neutron.hh"
#include "G4NeutronGeneralProcess.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4PhysListUtil.hh"
#include "G4RunManager.hh"
#include "G4SystemOfUnits.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "QBBC.hh"

namespace {
const char* const kNames[] = {"G4_WATER", "G4_BONE_COMPACT_ICRU", "G4_AIR", "G4_POLYETHYLENE", "G4_Al", "G4_Fe", "G4_I", "G4_W", "G4_Pb", "G4_U"};
class Blocks : public G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* w = new G4LogicalVolume(new G4Box("w", 2000, 2000, 2000), nist->FindOrBuildMaterial("G4_AIR"), "w");
    auto* top = new G4PVPlacement(nullptr, G4ThreeVector(), w, "w", nullptr, false, 0);
    int i = 0;
    for (const char* n : kNames) {
      auto* l = new G4LogicalVolume(new G4Box(n, 50, 50, 50), nist->FindOrBuildMaterial(n), n);
      new G4PVPlacement(nullptr, G4ThreeVector(0, 0, -1500 + 150 * i), l, n, w, false, i);
      ++i;
    }
    return top;
  }
};
class Gun : public G4VUserPrimaryGeneratorAction {
  void GeneratePrimaries(G4Event* e) override {
    G4ParticleGun g(G4Neutron::Neutron(), 1);
    g.SetParticleEnergy(1);
    g.SetParticlePosition(G4ThreeVector(0, 0, -1900));
    g.GeneratePrimaryVertex(e);
  }
};
class Physics : public QBBC {
 public:
  explicit Physics(bool separate) : QBBC(0), fSeparate(separate) {
    // G4HadronInelasticQBBC's constructor has just switched the general process on; the parameters are locked from initialisation on.
    if (fSeparate) { G4HadronicParameters::Instance()->SetEnableNeutronGeneralProcess(false); }
  }
  void ConstructProcess() override {
    QBBC::ConstructProcess();
    if (fSeparate) { return; }
    auto* p = dynamic_cast<G4NeutronGeneralProcess*>(G4PhysListUtil::FindNeutronGeneralProcess());
    if (p == nullptr) { G4Exception("Physics", "NREP001", FatalException, "no general neutron process"); }
    p->SetMinEnergyLimit(1e-10 * eV);  // before the tables are built; G4NeutronCaptureXS's own last point
  }

 private:
  bool fSeparate;
};
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) { return 2; }
  const std::string dir = std::string(argv[1]) + "/";
  const bool separate = argc > 2 && std::string(argv[2]) == "separate";
  G4RunManager run;
  run.SetUserInitialization(new Blocks);
  run.SetUserInitialization(new Physics(separate));
  run.SetUserAction(new Gun);
  run.Initialize();
  run.BeamOn(1);
  const G4ParticleDefinition* neutron = G4Neutron::Neutron();
  auto* nist = G4NistManager::Instance();

  std::FILE* fm = std::fopen((dir + "neutron_repaired_mats.csv").c_str(), "w");
  if (fm == nullptr) { return 1; }
  std::fprintf(fm, "material,Z,atoms_per_mm3\n");
  for (const char* n : kNames) {
    const G4Material* m = nist->FindOrBuildMaterial(n);
    for (std::size_t j = 0; j < m->GetNumberOfElements(); ++j) {
      std::fprintf(fm, "%s,%d,%.17g\n", n, m->GetElement(static_cast<G4int>(j))->GetZasInt(), m->GetVecNbOfAtomsPerVolume()[j] * mm3);
    }
  }
  std::fclose(fm);

  if (separate) {
    // not FindNeutronGeneralProcess, which makes one if there is none
    auto* el = G4PhysListUtil::FindElasticProcess(neutron);
    auto* in = G4PhysListUtil::FindInelasticProcess(neutron);
    auto* cap = G4PhysListUtil::FindCaptureProcess(neutron);
    if (el == nullptr || in == nullptr || cap == nullptr || G4PhysListUtil::FindProcess(neutron, fNeutronGeneral) != nullptr) { return 3; }
    std::FILE* f = std::fopen((dir + "neutron_separate_xs.csv").c_str(), "w");
    std::fprintf(f, "material,energy,elastic,inelastic,capture\n");
    for (const char* n : kNames) {
      const G4Material* m = nist->FindOrBuildMaterial(n);
      for (int i = 0; i <= 24 * 137; ++i) {  // 137 a decade meets the tables' 97.5 and 10.4 at another place each time
        const double e = std::fmin(1e8, 1e-16 * std::pow(10.0, i / 137.0));
        G4DynamicParticle dp(neutron, G4ThreeVector(0, 0, 1), e);
        std::fprintf(f, "%s,%.17g,%.17g,%.17g,%.17g\n", n, e, el->GetCrossSectionDataStore()->ComputeCrossSection(&dp, m) * mm,
                     in->GetCrossSectionDataStore()->ComputeCrossSection(&dp, m) * mm, cap->GetCrossSectionDataStore()->ComputeCrossSection(&dp, m) * mm);
      }
    }
    std::fclose(f);
    return 0;
  }

  // Geant4 keeps the five tables to itself, writes them in binary and on Windows reads them back as text, so they are read here.
  auto* p = G4PhysListUtil::FindNeutronGeneralProcess();
  if (!p->StorePhysicsTable(neutron, argv[1], false)) { return 4; }
  std::FILE* f = std::fopen((dir + "neutron_repaired_tables.csv").c_str(), "w");
  std::fprintf(f, "material,table,index,energy,value\n");
  const char* const tables[] = {"LambdaNeutronGeneral0", "ProbNeutronGeneral1", "ProbNeutronGeneral2", "LambdaNeutronGeneral3", "ProbNeutronGeneral4"};
  for (int it = 0; it < 5; ++it) {
    const std::string path = dir + tables[it] + "." + p->GetProcessName() + ".neutron.dat";
    std::FILE* b = std::fopen(path.c_str(), "rb");
    std::size_t count = 0;
    if (b == nullptr || std::fread(&count, sizeof count, 1, b) != 1 || count > 1000) { return 5; }
    std::vector<std::vector<double>> t(count);
    for (auto& v : t) {  // type, both ends, nodes, size, then pairs of energy and value
      G4int type = 0;
      double ends[2];
      std::size_t n[2];
      if (std::fread(&type, sizeof type, 1, b) != 1 || std::fread(ends, sizeof ends, 1, b) != 1 || std::fread(n, sizeof n, 1, b) != 1 || n[1] > 100000) { return 6; }
      v.resize(2 * n[1]);
      if (std::fread(v.data(), sizeof(double), v.size(), b) != v.size()) { return 7; }
    }
    std::fclose(b);
    std::remove(path.c_str());
    for (const char* n : kNames) {
      const auto& v = t.at(nist->FindOrBuildMaterial(n)->GetIndex());
      for (std::size_t j = 0; j < v.size() / 2; ++j) {
        std::fprintf(f, "%s,%d,%zu,%.17g,%.17g\n", n, it, j, v[2 * j], (it == 0 || it == 3) ? v[2 * j + 1] * mm : v[2 * j + 1]);
      }
    }
  }
  std::fclose(f);
  return 0;
}
