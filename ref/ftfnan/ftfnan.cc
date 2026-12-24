// P64: what Geant4 11.1.1 makes of the 0/0 in FTFP's anti-baryon annihilation.
//
// G4FTFAnnihilation.cc:331 (three strings) and :718 (two) write `if ( Product == 0.0 ) continue;`
// inside a do-while whose condition is `sqrt(Alfa) + sqrt(Beta) > SqrtS`. `continue` in a do-while
// jumps to the CONDITION, and on the first pass Alfa = Beta = 0, so the loop EXITS with a light-cone
// fraction of exactly zero and the parton's Pz is 0/0. One uniform within about 7e-9 of 1 does it
// (sin^2(pi/2 r) rounds to 1). 11.4.2 has the same lines.
//
// The port met it in a B1 run (docs/RISK.md V1120): a 578.4 MeV anti_neutron on O16, Philox key
// 0x0423f71d at step 0. This program hands QBBC's own FTFP instance THAT STREAM, so the two codes
// draw the same numbers one for one, and prints every secondary. Offsets 2, 3 and 4 reach the 0/0;
// the four string hadrons come out of `G4DynamicParticle(def, E, p)` AT REST, because its
// `if (pModule2 > 0.0)` is false for a NaN. `tests/test_ftf_zero_product.cu` holds the port to
// these lines.
//
//   build.bat, then run.bat
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "CLHEP/Random/MixMaxRng.h"
#include "G4Box.hh"
#include "G4DynamicParticle.hh"
#include "G4Event.hh"
#include "G4HadFinalState.hh"
#include "G4HadProjectile.hh"
#include "G4HadronicProcess.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4Nucleus.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4ProcessManager.hh"
#include "G4RunManager.hh"
#include "G4SystemOfUnits.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "QBBC.hh"
#include "Randomize.hh"

/// The port's Philox4x32-10 (src/core/rng.cuh) as a CLHEP engine; MixMax until `set_philox`.
class StreamEngine : public CLHEP::HepRandomEngine {
 public:
  CLHEP::MixMaxRng r;
  long n = 0;
  bool philox = false;
  uint32_t key = 0, step = 0, block = 0, buf[4] = {};
  int at = 4;

  void set_philox(uint32_t k, uint32_t s, int skip) {
    philox = true;
    key = k;
    step = s;
    block = 0;
    at = 4;
    for (int i = 0; i < skip; ++i) { next(); }
    n = 0;
  }
  double next() {
    if (at >= 4) {
      uint32_t c[4] = {block, key, step, 0x1E7Au}, k[2] = {0xA341316Cu, 0xC8013EA4u};
      for (int q = 0; q < 10; ++q) {
        const uint64_t a = 0xD2511F53ull * c[0], b = 0xCD9E8D57ull * c[2];
        const uint32_t n0 = uint32_t(b >> 32) ^ c[1] ^ k[0];
        const uint32_t n2 = uint32_t(a >> 32) ^ c[3] ^ k[1];
        c[1] = uint32_t(b);
        c[3] = uint32_t(a);
        c[0] = n0;
        c[2] = n2;
        k[0] += 0x9E3779B9u;
        k[1] += 0xBB67AE85u;
      }
      for (int i = 0; i < 4; ++i) { buf[i] = c[i]; }
      ++block;
      at = 0;
    }
    return (double(buf[at++]) + 0.5) * 2.3283064365386963e-10;
  }
  double flat() override {
    ++n;
    return philox ? next() : r.flat();
  }
  void flatArray(const int s, double* v) override {
    for (int i = 0; i < s; ++i) { v[i] = flat(); }
  }
  void setSeed(long s, int k) override { r.setSeed(s, k); }
  void setSeeds(const long* s, int k) override { r.setSeeds(s, k); }
  void saveStatus(const char*) const override {}
  void restoreStatus(const char*) override {}
  void showStatus() const override {}
  std::string name() const override { return "StreamEngine"; }
};

class Det : public G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* water = G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER");
    auto* w = new G4LogicalVolume(new G4Box("w", 2 * m, 2 * m, 2 * m), water, "w");
    return new G4PVPlacement(nullptr, {}, w, "w", nullptr, false, 0);
  }
};

class Gen : public G4VUserPrimaryGeneratorAction {
  G4ParticleGun g{1};
  void GeneratePrimaries(G4Event* e) override { g.GeneratePrimaryVertex(e); }
};

int main() {
  auto* eng = new StreamEngine;
  eng->r.setSeed(64, 0);
  G4Random::setTheEngine(eng);
  auto* rm = new G4RunManager;
  rm->SetUserInitialization(new Det);
  rm->SetUserInitialization(new QBBC(0));
  rm->SetUserAction(new Gen);
  rm->Initialize();
  auto* p = G4ParticleTable::GetParticleTable()->FindParticle("anti_neutron");
  G4HadronicInteraction* ftfp = nullptr;
  auto* pv = p->GetProcessManager()->GetProcessList();
  for (std::size_t i = 0; i < pv->size(); ++i) {
    auto* hp = dynamic_cast<G4HadronicProcess*>((*pv)[i]);
    if (hp == nullptr || hp->GetProcessName() != "anti_neutronInelastic") { continue; }
    for (auto* mod : hp->GetHadronicInteractionList()) {
      if (mod->GetModelName() == "FTFP") { ftfp = mod; }
    }
  }
  if (ftfp == nullptr) {
    std::printf("no FTFP\n");
    return 2;
  }
  rm->BeamOn(0);
  for (int skip = 0; skip < 5; ++skip) {
    eng->set_philox(0x0423f71du, 0u, skip);
    G4DynamicParticle dp(p, G4ThreeVector(0, 0, 1), 578.43915147538257 * MeV);
    G4HadProjectile proj(dp);
    G4Nucleus nuc(16, 8);
    G4HadFinalState* fs = ftfp->ApplyYourself(proj, nuc);
    std::printf("STREAM skip %d draws %ld:", skip, eng->n);
    for (std::size_t i = 0; i < fs->GetNumberOfSecondaries(); ++i) {
      auto* d = fs->GetSecondary(i)->GetParticle();
      const G4ThreeVector u = d->GetMomentumDirection();
      std::printf(" %s(%.10g; %.4g %.4g %.4g)", d->GetDefinition()->GetParticleName().c_str(),
                  d->GetKineticEnergy() / MeV, u.x(), u.y(), u.z());
    }
    std::printf("\n");
    fs->Clear();
  }
  std::fflush(stdout);
  std::_Exit(0);
}
