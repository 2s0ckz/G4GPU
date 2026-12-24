// What G4CascadeInterface::ApplyYourself does with slow kaons, and what it costs (docs/RISK.md V1182, V1183).
//
//   slow_kaons.exe <file> [calls]             K+ and K0S of 1 to 5 MeV on O16, `calls` of each (20,000): moments of the final states, which
//                                             tests/test_bertini_rounds.cu holds the engine's rounds to
//   slow_kaons.exe <file> clock [repeats]     milliseconds of one processor thread for a call, by energy and target
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "CLHEP/Random/MixMaxRng.h"
#include "G4CascadeInterface.hh"
#include "G4Box.hh"
#include "G4DynamicParticle.hh"
#include "G4HadFinalState.hh"
#include "G4HadProjectile.hh"
#include "G4IonTable.hh"
#include "G4ParticleTable.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4Nucleus.hh"
#include "G4PVPlacement.hh"
#include "G4RunManager.hh"
#include "G4SystemOfUnits.hh"
#include "G4VUserActionInitialization.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "QBBC.hh"
#include "Randomize.hh"

namespace {

struct Box : G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* m = G4NistManager::Instance()->FindOrBuildMaterial("G4_AIR");
    auto* l = new G4LogicalVolume(new G4Box("w", 1 * m_, 1 * m_, 1 * m_), m, "w");
    return new G4PVPlacement(nullptr, {}, l, "w", nullptr, false, 0);
  }
  static constexpr double m_ = 1000.0;
};
struct Gun : G4VUserPrimaryGeneratorAction {
  void GeneratePrimaries(G4Event*) override {}
};
struct Actions : G4VUserActionInitialization {
  void Build() const override { SetUserAction(new Gun); }
};

}  // namespace

int main(int argc, char** argv) {
  const std::string path = argc > 1 ? argv[1] : "slow_kaons.csv";
  const bool clock = argc > 2 && std::string(argv[2]) == "clock";
  // Ions are made only inside an initialised run, so there is one, with no event.
  CLHEP::HepRandom::setTheEngine(new CLHEP::MixMaxRng);
  auto* run = new G4RunManager;
  run->SetUserInitialization(new Box);
  run->SetUserInitialization(new QBBC(0));
  run->SetUserInitialization(new Actions);
  run->Initialize();
  run->BeamOn(0);
  G4Random::setTheSeed(20261224);

  G4CascadeInterface model;
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) { std::printf("cannot write %s\n", path.c_str()); return 1; }
  const auto call = [&](const char* name, double e, int z, int a) {
    G4DynamicParticle beam(G4ParticleTable::GetParticleTable()->FindParticle(name), G4ThreeVector(0, 0, 1), e * MeV);
    G4HadProjectile h(beam);
    G4Nucleus nucleus(a, z);
    return model.ApplyYourself(h, nucleus);
  };
  if (clock) {
    const int repeats = argc > 3 ? std::atoi(argv[3]) : 6;
    std::fprintf(f, "particle,MeV,Z,A,calls,ms_mean,ms_most,unchanged\n");
    for (const char* name : {"kaon+", "kaon0S", "kaon-"}) {
      for (const double e : {0.1, 0.5, 1.0, 1.1, 1.3, 2.0, 3.0, 5.0, 10.0, 50.0}) {
        for (const auto& t : {std::pair<int, int>{8, 16}, {20, 40}, {82, 208}}) {
          double sum = 0, most = 0;
          int same = 0;
          for (int k = 0; k < repeats; ++k) {
            const auto t0 = std::chrono::steady_clock::now();
            G4HadFinalState* r = call(name, e, t.first, t.second);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            sum += ms;
            most = std::max(most, ms);
            same += r->GetStatusChange() == isAlive;
            for (std::size_t i = 0; i < r->GetNumberOfSecondaries(); ++i) { delete r->GetSecondary(i)->GetParticle(); }
            r->Clear();
          }
          std::fprintf(f, "%s,%g,%d,%d,%d,%.4f,%.4f,%d\n", name, e, t.first, t.second, repeats, sum / repeats, most, same);
          std::fflush(f);
        }
      }
    }
    std::fclose(f);
    return 0;
  }
  // Sums and sums of squares of the numbers `row` of the test makes, in four ranges of energy.
  const int calls = argc > 2 ? std::atoi(argv[2]) : 20000;
  const double edge[5] = {1.0, 1.3, 2.0, 3.0, 5.0};
  std::fprintf(f, "pdg,range,calls,quantity,sum,sum2\n");
  for (const char* name : {"kaon+", "kaon0S"}) {
    double s1[4][9] = {}, s2[4][9] = {};
    int n[4] = {};
    for (int k = 0; k < calls; ++k) {
      const double e = 1.0 + 4.0 * G4UniformRand();
      const int b = int(std::upper_bound(edge + 1, edge + 4, e) - (edge + 1));
      G4HadFinalState* r = call(name, e, 8, 16);
      double q[9] = {r->GetStatusChange() == isAlive ? 1.0 : 0.0, double(r->GetNumberOfSecondaries())};
      for (std::size_t i = 0; i < r->GetNumberOfSecondaries(); ++i) {
        const auto* s = r->GetSecondary(i)->GetParticle();
        const int pdg = s->GetDefinition()->GetPDGEncoding();
        const double t = s->GetKineticEnergy() / MeV;
        const bool kaon = pdg == 321 || pdg == 310 || pdg == 130;
        q[2] += pdg == 2112;
        q[3] += pdg == 2212;
        q[4] += pdg == 22;
        q[5] += pdg == 321;
        if (kaon) { q[6] += t; q[7] += s->GetMomentumDirection().z(); }
        else if (pdg == 22) { q[8] += t; }
        delete s;
      }
      r->Clear();
      ++n[b];
      for (int i = 0; i < 9; ++i) { s1[b][i] += q[i]; s2[b][i] += q[i] * q[i]; }
    }
    for (int b = 0; b < 4; ++b) {
      for (int i = 0; i < 9; ++i) {
        std::fprintf(f, "%d,%d,%d,%d,%.17g,%.17g\n", std::string(name) == "kaon+" ? 321 : 310, b, n[b], i, s1[b][i], s2[b][i]);
      }
    }
    std::fflush(f);
  }
  std::fclose(f);
  return 0;
}
