// P64: does a run that made a NaN stop, say which event, and exit with an error?
//
// One anti_xi0 in a million events gave "-nan(ind) picoGy" with exit code 0 (docs/RISK.md V1120,
// V1121). The physics of that event is fixed, so nothing in the port makes a NaN on request any
// more and this test puts one in: a track's energy in the pool, one event's score, and each of
// the run's other sums, through G4GPU_TEST_NONFINITE (host/nonfinite.cuh); and, without any knob, a
// primary generator that hands over a NaN energy for one event.
//
// Each case is a run of this program in a child process, because the engine's answer IS the exit
// code. The first child has no NaN and must finish, or a stop that always fires would pass.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

#include "g4/G4NistManager.hh"
#include "g4/G4RunManager.hh"
#include "g4/G4SDManager.hh"
#include "g4/G4Solids.hh"
#include "g4/G4UserActions.hh"

using namespace g4gpu;

namespace {

constexpr int kEvents = 3000;
constexpr int kBadPrimary = 777;
constexpr int kNz = 16;

class Phantom : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    G4Material* water = nist->FindOrBuildMaterial("G4_WATER");
    auto* world_l = new G4LogicalVolume(new G4Box("World", 200, 200, 200),
                                        nist->FindOrBuildMaterial("G4_AIR"), "World");
    auto* world = new G4PVPlacement(nullptr, G4ThreeVector(), world_l, "World", nullptr, false, 0);
    auto* grid = new G4VoxelGrid("Phantom", 100, 100, 100, 1, 1, kNz);
    for (int k = 0; k < kNz; ++k) { grid->SetCell(0, 0, k, water->device_index); }
    grid_ = new G4LogicalVolume(grid, water, "Phantom");
    new G4PVPlacement(nullptr, G4ThreeVector(), grid_, "Phantom", world_l, false, 0);
    return world;
  }
  void ConstructSDandField() override {
    auto* det = new G4MultiFunctionalDetector("PhantomSD");
    det->RegisterPrimitive(new G4PSEnergyDeposit3D("cells"));
    SetSensitiveDetector(grid_, det);
  }

 private:
  G4LogicalVolume* grid_ = nullptr;
};

class Beam : public G4VUserPrimaryGeneratorAction {
 public:
  explicit Beam(int bad) : bad_(bad) {
    gun_ = new G4ParticleGun(1);
    gun_->SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle("proton"));
    gun_->SetParticleMomentumDirection(G4ThreeVector(0, 0, 1));
    gun_->SetParticlePosition(G4ThreeVector(0, 0, -150));
    if (G4RunManager::Instance() != nullptr) { G4RunManager::Instance()->SetGun(gun_); }
  }
  ~Beam() override { delete gun_; }
  void GeneratePrimaries(G4Event* e) override {
    gun_->SetParticleEnergy(n_++ == bad_ ? std::numeric_limits<double>::quiet_NaN() : 200.0 * MeV);
    gun_->GeneratePrimaryVertex(e);
  }

 private:
  G4ParticleGun* gun_ = nullptr;
  int bad_ = -1, n_ = 0;
};

int Child(int bad) {
  auto* rm = new G4RunManager;
  rm->SetUserInitialization(new Phantom);
  rm->SetUserAction(new Beam(bad));
  rm->Initialize();
  rm->BeamOn(kEvents);
  std::printf("DOSE %g MeV\n", G4SDManager::GetSDMpointer()->Scorers()[0]->total);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::strcmp(argv[1], "-child") == 0) { return Child(std::atoi(argv[2])); }
  std::printf("== a number that is not finite ends the run ==\n\n");

  const std::string last = "event " + std::to_string(kEvents - 1) + " of this run";
  struct Case {
    const char* what;
    const char* knob;
    int bad;
    int code;
    std::string says;
  };
  const Case cases[] = {
      {"no NaN: the run finishes", "", -1, 0, "DOSE"},
      {"a primary of the user's generator", "", kBadPrimary, 4,
       "event " + std::to_string(kBadPrimary) + " of this run"},
      {"a track in the pool", "track:0", -1, 4, "a proton of nan MeV"},
      {"one event's score", "score:1234", -1, 4, "event 1234 of this run"},
      {"the last event's score", "score:2999", -1, 4, last},
      {"one event's neutrinos", "carried:5", -1, 4, "event 5 of this run"},
      {"a voxel cell", "voxel:9", -1, 4, "in cell 9"},
      {"the refused secondaries", "refused:3", -1, 4, "refused secondaries"},
      {"the refused hadronic interactions", "hadronic:1", -1, 4, "refused hadronic interactions"},
      {"the neutron time cut", "neutron:0", -1, 4, "neutron time cut"},
  };
  int fails = 0;
  for (const Case& c : cases) {
    _putenv_s("G4GPU_TEST_NONFINITE", c.knob);
    const std::string cmd =
        "\"\"" + std::string(argv[0]) + "\" -child " + std::to_string(c.bad) + " 2>&1\"";
    FILE* p = _popen(cmd.c_str(), "r");
    if (p == nullptr) { std::printf("  FAIL: could not run %s\n", cmd.c_str()); return 1; }
    std::string out;
    char line[1024];
    while (std::fgets(line, sizeof line, p) != nullptr) { out += line; }
    const int rc = _pclose(p);
    // MSVC writes a NaN as nan, -nan or -nan(ind); the message only has to say it is one.
    std::string flat = out;
    for (const char* n : {"-nan(ind)", "nan(ind)", "-nan"}) {
      for (std::size_t i; (i = flat.find(n)) != std::string::npos;) {
        flat.replace(i, std::strlen(n), "nan");
      }
    }
    const bool dose = out.find("DOSE") != std::string::npos;
    const bool stop = out.find("NOT FINITE") != std::string::npos;
    const bool ok = rc == c.code && dose == (c.code == 0) && stop == (c.code != 0)
                    && flat.find(c.says) != std::string::npos;
    std::printf("  %-5s %-36s exit %d, %s, %s \"%s\"\n", ok ? "ok:" : "FAIL:", c.what, rc,
                dose ? "a dose printed" : "no dose printed",
                flat.find(c.says) != std::string::npos ? "says" : "DOES NOT SAY", c.says.c_str());
    if (!ok) {
      ++fails;
      std::printf("%s\n", out.size() > 1500 ? out.substr(out.size() - 1500).c_str() : out.c_str());
    }
  }
  std::printf("\n%s (%d failures)\n", fails ? "FAILED" : "ALL PASS", fails);
  return fails ? 1 : 0;
}
