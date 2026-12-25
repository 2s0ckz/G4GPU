// The primaries of G4ParticleGun and G4GeneralParticleSource 11.1.1 for cases.inc: the reference of tests/test_gps.cu (docs/RISK.md V1201).
//   cmake -S ref/primaries -B <dir> -G "Visual Studio 16 2019" -A x64 -DGeant4_DIR=<install>/lib/cmake/Geant4 ; <dir>/Release/g4_primaries.exe ref/primaries/g4_primaries.txt
#include "G4BaryonConstructor.hh"
#include "G4BosonConstructor.hh"
#include "G4Box.hh"
#include "G4Event.hh"
#include "G4GeneralParticleSource.hh"
#include "G4GenericIon.hh"
#include "G4GeometryManager.hh"
#include "G4IonConstructor.hh"
#include "G4LeptonConstructor.hh"
#include "G4LogicalVolume.hh"
#include "G4Material.hh"
#include "G4MesonConstructor.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4PrimaryParticle.hh"
#include "G4PrimaryVertex.hh"
#include "G4ProcessManager.hh"
#include "G4RandomDirection.hh"
#include "G4SystemOfUnits.hh"
#include "G4TransportationManager.hh"
#include "G4UImanager.hh"
#include "Randomize.hh"
#include "cases.inc"
#include "both.inc"
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif
class Engine : public CLHEP::HepRandomEngine {
 public:
  double flat() override { return n.next(); }
  void flatArray(const int size, double* v) override { for (int i = 0; i < size; ++i) { v[i] = n.next(); } }
  void setSeed(long, int) override {}
  void setSeeds(const long*, int) override {}
  void saveStatus(const char*) const override {}
  void restoreStatus(const char*) override {}
  void showStatus() const override {}
  std::string name() const override { return "Engine"; }
  primaries::Numbers n;
};
/// Without the destructors of the static objects, some in Geant4's libraries: a source that had a bias ends the program there as well.
[[noreturn]] void leave(int code) {
  std::fflush(nullptr);
#ifdef _WIN32
  TerminateProcess(GetCurrentProcess(), static_cast<UINT>(code));
#endif
  std::_Exit(code);
}
int main(int argc, char** argv) {
  if (argc < 2) { return 2; }
  if (argc == 2) {
    std::remove(argv[1]);
    for (int group = 0;; ++group) {
      const int rc = std::system((std::string("\"\"") + argv[0] + "\" \"" + argv[1] + "\" " + std::to_string(group) + "\"").c_str());
      if (rc != 0) { return rc == 100 ? 0 : rc; }
    }
  }
  G4BosonConstructor().ConstructParticle();
  G4LeptonConstructor().ConstructParticle();
  G4MesonConstructor().ConstructParticle();
  G4BaryonConstructor().ConstructParticle();
  G4IonConstructor().ConstructParticle();
  G4GenericIon::Definition()->SetProcessManager(new G4ProcessManager(G4GenericIon::Definition()));
  G4ParticleTable::GetParticleTable()->SetReadiness();
  auto* world = primaries::world();
  G4TransportationManager::GetTransportationManager()->SetWorldForTracking(world);
  G4GeometryManager::GetInstance()->CloseGeometry();
  auto* engine = new Engine;
  G4Random::setTheEngine(engine);
  G4ParticleGun gun;
  G4GeneralParticleSource gps;
  const auto lines = primaries::run([](const std::string& s) { return G4UImanager::GetUIpointer()->ApplyCommand(s.c_str()); },
      [&](bool of_gun, int i, std::vector<primaries::Primary>& out) {
        G4Event e(i);
        try {
        if (of_gun) { gun.GeneratePrimaryVertex(&e); } else { gps.GeneratePrimaryVertex(&e); }
        } catch (const std::exception& x) { std::fprintf(stderr, "THROWN %s\n", x.what()); std::exit(3); }
        for (int v = 0; v < e.GetNumberOfPrimaryVertex(); ++v) {
          const auto* x = e.GetPrimaryVertex(v);
          for (const auto* p = x->GetPrimary(0); p != nullptr; p = p->GetNext()) {
            const auto& d = p->GetMomentumDirection();
            out.push_back({i, {x->GetX0(), x->GetY0(), x->GetZ0(), d.x(), d.y(), d.z(), p->GetKineticEnergy(), x->GetT0(), x->GetWeight() * p->GetWeight()}, p->GetParticleDefinition()->GetParticleName()});
          }
        }
      },
      [&](std::uint64_t s) { engine->n.s = s; }, primaries::draw, std::atoi(argv[2]));
  if (lines.empty()) { leave(100); }
  std::FILE* f = std::fopen(argv[1], "ab");
  for (const auto& l : lines) { std::fprintf(f, "%s\n", l.c_str()); }
  std::fclose(f);
  leave(0);
}
