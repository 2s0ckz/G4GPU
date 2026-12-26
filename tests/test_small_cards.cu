// The pools that an engine plans on cards of 12, 8, 7.2, 6 and 5.4 GB, asked on one card (host/card_memory.hh).
//
// No beam is run. On a card of 8 GB the pool of the heavy targets' unit once took 4 MB more than was set aside for it; the tracks were
// short by that, every flat pool was given back, and 1 GeV protons on lead took twice as long as without the unit
// (docs/RISK.md V1025). On the 12 GB of the gate's card nothing of it was to be seen.
//
// A small card makes room by fewer tail entries and then by fewer slots of the thread path before it leaves a pool out (docs/RISK.md V1028).
//
// For each card an engine with a block of lead is asked for the pools of a beam that nobody knows, once with the unit switched off and
// once as it is by default. The unit may cost tracks. It may not cost a pool that is there without it, nor the memory that the kernels' stack still needs.
//
// The card in the machine must have what the largest of them needs; what does not fit is left out and said, and that is only accepted where
// there really is less.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#include "g4/G4Element.hh"
#include "g4/G4LogicalVolume.hh"
#include "g4/G4Material.hh"
#include "g4/G4MultiFunctionalDetector.hh"
#include "g4/G4NistManager.hh"
#include "g4/G4PSEnergyDeposit.hh"
#include "g4/G4PVPlacement.hh"
#include "g4/G4ParticleGun.hh"
#include "g4/G4RunManager.hh"
#include "g4/G4SDManager.hh"
#include "g4/G4Solids.hh"
#include "g4/G4UserActions.hh"
#include "g4/QBBC.hh"
#include "host/card_memory.hh"

using namespace g4gpu;

namespace {

int g_fails = 0;
void Check(bool ok, const char* card, const char* what) {
  if (!ok) { ++g_fails; }
  std::printf("  %-5s %s: %s\n", ok ? "ok:" : "FAIL:", card, what);
}

class Lead : public G4VUserDetectorConstruction {
 public:
  explicit Lead(int materials) : materials_(materials) {}
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* world_l = new G4LogicalVolume(new G4Box("World", 200, 200, 200), nist->FindOrBuildMaterial("G4_AIR"), "World");
    auto* world = new G4PVPlacement(nullptr, G4ThreeVector(), world_l, "World", nullptr, false, 0);
    auto* block = new G4LogicalVolume(new G4Box("Block", 100, 100, 100), nist->FindOrBuildMaterial("G4_Pb"), "Block");
    new G4PVPlacement(nullptr, G4ThreeVector(), block, "Block", world_l, false, 0);
    // Lead of another density each: a material of its own to every table, and the same targets.
    for (int i = 2; i < materials_; ++i) {
      const std::string name = "Lead" + std::to_string(i);
      auto* m = new G4Material(name, (5.0 + 0.05 * i) * g / cm3, 1);
      m->AddMaterial(nist->FindOrBuildMaterial("G4_Pb"), 1.0);
      auto* l = new G4LogicalVolume(new G4Box(name, 1, 1, 1), m, name);
      new G4PVPlacement(nullptr, G4ThreeVector(-90 + 4 * (i % 45), -90 + 4 * (i / 45), 0), l, name, block, false, 0);
    }
    return world;
  }

 private:
  int materials_;
};
class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  void GeneratePrimaries(G4Event*) override {}
};

struct Plan {
  host::FlatPoolsBuilt pools;
  double free_gb = 0;
};
Plan plan(bool unit, int materials) {
  _putenv_s("G4GPU_CASCADE_FLAT_HEAVY", unit ? "" : "0");
  auto* rm = new G4RunManager;
  rm->SetUserInitialization(new Lead(materials));
  rm->SetUserInitialization(new QBBC);
  rm->SetUserAction(new Gun);
  rm->Initialize();
  Plan p;
  rm->GetEngine().PreparePools(nullptr, 0);
  p.pools = rm->GetEngine().flat_pools_built();
  std::size_t f = 0, t = 0;
  host::card_memory(&f, &t);
  p.free_gb = static_cast<double>(f) / 1073741824.0;
  G4PVPlacement::Registry().clear();
  G4LogicalVolume::Registry().clear();
  G4Material::Registry().clear();
  G4Element::Registry().clear();
  G4SDManager::GetSDMpointer()->Reset();
  delete rm;
  return p;
}

struct Card {
  const char* name;
  double gb;
  int units, threads;
  bool pools;  ///< the flat pools are built there
  int least;   ///< lanes of the unit at the least
  int materials = 2;  ///< a hundred of them have 51 MB of tables (docs/RISK.md V1245), which are on the card before the pools are planned
};

}  // namespace

int main() {
  // 1,536 threads a unit is what an RTX 3070 has (docs/RISK.md V190), 1,024 the smaller cards before it.
  const Card cards[] = {{"12 GB, 80 x 2048", 12.0, 80, 2048, true, 3250},
                        {"8 GB, 46 x 1536", 8.0, 46, 1536, true, 2048},
                        {"7.2 GB, 46 x 1536", 7.2, 46, 1536, true, 2048},
                        {"6 GB, 30 x 1024", 6.0, 30, 1024, true, 2048},
                        {"5.4 GB, 30 x 1024", 5.4, 30, 1024, true, 0},
                        {"6 GB, 100 materials", 6.0, 30, 1024, true, 2048, 100}};
  if (!host::select_device().ok) {
    std::printf("no CUDA device\nFAILED\n");
    return 1;
  }
  std::size_t free0 = 0, total0 = 0;
  cudaMemGetInfo(&free0, &total0);
  int seen = 0;
  for (const Card& c : cards) {
    const std::size_t bytes = static_cast<std::size_t>(c.gb * 1073741824.0);
    // On this card the stack is reserved for its own threads: a card that has more of them than the pretended one needs that much more memory.
    const std::size_t own = host::card_threads_of_its_own(), there = static_cast<std::size_t>(c.units) * static_cast<std::size_t>(c.threads);
    const std::size_t more = own > there ? (own - there) * (std::size_t(28) << 10) : 0;
    // Windows and this program keep some of a card for themselves: 10.7 GB of the 12 of a Titan V were free with nothing else on it.
    if (own < there || free0 + (std::size_t(3) << 29) < bytes + more) {
      std::printf("  %s: LEFT OUT, this card has %.1f GB free and %zu threads\n", c.name, free0 / 1073741824.0, own);
      continue;
    }
    ++seen;
    host::pretend_card(bytes, c.units, c.threads);
    const Plan off = plan(false, c.materials), on = plan(true, c.materials);
    host::pretend_card(0, 0, 0);
    for (const Plan* p : {&off, &on}) {
      std::printf("  %s, unit %s: lanes %d, light ions %d, heavy targets %d; %d slots, %lld places for tracks a side; %.2f GB free, %.2f to come for the stack; pools %.1f MB, planned %.1f\n", c.name,
                  p == &on ? "on " : "off", p->pools.binary, p->pools.light_ion, p->pools.heavy, p->pools.slots, p->pools.tracks, p->free_gb,
                  p->pools.stack_to_come / 1073741824.0, p->pools.bytes / 1048576.0, p->pools.planned / 1048576.0);
    }
    Check((off.pools.binary > 0) == c.pools && (off.pools.light_ion > 0) == c.pools, c.name, c.pools ? "the flat pools without the unit" : "no room for the flat pools");
    Check(on.pools.binary == off.pools.binary && on.pools.light_ion == off.pools.light_ion, c.name, "the unit takes no other pool away");
    Check(off.pools.heavy == 0 && on.pools.heavy >= c.least && (on.pools.heavy == 0 || on.pools.heavy >= 2048), c.name, "the unit's lanes");
    Check(off.pools.bytes == off.pools.planned && on.pools.bytes == on.pools.planned, c.name, "the pools take what they were planned to take, to the byte");
    Check(on.free_gb >= on.pools.stack_to_come / 1073741824.0 + 0.25 && off.free_gb >= off.pools.stack_to_come / 1073741824.0 + 0.25, c.name, "room is left for the kernels' stack");
  }
  if (seen < 6) { Check(free0 < std::size_t(10) << 30, "this card", "less than 10 GB free, so not every card could be imitated"); }
  std::printf("\n%s (%d failures)\n", g_fails == 0 ? "PASSED" : "FAILED", g_fails);
  return g_fails == 0 ? 0 : 1;
}
