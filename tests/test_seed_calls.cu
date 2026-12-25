// Which seed the card's streams get, for every order in which a program can seed and make its run manager (docs/RISK.md V1208). Host only.
//
// Until V1208 G4Random::setTheSeed before the run manager was overwritten, and after it reached the primaries alone: with a pencil beam every job was the same run. In the
// engine's place stands one that notes the key and the position it is called with. That the key makes independent showers is test_seeds' and test_seed_spread's to show.
#include <cstdio>
#include <memory>
#include <vector>

#include "g4/G4Event.hh"
#include "g4/G4NistManager.hh"
#include "g4/G4PVPlacement.hh"
#include "g4/G4ParticleGun.hh"
#include "g4/G4ParticleTable.hh"
#include "g4/G4RunManager.hh"
#include "g4/G4Solids.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4UImanager.hh"
#include "g4/QBBC.hh"

namespace {
struct Call {
  unsigned long long key = 0;
  long long at = 0;
  double x = 0;  // where the first primary starts, a number of the host's engine
  bool operator==(const Call& o) const { return key == o.key && at == o.at && x == o.x; }
};
Call g_call;
long g_seed_in_generator = 0;
int g_fails = 0;
void check(bool ok, const char* what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what); g_fails += !ok; }
}  // namespace

namespace g4gpu::host {
template <typename R, typename H>
void TransportEngine<R, H>::Upload(const g4::FlatScene&, int batch, int) { batch_ = batch > 0 ? batch : 1000; }
template <typename R, typename H>
RunStats TransportEngine<R, H>::BeamOn(int n, PrimaryFeed<R>& feed, unsigned long long key, std::vector<double>&, std::vector<double>&, vis::TrajectoryBuffer, EventSink*, long long at) {
  int got = 0;
  const Primary<R>* const p = feed.Take(0, n, &got);  // every event of the run is made, as the engine does
  g_call = {key, at, static_cast<double>(p[0].pos.x)};
  return {};
}
template <typename R, typename H>
void TransportEngine<R, H>::Free() {}
template class TransportEngine<double, G4StepHook>;
}  // namespace g4gpu::host

namespace {
struct Box : G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* w = new G4LogicalVolume(new G4Box("W", m, m, m), G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER"), "W");
    return new G4PVPlacement(nullptr, {}, w, "W", nullptr, false, 0);
  }
};
struct Gun : G4VUserPrimaryGeneratorAction {
  void GeneratePrimaries(G4Event* e) override {
    if (g_seed_in_generator != 0) { G4Random::setTheSeed(g_seed_in_generator); }
    G4ParticleGun gun(1);
    gun.SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle("gamma"));
    gun.SetParticleEnergy(1 * MeV);
    gun.SetParticlePosition({100 * G4UniformRand(), 0, 0});
    gun.GeneratePrimaryVertex(e);
  }
};
std::unique_ptr<G4RunManager> manager() {
  G4LogicalVolume::Registry().clear();
  G4VPhysicalVolume::Registry().clear();
  auto rm = std::make_unique<G4RunManager>();
  rm->SetUserInitialization(new Box);
  rm->SetUserInitialization(new QBBC(0));
  rm->SetUserAction(new Gun);
  return rm;
}
Call run(G4RunManager& rm, int n = 10) {
  rm.Initialize();
  rm.BeamOn(n);
  return g_call;
}
/// An engine of the program's own, which says nothing about its seeds.
struct Own : CLHEP::HepRandomEngine {
  double x = 0;
  G4double flat() override { x += 0.01; return x - static_cast<int>(x); }
  const char* name() const override { return "Own"; }
  void setSeed(long, int) override {}
  void setSeeds(const long*, int) override {}
};
}  // namespace

int main() {
  // A program that never seeds: each manager begins as a new process does.
  const Call none = run(*manager()), again = run(*manager());
  check(none.key == 0xF00Dull && none.at == 0, "without a seed the card has the default one");
#ifdef _MSC_VER
  check(none.x == 85.24758891138778, "without a seed the primaries are those of before V1208");
#endif
  check(none == again, "without a seed a second manager begins as a new process does");

  Call before[3], after[3];
  for (long job : {1, 2}) {
    G4Random::setTheSeed(job);
    before[job] = run(*manager());
    auto rm = manager();
    G4Random::setTheSeed(job);
    after[job] = run(*rm);
  }
  check(before[1].key == 1 && before[2].key == 2, "setTheSeed before the run manager reaches the card");
  check(before[1].x != before[2].x, "setTheSeed before the run manager reaches the primaries");
  check(after[1].key == 1 && after[2].key == 2, "setTheSeed after the run manager reaches the card");
  check(before[1] == after[1] && before[2] == after[2], "before or after the run manager, the run is the same");

  {
    G4Random::setTheSeed(3);
    auto rm = manager();
    const Call first = run(*rm), second = run(*rm);
    check(first.key == 3 && first.at == 0 && second.key == 3 && second.at == 10, "a second run goes on in the streams");
    G4Random::setTheSeed(4);
    check(rm->GetRandomSeed() == 4 && rm->GetRandomStreamPosition() == 0, "the manager knows of a seed at once");
    const Call third = run(*rm);
    check(third.key == 4 && third.at == 0, "a seed between two runs starts the streams anew");
    G4Random::setTheSeed(3);
    check(run(*rm) == first, "the same seed again gives the same run again");

    // Engines in turn: back to an older one is no seeding, and must not replay the streams.
    CLHEP::HepRandomEngine* const old = G4Random::getTheEngine();
    auto* const other = new CLHEP::RanecuEngine;
    G4Random::setTheEngine(other);
    G4Random::setTheSeed(5);
    check(run(*rm).key == 5 && g_call.at == 0, "the seed of another engine reaches the card");
    G4Random::setTheEngine(old);
    check(run(*rm).at == 10, "back to an engine of before, the streams go on");
    G4Random::setTheEngine(new CLHEP::RanecuEngine);
    check(run(*rm).at == 20, "a new engine without a seed: the streams go on");
    G4Random::setTheEngine(new Own);
    G4Random::setTheSeed(6);
    check(run(*rm).key == 6, "the seed of a program's own engine reaches the card");
    G4Random::setTheEngine(old);
    G4Random::setTheSeed(7);
    run(*rm);
  }
  check(run(*manager()).key == 7 && g_call.at == 10, "a second manager goes on where the first one stopped, if the program has a seed");

  auto rm = manager();
  const long pair[3] = {8, 9, 0}, single[2] = {8, 0};
  G4Random::setTheSeeds(pair);
  const Call two = run(*rm);
  G4UImanager::GetUIpointer()->ApplyCommand("/random/setSeeds 8 9");
  check(two.key == ((9ull << 32) | 8ull) && run(*rm) == two, "setTheSeeds gives both numbers to the card, as /random/setSeeds does");
  G4Random::setTheSeeds(single);
  const Call one = run(*rm);
  G4Random::setTheSeed(8);
  check(run(*rm) == one, "a list of one seed is that seed");
  rm->SetRandomSeed(8);
  check(run(*rm) == one, "G4RunManager::SetRandomSeed is the same seed");
  G4Random::setTheSeed(-8);
  check(run(*rm).key != one.key, "a negative seed is another one");
  g_seed_in_generator = 77;
  check(run(*rm).key == 77 && g_call.at == 0, "a seed given in GeneratePrimaries reaches the card");
  g_seed_in_generator = 0;
  rm->SetRandomSeed(12);
  rm.reset();
  check(run(*manager()) == none, "SetRandomSeed belongs to its manager");
  std::printf(g_fails == 0 ? "test_seed_calls: OK\n" : "test_seed_calls: %d FAILED\n", g_fails);
  return g_fails != 0;
}
