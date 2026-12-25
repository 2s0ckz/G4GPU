// P64: several beams in one process, and which of them gets the flat cascade pools. Through the engine.
//
// The pools take 1.4 GB from the tracks, so BeamOn builds them only for a beam that gains by them (docs/RISK.md V1126): the
// track arena is given back and made again in the middle of a process. What could go wrong there is a beam after it that
// counts differently, a second engine that starts without its memory, and a beam that is looked at only at its first event.
//
// The batch is the witness: it shrinks when the pools are built. On a card with no room for them the engine keeps the
// thread path and the choices cannot be seen. That is only accepted with less free memory than kEnough: when nobody asked for the
// pools at all, the test took it for a small card and passed (V1215).
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "g4/G4Element.hh"
#include "g4/G4NistManager.hh"
#include "g4/G4RunManager.hh"
#include "g4/G4SDManager.hh"
#include "g4/G4Solids.hh"
#include "g4/G4UserActions.hh"
#include "g4/QBBC.hh"

using namespace g4gpu;

namespace {

int g_fails = 0;
const char* g_block = "G4_WATER";
void Check(bool ok, const char* what) {
  std::printf("  %-5s %s\n", ok ? "ok:" : "FAIL:", what);
  if (!ok) { ++g_fails; }
}

class Block : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* world_l = new G4LogicalVolume(new G4Box("World", 200, 200, 200), nist->FindOrBuildMaterial("G4_AIR"), "World");
    auto* world = new G4PVPlacement(nullptr, G4ThreeVector(), world_l, "World", nullptr, false, 0);
    block_ = new G4LogicalVolume(new G4Box("Block", 100, 100, 100), nist->FindOrBuildMaterial(g_block), "Block");
    new G4PVPlacement(nullptr, G4ThreeVector(), block_, "Block", world_l, false, 0);
    return world;
  }
  void ConstructSDandField() override {
    auto* det = new G4MultiFunctionalDetector("BlockSD");
    det->RegisterPrimitive(new G4PSEnergyDeposit("edep"));
    SetSensitiveDetector(block_, det);
  }

 private:
  G4LogicalVolume* block_ = nullptr;
};

struct Shot {
  const char* particle;
  double mev;
};

class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  Gun() {
    gun_.SetParticleMomentumDirection(G4ThreeVector(0, 0, 1));
    gun_.SetParticlePosition(G4ThreeVector(0, 0, -150));
  }
  void GeneratePrimaries(G4Event* e) override {
    const Shot s = shot(e->GetEventID());
    gun_.SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle(s.particle));
    gun_.SetParticleEnergy(s.mev * MeV);
    gun_.GeneratePrimaryVertex(e);
  }
  std::function<Shot(int)> shot = [](int) { return Shot{"gamma", 6.0}; };

 private:
  G4ParticleGun gun_{1};
};

/// One engine. The registries are global, so the next one starts from empty ones, as g4builder's does.
struct Engine {
  G4RunManager* rm = new G4RunManager;
  Gun* gun = new Gun;
  int batch0 = 0;
  Engine() {
    rm->SetUserInitialization(new Block);
    rm->SetUserInitialization(new QBBC);
    rm->SetUserAction(gun);
    rm->Initialize();
    batch0 = batch();
  }
  ~Engine() {
    G4PVPlacement::Registry().clear();
    G4LogicalVolume::Registry().clear();
    G4Material::Registry().clear();
    G4Element::Registry().clear();
    G4SDManager::GetSDMpointer()->Reset();
    delete rm;
  }
  int batch() { return rm->GetEngine().batch(); }
  bool shrunk() { return batch() < batch0; }
  double share() { return double(batch()) / batch0; }  ///< of the tracks' memory that the pools have left
  double run(int n, std::function<Shot(int)> shot) {
    gun->shot = shot;
    rm->SetRandomSeed(7u);  // and the stream back to its start, so equal beams have equal showers
    std::vector<double> sum, sum_sq;
    rm->RunEvents(n, sum, sum_sq);
    return sum.empty() ? -1.0 : sum[0];
  }
};

std::size_t FreeBytes(std::size_t* total = nullptr) {
  std::size_t f = 0, t = 0;
  cudaMemGetInfo(&f, &t);
  if (total != nullptr) { *total = t; }
  return f;
}
Shot photon(int) { return {"gamma", 6.0}; }
Shot proton(int) { return {"proton", 200.0}; }

}  // namespace

int main() {
  std::printf("== several beams in one process ==\n\n");
  double ph[3], pr[3];
  int first = 0, second = 0;
  // Asked before the first engine takes its part. With so much there is room (12 GB Titan V), and protons without pools are a fault. What the pools need at the least was not measured.
  constexpr double kEnough = 10.0;  // GB
  std::size_t total_bytes = 0;
  const std::size_t free_bytes = FreeBytes(&total_bytes);
  bool room = true;
  {
    Engine e;
    first = e.batch0;
    ph[0] = e.run(200000, photon);
    Check(!e.shrunk(), "photons of 6 MeV leave the tracks their memory");
    pr[0] = e.run(20000, proton);
    room = e.shrunk();
    ph[1] = e.run(200000, photon);
  }
  {
    Engine e;
    second = e.batch0;
    pr[1] = e.run(20000, proton);
    ph[2] = e.run(200000, photon);
    pr[2] = e.run(20000, proton);
  }
  std::printf("  photons %.10g %.10g %.10g MeV, protons %.10g %.10g %.10g MeV; first batches %d and %d\n", ph[0], ph[1], ph[2],
              pr[0], pr[1], pr[2], first, second);
  Check(ph[0] > 0 && ph[1] == ph[0] && ph[2] == ph[0], "photons before, after and between protons deposit the same");
  Check(pr[0] > 0 && pr[1] == pr[0] && pr[2] == pr[0], "protons after photons, first, and again deposit the same");
  // Some memory stays with a process after its first engine, 2.5% of the batch on the Titan V; the pools would be 30%.
  Check(second > 0.9 * first, "a second engine has the first one's memory for its tracks");
  if (room) {
    Engine a;
    a.run(2000, [](int i) { return Shot{"proton", i < 1000 ? 5.0 : 20.0}; });
    Check(!a.shrunk(), "protons of 5 and 20 MeV: no pools");
    a.run(2000, [](int i) { return Shot{"proton", i < 1999 ? 5.0 : 200.0}; });
    Check(a.shrunk(), "protons of 5 MeV and the last of 200: pools");
  }
  if (room) {
    Engine a;
    a.run(2000, [](int i) { return Shot{i % 2 == 0 ? "pi+" : "pi-", 10.0}; });
    Check(!a.shrunk(), "pions of 10 MeV: no pools");
    a.run(2000, [](int i) { return Shot{i % 2 == 0 ? "pi+" : "pi-", 11.0}; });
    Check(a.shrunk(), "pions of 11 MeV: pools");
  }
  if (room) {
    Engine b;
    b.run(1000, [](int i) { return i == 999 ? proton(i) : photon(i); });
    Check(b.shrunk(), "999 photons and one proton: pools");
  }
  if (room) {
    // The way back: a run of more than ten batches of photons gives the pools back, a shorter one does not (V1215).
    const auto soft = [](int) { return Shot{"gamma", 1.0}; };
    double kept[2], back[2], again = 0;
    int many = 0, one = 0;
    {
      Engine a;
      a.run(20000, proton);
      many = 10 * a.batch() + 100000;
      one = a.batch0 / 100 * 95;
      a.run(200000, soft);
      Check(a.shrunk(), "a short run of photons after protons leaves the pools");
      const std::size_t beside = FreeBytes();
      const int narrow = a.batch();
      back[0] = a.run(many, soft);
      Check(a.batch() > 0.95 * a.batch0, "a long one gives them back, and the tracks have their memory again");
      // The stack stays raised, so the tracks may have what the pools had and not what was kept free for that stack. The primaries' array is longer, that is known.
      const double lost = static_cast<double>(beside) - static_cast<double>(FreeBytes()) - sizeof(Primary<double>) * static_cast<double>(a.batch() - narrow);
      std::printf("  free memory beside the pools %.0f MB, after the way back %.0f MB less than that, without the longer list of primaries\n", beside / 1e6, lost / 1e6);
      Check(lost < 50e6, "the tracks leave free what was free beside the pools");
      // Wider than a batch beside the pools: what was made for that batch would be written past its end.
      back[1] = a.run(one, soft);
      again = a.run(20000, proton);
      Check(a.shrunk(), "protons after that: pools again");
    }
    {
      Engine a;
      kept[0] = a.run(many, soft);
      kept[1] = a.run(one, soft);
    }
    std::printf("  photons of 1 MeV after the way back %.12g %.12g, in an engine without pools %.12g %.12g MeV; protons again %.12g\n", back[0], back[1], kept[0],
                kept[1], again);
    Check(kept[0] > 0 && std::fabs(back[0] / kept[0] - 1) < 1e-10 && std::fabs(back[1] / kept[1] - 1) < 1e-10, "the same dose as in an engine that never had pools");
    Check(again == pr[0], "protons after it as before it");
  }
  if (room) {
    // The unit for heavy targets has a pool of its own beside the others (docs/RISK.md V1025). A nucleon under 45 MeV makes no cascade, so for a beam of them
    // it is left out; whatever else can come, and a beam that nobody knows yet, has it.
    g_block = "G4_Pb";
    const auto slow = [](int) { return Shot{"neutron", 44.9}; };
    const auto one_faster = [](int i) { return Shot{"neutron", i < 1999 ? 44.9 : 45.1}; };
    double without, with, stays, dose[2], none, unknown;
    // What the pools leave where the unit is not asked for, and where it always is: without these two a rule that gives it to every beam, or to none, would look
    // like a card that has no room for it.
    {
      g_block = "G4_WATER";
      Engine a;
      a.run(2000, one_faster);
      Check(a.shrunk(), "neutrons on water: pools");
      none = a.share();
      g_block = "G4_Pb";
    }
    {
      Engine a;
      a.rm->GetEngine().PreparePools(nullptr, 0);
      unknown = a.share();
    }
    {
      Engine a;
      a.run(2000, slow);
      without = a.share();
      dose[0] = a.run(2000, one_faster);
      with = a.share();
      a.run(2000, slow);
      stays = a.share();
    }
    std::printf("  neutrons on lead: the tracks keep %.3f of their memory at 44.9 MeV, %.3f when the last has 45.1; %.3f on water, %.3f for a beam that nobody knows\n", without, with, none, unknown);
    if (unknown > 0.95 * none) {
      std::printf("  NOT CHECKED: no pool for the heavy targets; %.1f GB of %.1f were free, and %.1f are enough. Which beam gets it cannot be seen\n", free_bytes / 1e9, total_bytes / 1e9, kEnough);
      Check(free_bytes / 1e9 < kEnough, "the heavy targets not checked for want of room");
    } else {
      const double half = 0.5 * (none + unknown);
      const auto has = [&](double share) { return share < half; };
      Check(without < 1 && !has(without), "neutrons of 44.9 MeV on lead: pools, but not the heavy targets'");
      Check(has(with), "one of 45.1 MeV after them: the heavy targets' pool as well");
      Check(has(stays), "44.9 MeV after 45.1: they stay");
      {
        Engine a;
        dose[1] = a.run(2000, one_faster);
        Check(has(a.share()), "one neutron in 2,000 of 45.1 MeV: the heavy targets' pool from the start");
      }
      Check(dose[0] > 0 && std::fabs(dose[1] / dose[0] - 1) < 1e-12, "the same dose whether it was made at once or on the way");
      for (const char* p : {"pi+", "alpha", "kaon-"}) {
        Engine a;
        a.run(2000, [p](int) { return Shot{p, 40.0}; });
        Check(has(a.share()), (std::string(p) + " of 40 MeV: the heavy targets' pool").c_str());
      }
    }
  }
  if (!room) {
    const double free_gb = free_bytes / 1e9;
    std::printf("  NOT CHECKED: no pools for protons of 200 MeV; %.1f GB of %.1f were free, and %.1f are enough. Which beam gets them cannot be seen\n", free_gb, total_bytes / 1e9, kEnough);
    Check(free_gb < kEnough, "not checked for want of room");
  }
  std::printf("\n%s (%d failures)\n", g_fails == 0 ? "PASSED" : "FAILED", g_fails);
  return g_fails == 0 ? 0 : 1;
}
