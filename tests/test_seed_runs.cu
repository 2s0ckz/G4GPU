// P64: which runs share showers, asked of the engine event by event (docs/RISK.md V1122).
//
// Every event of every run starts at one point with one energy, so two events with one random stream
// deposit the same energy in each of twenty 5 mm slices of a slab: these twenty numbers are the shower's
// fingerprint. Compared to 1e-11, because the order in which a shower's deposits are summed on the
// card is not fixed. Only a shower with energy in three slices or more has one. The front and the back half
// alone were not enough (the first run on a card): a pair that stops in one half leaves 6 - 2 m = 4.978
// MeV there, one annihilation photon absorbed in the other leaves 0.511, and no random number is in either.
// Ten events of a million were like that and made 28 pairs. Through 5 mm the pair's track is cut at a random place.
//
//   1. 101 seeds, 1 to 101, 10,000 events each: no fingerprint of one seed in another - the hundred
//      consecutive pairs and all the others.  PASS: 0 shared. Control: the same seed 5,000 events
//      further on shares exactly the showers of the 5,000 both runs hold.
//   2. One run of 20,000 events is two /run/beamOn of 10,000, event by event.  PASS: all 20,000.
//      A second seed instead of the second beamOn: PASS: none shared.
//   3. The end of the 32-bit position: 2^32 primaries into the stream. A run across it is the run up
//      to it and the run from it.  PASS: event by event. And its events past the end are not the
//      stream's first ones again.  PASS: 0 shared.
//   4. The two numbers of /random/setSeeds: (1, 5) and (1, 6) share nothing.  PASS: 0 shared.
//
// Built against the engine of before P64 it is 1, 3 and 4 that fail; the numbers are in V1122.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "g4/G4NistManager.hh"
#include "g4/G4RunManager.hh"
#include "g4/G4SDManager.hh"
#include "g4/G4Solids.hh"
#include "g4/G4UserActions.hh"

using namespace g4gpu;

namespace {

int g_fails = 0;
void Check(bool ok, const char* what) {
  std::printf("  %-5s %s\n", ok ? "ok:" : "FAIL:", what);
  if (!ok) { ++g_fails; }
}

constexpr int kSlices = 20;

class Slices : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* water = nist->FindOrBuildMaterial("G4_WATER");
    auto* world_l = new G4LogicalVolume(new G4Box("World", 200, 200, 200),
                                        nist->FindOrBuildMaterial("G4_AIR"), "World");
    auto* world = new G4PVPlacement(nullptr, G4ThreeVector(), world_l, "World", nullptr, false, 0);
    for (int h = 0; h < kSlices; ++h) {
      const std::string name = "Slice" + std::to_string(h);
      slice_[h] = new G4LogicalVolume(new G4Box(name, 100, 100, 2.5), water, name);
      new G4PVPlacement(nullptr, G4ThreeVector(0, 0, -47.5 + 5.0 * h), slice_[h], name, world_l, false, 0);
    }
    return world;
  }
  void ConstructSDandField() override {
    for (int h = 0; h < kSlices; ++h) {
      auto* det = new G4MultiFunctionalDetector("SD" + std::to_string(h));
      det->RegisterPrimitive(new G4PSEnergyDeposit("edep"));
      SetSensitiveDetector(slice_[h], det);
    }
  }

 private:
  G4LogicalVolume* slice_[kSlices] = {};
};

class FixedGun : public G4VUserPrimaryGeneratorAction {
 public:
  FixedGun() {
    gun_ = new G4ParticleGun(1);
    gun_->SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle("gamma"));
    gun_->SetParticleMomentumDirection(G4ThreeVector(0, 0, 1));
    gun_->SetParticleEnergy(6.0 * MeV);
    gun_->SetParticlePosition(G4ThreeVector(0, 0, -150));
    if (G4RunManager::Instance() != nullptr) { G4RunManager::Instance()->SetGun(gun_); }
  }
  ~FixedGun() override { delete gun_; }
  void GeneratePrimaries(G4Event* e) override { gun_->GeneratePrimaryVertex(e); }

 private:
  G4ParticleGun* gun_ = nullptr;
};

struct Shower {
  double e[kSlices];
  int hit() const { return static_cast<int>(std::count_if(e, e + kSlices, [](double x) { return x > 0; })); }
  bool usable() const { return hit() >= 3; }
  double key() const { return *std::find_if(e, e + kSlices - 1, [](double x) { return x > 0; }); }
};
bool same(double a, double b) { return std::fabs(a - b) <= 1e-11 * (std::fabs(a) + std::fabs(b)); }
bool same(const Shower& a, const Shower& b) {
  for (int h = 0; h < kSlices; ++h) {
    if (!same(a.e[h], b.e[h])) { return false; }
  }
  return true;
}

struct Keep : host::EventSink {
  std::vector<Shower> v;
  void Event(int, const double* s, int n) override {
    if (n != kSlices) { std::printf("FAIL: %d scores an event, not %d\n", n, kSlices); std::exit(1); }
    v.emplace_back();
    std::copy(s, s + kSlices, v.back().e);
  }
};

/// The runs, through the engine itself, so that a stream position of 4e9 costs nothing.
std::vector<Shower> run(G4RunManager* rm, unsigned long long seed, long long position, int n) {
  Primary<G4double> p;
  p.pos = {0, 0, -150};
  p.dir = {0, 0, 1};
  p.ekin = 6.0;
  p.particle = ParticleType::kGamma;
  const std::vector<Primary<G4double>> prim(static_cast<std::size_t>(n), p);
  std::vector<double> sum, sum_sq;
  Keep keep;
  rm->GetEngine().BeamOn(n, prim.data(), seed, sum, sum_sq, {}, &keep, position);
  return keep.v;
}

/// Showers with energy in three slices: the ones a fingerprint tells apart.
long long usable(const std::vector<Shower>& v) {
  return std::count_if(v.begin(), v.end(), [](const Shower& s) { return s.usable(); });
}

/// How many usable showers of any run are also in another run, over all pairs of runs.
long long shared(const std::vector<std::vector<Shower>>& runs) {
  struct Tag { Shower s; int run; };
  std::vector<Tag> all;
  for (std::size_t r = 0; r < runs.size(); ++r) {
    for (const Shower& s : runs[r]) {
      if (s.usable()) { all.push_back(Tag{s, static_cast<int>(r)}); }
    }
  }
  std::sort(all.begin(), all.end(), [](const Tag& a, const Tag& b) { return a.s.key() < b.s.key(); });
  long long n = 0;
  for (std::size_t i = 0; i < all.size(); ++i) {
    for (std::size_t j = i + 1; j < all.size() && same(all[i].s.key(), all[j].s.key()); ++j) {
      if (all[i].run != all[j].run && same(all[i].s, all[j].s)) { ++n; }
    }
  }
  return n;
}

long long equal_events(const std::vector<Shower>& a, std::size_t from, const std::vector<Shower>& b) {
  long long n = 0;
  for (std::size_t i = 0; i < b.size() && from + i < a.size(); ++i) { n += same(a[from + i], b[i]); }
  return n;
}

}  // namespace

int main() {
  std::printf("== which runs share showers ==\n");
  auto* rm = new G4RunManager;
  rm->SetUserInitialization(new Slices);
  rm->SetUserAction(new FixedGun);
  rm->Initialize();
  constexpr int kN = 10000;
  char msg[200];

  std::vector<std::vector<Shower>> runs;
  for (unsigned s = 1; s <= 101; ++s) { runs.push_back(run(rm, s, 0, kN)); }
  long long n = shared(runs), u = 0;
  for (const auto& r : runs) { u += usable(r); }
  std::snprintf(msg, sizeof msg, "1. seeds 1 to 101: %lld showers shared of %lld told apart", n, u);
  Check(n == 0 && u > 101 * 300, msg);
  const std::vector<Shower> on = run(rm, 1, kN / 2, kN);
  const std::vector<Shower> tail(runs[0].begin() + kN / 2, runs[0].end());
  n = shared({runs[0], on});
  std::snprintf(msg, sizeof msg, "   control, seed 1 from event 5000: %lld shared, %lld expected", n,
                usable(tail));
  Check(n == usable(tail) && n > 200, msg);

  const std::vector<Shower> whole = run(rm, 7, 0, 2 * kN);
  const std::vector<Shower> first = run(rm, 7, 0, kN), second = run(rm, 7, kN, kN);
  n = equal_events(whole, 0, first) + equal_events(whole, kN, second);
  std::snprintf(msg, sizeof msg, "2. two beamOns are one long run: %lld of %d events", n, 2 * kN);
  Check(n == 2 * kN, msg);
  n = shared({first, second});
  std::snprintf(msg, sizeof msg, "   and share %lld showers with each other", n);
  Check(n == 0, msg);
  n = shared({whole, run(rm, 8, 0, kN)});
  std::snprintf(msg, sizeof msg, "   a second seed shares %lld with the long run", n);
  Check(n == 0, msg);

  constexpr long long kEnd = 0x100000000ll;
  const std::vector<Shower> across = run(rm, 7, kEnd - kN / 2, kN);
  n = equal_events(across, 0, run(rm, 7, kEnd - kN / 2, kN / 2))
      + equal_events(across, kN / 2, run(rm, 7, kEnd, kN / 2));
  std::snprintf(msg, sizeof msg, "3. a run across 2^32 is its two halves: %lld of %d events", n, kN);
  Check(n == kN, msg);
  n = shared({first, run(rm, 7, kEnd, kN)});
  std::snprintf(msg, sizeof msg, "   past 2^32: %lld of the stream's first showers again", n);
  Check(n == 0, msg);

  n = shared({run(rm, 1ull | (5ull << 32), 0, kN), run(rm, 1ull | (6ull << 32), 0, kN), runs[0]});
  std::snprintf(msg, sizeof msg, "4. seeds (1, 5), (1, 6) and (1, 0): %lld shared", n);
  Check(n == 0, msg);

  std::printf("%s (%d failures)\n", g_fails ? "FAILED" : "ALL PASS", g_fails);
  return g_fails ? 1 : 0;
}
