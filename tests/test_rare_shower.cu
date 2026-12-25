// A cheap mixed beam over eight materials in which one primary in 100,000 is a 10 GeV electron into a small
// lead block: the run that no batch size and no pool per event fits, because either is wrong for one of the
// two. It must finish at the default settings, and give every event the same dose with a table of one
// hundredth of the seats and with one seat a step for children. docs/RISK.md V1000, V1004.
//
//   test_rare_shower [events] [-old] [-rare N] [-gev E] [-way K]
//
// `-way K`: only the K-th of the three tables, from 0, for tests/test_seat_ledger.cu.
// `-old` runs the two-copy loop at its default settings instead, for the comparison.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "g4/G4RunManager.hh"
#include "scenes/scene_registry.hh"

using namespace g4gpu;

namespace {

constexpr int kBlocks = 8;
const char* const kMaterial[kBlocks] = {"G4_WATER", "G4_BONE_COMPACT_ICRU", "G4_Al", "G4_Si",
                                        "G4_Fe",    "G4_Cu",                "G4_LUNG_ICRP", "G4_Pb"};

/// Eight cubes of 5 cm in a row along x, one of each material, each scored.
class Row : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* world = new G4LogicalVolume(new G4Box("World", 40 * cm, 10 * cm, 10 * cm),
                                      nist->FindOrBuildMaterial("G4_AIR"), "World");
    auto* placed = new G4PVPlacement(nullptr, G4ThreeVector(), world, "World", nullptr, false, 0, true);
    for (int i = 0; i < kBlocks; ++i) {
      block_[i] = new G4LogicalVolume(new G4Box(kMaterial[i], 2.5 * cm, 2.5 * cm, 2.5 * cm),
                                      nist->FindOrBuildMaterial(kMaterial[i]), kMaterial[i]);
      new G4PVPlacement(nullptr, G4ThreeVector((i - 3.5) * 8 * cm, 0, 0), block_[i], kMaterial[i], world,
                        false, 0, true);
    }
    return placed;
  }
  void ConstructSDandField() override {
    for (int i = 0; i < kBlocks; ++i) {
      auto* det = new G4MultiFunctionalDetector(G4String(kMaterial[i]) + "SD");
      det->RegisterPrimitive(new G4PSEnergyDeposit("edep"));
      SetSensitiveDetector(block_[i], det);
    }
  }

 private:
  G4LogicalVolume* block_[kBlocks] = {};
};

struct Keep final : host::EventSink {
  std::vector<double> dose;
  void Event(int, const double* s, int n) override { dose.insert(dose.end(), s, s + n); }
};

void Set(const char* name, const char* value) { _putenv_s(name, value); }

}  // namespace

int main(int argc, char** argv) {
  int n = 1000000, rare = 100000;
  double gev = 10;
  int only = -1;
  bool old = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "-old") == 0) {
      old = true;
    } else if (std::strcmp(argv[i], "-rare") == 0 && i + 1 < argc) {
      rare = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "-gev") == 0 && i + 1 < argc) {
      gev = std::atof(argv[++i]);
    } else if (std::strcmp(argv[i], "-way") == 0 && i + 1 < argc) {
      only = std::atoi(argv[++i]);
    } else {
      n = std::atoi(argv[i]);
    }
  }
  auto* rm = new G4RunManager;
  if (!scenes::Install("B1", rm)) {
    std::printf("the scene B1 is not in this program: link src/scenes/scene_b1.cu\n");
    return 1;
  }  // its gun and its cut; the geometry is replaced below
  rm->SetUserInitialization(new Row);
  rm->Initialize();
  auto& engine = rm->GetEngine();

  std::vector<Primary<double>> prim(static_cast<std::size_t>(n));
  int showers = 0;
  for (int i = 0; i < n; ++i) {
    Primary<double>& p = prim[static_cast<std::size_t>(i)];
    const bool big = i % rare == rare / 2;
    const int b = big ? kBlocks - 1 : i % kBlocks;
    p.pos = Vec3<double>{(b - 3.5) * 80.0 + 40.0 * ((i % 97) / 97.0 - 0.5), 40.0 * ((i % 89) / 89.0 - 0.5), -90.0};
    p.dir = Vec3<double>{0, 0, 1};
    p.particle = big || i % 3 == 1 ? ParticleType::kElectron
                                   : (i % 3 == 2 ? ParticleType::kPositron : ParticleType::kGamma);
    p.ekin = big ? gev * 1000.0 : 0.5 + (i % 11) * 0.5;
    showers += big ? 1 : 0;
  }
  struct Way {
    const char* name;
    const char* sched;
    const char* fraction;
    const char* grant;
  };
  const Way ways[] = {{"full table", "seats", "1", "0"},
                      {"one hundredth of the seats", "seats", "0.01", "0"},
                      {"one seat a step for children", "seats", "1", "1"}};
  const Way two_copies = {"two copies, defaults", "", "1", "0"};
  const int n_ways = old ? 1 : 3;
  // A 10 GeV shower in lead makes photo- and electro-nuclear reactions, and what they send on reacts again: the seats need the hadrons' way, which is off by default.
  Set("G4GPU_SEATS_HADRONS", "1");
  std::vector<double> first;
  int bad = 0;
  for (int w = 0; w < n_ways; ++w) {
    if (only >= 0 && w != only) { continue; }
    const Way& way = old ? two_copies : ways[w];
    Set("G4GPU_SCHED", way.sched);
    Set("G4GPU_SEAT_FRACTION", way.fraction);
    Set("G4GPU_SEATS_GRANT", way.grant);
    Keep keep;
    std::vector<double> sum, sq;
    const auto st = engine.BeamOn(n, prim.data(), 16777216u * 51u, sum, sq, vis::TrajectoryBuffer{}, &keep, 0);
    std::printf("\n%s: %d events, %d of %g GeV, %.0f ms, %lld steps, %lld tracks abandoned\n   MeV:", way.name, n,
                showers, gev, st.milliseconds, st.track_steps, st.abandoned);
    for (double s : sum) { std::printf(" %.10g", s); }
    std::printf("\n");
    if (st.abandoned > 0) { ++bad; }
    if (first.empty()) {
      first = keep.dose;
      continue;
    }
    int off = 0, at = -1;
    double worst = 0;
    for (std::size_t i = 0; i < first.size(); ++i) {
      const double m = std::fmax(std::fabs(first[i]), std::fabs(keep.dose[i]));
      const double r = m > 0 ? std::fabs(first[i] - keep.dose[i]) / m : 0;
      worst = std::fmax(worst, r);
      if (r > 1e-9) {
        ++off;
        if (at < 0) { at = static_cast<int>(i / kBlocks); }
      }
    }
    std::printf("   against the full table: worst difference %.3g, %d doses beyond 1e-9 (first event %d)\n", worst,
                off, at);
    if (off > 0 || keep.dose.size() != first.size()) { ++bad; }
  }
  std::printf("test_rare_shower: %s\n", bad == 0 ? "all passed" : "FAILED");
  return bad == 0 ? 0 : 1;
}
