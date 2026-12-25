// THE SUMS THAT ARE NOT "ONE BY EVENT AND SCORER", under both schedulers: the deposit in each voxel over the whole run and the energy
// that neutrinos carry away. test_rare_shower and test_seat_service compare events' doses only, so a deposit added twice to a voxel, or a
// neutrino booked by a step and again when that step is taken again, went unseen (docs/RISK.md V1007).
//
// One beam of seven species, reactions on, in a phantom of voxels with a lead block behind it. The two-copy loop first; then the seats with
// their full table, with one seat a step for children (every step that makes two is taken again), with a table of 300 seats, where a
// captain has to work, and with so many reactions started that most find no place for their products and are made again (V1015). Each must give the two-copy loop's voxels, doses, neutrinos and refusals.
//
//   test_seat_scores [events] [-wrong]
//
// `-wrong` moves the voxel with the largest sum by a millionth after the first run: every comparison must then fail. A neutrino booked
// twice is a loss of tests/test_seat_ledger.cu (number 30).
//
// A user's own StepHook is the third such sum. It needs the kernels compiled for it: tests/test_custom_hook.cu and
// tests/test_voxel_scoring.cu check from inside one run that the hook saw every step once, so they are run with
// G4GPU_SCHED=seats G4GPU_SEATS_HADRONS=1.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "g4/G4NistManager.hh"
#include "g4/G4RunManager.hh"
#include "scenes/scene_registry.hh"

using namespace g4gpu;

namespace {

constexpr int kXY = 12, kZ = 24;  ///< cells of 5 mm

class Phantom : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    G4Material* const air = nist->FindOrBuildMaterial("G4_AIR");
    G4Material* const water = nist->FindOrBuildMaterial("G4_WATER");
    G4Material* const bone = nist->FindOrBuildMaterial("G4_BONE_COMPACT_ICRU");
    G4Material* const lead = nist->FindOrBuildMaterial("G4_Pb");
    auto* world = new G4LogicalVolume(new G4Box("World", 20 * cm, 20 * cm, 20 * cm), air, "World");
    auto* placed = new G4PVPlacement(nullptr, G4ThreeVector(), world, "World", nullptr, false, 0);
    auto* grid = new G4VoxelGrid("Phantom", kXY * 2.5, kXY * 2.5, kZ * 2.5, kXY, kXY, kZ);
    for (int k = 0; k < kZ; ++k) {
      for (int j = 0; j < kXY; ++j) {
        for (int i = 0; i < kXY; ++i) { grid->SetCell(i, j, k, static_cast<short>((i + j + k) % 3 == 0 ? 1 : 0)); }
      }
    }
    grid->SetCellMaterials({water, bone});
    grid_ = new G4LogicalVolume(grid, water, "Phantom");
    new G4PVPlacement(nullptr, G4ThreeVector(), grid_, "Phantom", world, false, 0);
    block_ = new G4LogicalVolume(new G4Box("Lead", 5 * cm, 5 * cm, 2 * cm), lead, "Lead");
    new G4PVPlacement(nullptr, G4ThreeVector(0, 0, 9 * cm), block_, "Lead", world, false, 0);
    return placed;
  }
  void ConstructSDandField() override {
    auto* cells = new G4MultiFunctionalDetector("PhantomSD");
    cells->RegisterPrimitive(new G4PSEnergyDeposit3D("cells"));
    SetSensitiveDetector(grid_, cells);
    auto* det = new G4MultiFunctionalDetector("LeadSD");
    det->RegisterPrimitive(new G4PSEnergyDeposit("edep"));
    SetSensitiveDetector(block_, det);
  }

 private:
  G4LogicalVolume *grid_ = nullptr, *block_ = nullptr;
};

struct Keep final : host::EventSink {
  std::vector<double> dose;
  void Event(int, const double* s, int n) override { dose.insert(dose.end(), s, s + n); }
};

void Set(const char* name, const char* value) { _putenv_s(name, value); }

/// How many of the entries differ by more than rounding, and the largest relative difference.
int Off(const std::vector<double>& a, const std::vector<double>& b, double* worst) {
  *worst = 0;
  if (a.size() != b.size()) { return -1; }
  int off = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double m = std::fmax(std::fabs(a[i]), std::fabs(b[i]));
    const double r = m > 0 ? std::fabs(a[i] - b[i]) / m : 0;
    *worst = std::fmax(*worst, r);
    off += (r > 1e-9) ? 1 : 0;
  }
  return off;
}

}  // namespace

int main(int argc, char** argv) {
  int n = 60000;
  bool wrong = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "-wrong") == 0) {
      wrong = true;
    } else {
      n = std::atoi(argv[i]);
    }
  }
  auto* rm = new G4RunManager;
  if (!scenes::Install("B1", rm)) {
    std::printf("the scene B1 is not in this program: link src/scenes/scene_b1.cu\n");
    return 1;
  }  // its gun and its cut; the geometry is replaced below
  rm->SetUserInitialization(new Phantom);
  rm->Initialize();
  auto& engine = rm->GetEngine();

  struct Beam {
    ParticleType type;
    double mev;
  };
  // Most pions and muons stop in the phantom and book their neutrinos there. The kaon is for the step that is taken again: only a
  // decay with two more children than the neutrino, K+ to pi0 and a lepton, asks for more than the one seat of the third way.
  const Beam beams[] = {{ParticleType::kPionPlus, 40}, {ParticleType::kPionMinus, 40}, {ParticleType::kMuonPlus, 30},
                        {ParticleType::kGamma, 20},    {ParticleType::kProton, 150},   {ParticleType::kNeutron, 60},
                        {ParticleType::kKaonPlus, 60}};
  std::vector<Primary<double>> prim(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    Primary<double>& p = prim[static_cast<std::size_t>(i)];
    p.pos = Vec3<double>{50.0 * ((i % 97) / 97.0 - 0.5), 50.0 * ((i % 89) / 89.0 - 0.5), -90.0};
    p.dir = Vec3<double>{0, 0, 1};
    p.particle = beams[i % 7].type;
    p.ekin = beams[i % 7].mev;
  }

  struct Way {
    const char *name, *sched, *grant, *seats;
    const char* guess = "0";  ///< places a reaction is expected to need
  };
  const Way ways[] = {{"two copies", "old", "0", "0"},
                      {"seats, full table", "seats", "0", "0"},
                      {"seats, one a step for children", "seats", "1", "0"},
                      {"seats, a table of 300", "seats", "0", "300"},
                      {"seats, reactions that find no place", "seats", "0", "0", "1"}};
  Set("G4GPU_SEATS_HADRONS", "1");
  int bad = 0;
  std::vector<double> dose, cells;
  host::RunStats first{};
  for (const Way& way : ways) {
    Set("G4GPU_SCHED", way.sched);
    Set("G4GPU_SEATS_GRANT", way.grant);
    Set("G4GPU_SEATS", way.seats);
    Set("G4GPU_SEATS_ROOM_GUESS", way.guess);
    Keep keep;
    std::vector<double> sum, sq;
    const auto st = engine.BeamOn(n, prim.data(), 51u, sum, sq, vis::TrajectoryBuffer{}, &keep, 0);
    const std::vector<double> voxels = engine.voxel_scores();
    double in_cells = 0;
    int hit = 0;
    for (double v : voxels) {
      in_cells += v;
      hit += v > 0 ? 1 : 0;
    }
    std::printf("\n%s: %.0f ms, %lld steps; %.10g MeV in %d of %zu voxels; %lld neutrinos with %.12g MeV\n", way.name, st.milliseconds,
                st.track_steps, in_cells, hit, voxels.size(), st.carried_away_n, st.carried_away_total);
    if (dose.empty()) {
      dose = keep.dose;
      cells = voxels;
      first = st;
      // The voxels hold what the events hold, and enough was made for a comparison to mean something.
      double in_events = 0;
      for (std::size_t i = 0; i < dose.size(); i += sum.size()) { in_events += dose[i]; }
      if (hit < static_cast<int>(voxels.size()) / 2 || st.carried_away_n < n / 6 || dose.empty()
          || !(std::fabs(in_events / in_cells - 1) < 1e-9)) {
        std::printf("  FAIL: too little to compare, or the voxels (%.12g) and the events (%.12g) disagree\n", in_cells, in_events);
        ++bad;
      }
      if (wrong) { *std::max_element(cells.begin(), cells.end()) *= 1 + 1e-6; }
      continue;
    }
    double worst_dose, worst_cell;
    const int off_dose = Off(dose, keep.dose, &worst_dose), off_cell = Off(cells, voxels, &worst_cell);
    const double nu = std::fabs(st.carried_away_total / first.carried_away_total - 1);
    bool same = off_dose == 0 && off_cell == 0 && nu < 1e-9 && st.carried_away_n == first.carried_away_n
                && st.track_steps == first.track_steps && st.abandoned == 0;
    for (int t = 0; t < static_cast<int>(ParticleType::kNumTypes); ++t) {
      same = same && st.carried_by_species[t] == first.carried_by_species[t];
    }
    std::printf("   against two copies: %d doses beyond 1e-9 (worst %.2g), %d voxels (worst %.2g), neutrinos' energy %.2g, their "
                "number %+lld%s\n",
                off_dose, worst_dose, off_cell, worst_cell, nu, st.carried_away_n - first.carried_away_n, same ? "" : "  FAIL");
    bad += same ? 0 : 1;
    if (way.guess[0] != '0') {
      std::printf("   %lld reactions were made again because their products found no place%s\n", st.reactions_redone, st.reactions_redone > 100 ? "" : "  FAIL: too few");
      bad += st.reactions_redone > 100 ? 0 : 1;
    }
  }
  std::printf("\ntest_seat_scores: %s\n", bad == 0 ? "all passed" : "FAILED");
  return bad == 0 ? 0 : 1;
}
