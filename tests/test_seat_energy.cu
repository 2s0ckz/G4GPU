// THE ENERGY OF EVERY EVENT, under the seat scheduler: what the ledger of tracks cannot prove (docs/RISK.md V1004). A track
// counted as ended while it still had energy leaves every count right. So each step of a small run is recorded and
//
//   primary's kinetic energy + 2 m for a primary e+ = deposits + what left the world + 2 m for each e+ among that
//
// must hold event by event. Nuclear reactions are off: they have binding energies in the balance. Pair production
// needs no term: its e+ either annihilates, which gives the 2 m back, or leaves and is counted.
//
// EVERY volume is scored: a step's deposit is computed only where a scorer asks for it. With B1, which scores
// one volume, half of the energy was "missing" with nothing lost.
//
//   test_seat_energy [events]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "core/units.cuh"
#include "g4/G4RunManager.hh"
#include "scenes/scene_registry.hh"

using namespace g4gpu;

namespace {
void Set(const char* name, const char* value) { _putenv_s(name, value); }

/// Water with a lead block in it, in air.
class Block : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    const char* const name[3] = {"World", "Water", "Lead"};
    const char* const material[3] = {"G4_AIR", "G4_WATER", "G4_Pb"};
    const double half[3][2] = {{12 * cm, 18 * cm}, {10 * cm, 14 * cm}, {4 * cm, 1 * cm}};
    G4VPhysicalVolume* placed[3] = {};
    for (int i = 0; i < 3; ++i) {
      volume_[i] = new G4LogicalVolume(new G4Box(name[i], half[i][0], half[i][0], half[i][1]),
                                       nist->FindOrBuildMaterial(material[i]), name[i]);
      placed[i] = new G4PVPlacement(nullptr, G4ThreeVector(), volume_[i], name[i], i > 0 ? volume_[i - 1] : nullptr, false,
                                    0, true);
    }
    return placed[0];
  }
  void ConstructSDandField() override {
    for (G4LogicalVolume* v : volume_) {
      auto* det = new G4MultiFunctionalDetector(v->GetName() + "SD");
      det->RegisterPrimitive(new G4PSEnergyDeposit("edep"));
      SetSensitiveDetector(v, det);
    }
  }

 private:
  G4LogicalVolume* volume_[3] = {};
};
}  // namespace

int main(int argc, char** argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : 3000;
  for (const char* v : {"G4GPU_PHOTON_NUCLEAR", "G4GPU_ELECTRO_NUCLEAR", "G4GPU_MUON_NUCLEAR"}) { Set(v, "0"); }
  Set("G4GPU_SCHED", "seats");
  auto* rm = new G4RunManager;
  if (!scenes::Install("B1", rm)) {
    std::printf("the scene B1 is not in this program: link src/scenes/scene_b1.cu\n");
    return 1;
  }  // its gun and its cut; the geometry is replaced below
  rm->SetUserInitialization(new Block);
  rm->Initialize();
  auto& engine = rm->GetEngine();

  std::vector<Primary<double>> prim(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) {
    Primary<double>& p = prim[static_cast<std::size_t>(i)];
    p.pos = Vec3<double>{160.0 * ((i % 97) / 97.0 - 0.5), 160.0 * ((i % 89) / 89.0 - 0.5), -150.0};
    p.dir = Vec3<double>{0, 0, 1};
    p.particle = i % 3 == 0 ? ParticleType::kGamma : (i % 3 == 1 ? ParticleType::kElectron : ParticleType::kPositron);
    p.ekin = i % 2 == 0 ? 6.0 : 100.0;
  }
  constexpr int kPlaces = 1 << 23;  // 104 bytes each
  StepRecord<double>* d_rec = nullptr;
  int* d_n = nullptr;
  G4GPU_CUDA_CHECK(cudaMalloc(&d_rec, sizeof(StepRecord<double>) * kPlaces));
  G4GPU_CUDA_CHECK(cudaMalloc(&d_n, 2 * sizeof(int)));
  StepTap<double> tap;
  tap.records = d_rec;
  tap.count = d_n;
  tap.overflow = d_n + 1;
  tap.capacity = kPlaces;
  engine.SetStepHook(tap);

  struct Way {
    const char* name;
    const char* flow;
    const char* grant;
    const char* seats;
  };
  const Way ways[] = {{"flowing", "1", "0", "0"},
                      {"in place", "0", "0", "0"},
                      {"one seat a step for children", "1", "1", "0"},
                      {"a table of 1,000 seats", "1", "0", "1000"}};
  const double two_m = 2 * units::electron_mass_c2<double>();
  int bad = 0;
  std::vector<StepRecord<double>> rec;
  for (const Way& way : ways) {
    Set("G4GPU_SEATS_FLOW", way.flow);
    Set("G4GPU_SEATS_GRANT", way.grant);
    Set("G4GPU_SEATS", way.seats);
    G4GPU_CUDA_CHECK(cudaMemset(d_n, 0, 2 * sizeof(int)));
    std::vector<double> sum, sq;
    const auto st = engine.BeamOn(n, prim.data(), 16777216u * 53u, sum, sq, vis::TrajectoryBuffer{}, nullptr, 0);
    int count[2] = {};
    G4GPU_CUDA_CHECK(cudaMemcpy(count, d_n, sizeof count, cudaMemcpyDeviceToHost));
    if (count[1] > 0 || count[0] != st.track_steps) {
      std::printf("%s: %d steps recorded, %d lost, %lld taken\n", way.name, count[0], count[1], st.track_steps);
      ++bad;
      continue;
    }
    rec.resize(static_cast<std::size_t>(count[0]));
    G4GPU_CUDA_CHECK(cudaMemcpy(rec.data(), d_rec, sizeof(StepRecord<double>) * rec.size(), cudaMemcpyDeviceToHost));
    std::vector<double> out(static_cast<std::size_t>(n), 0.0);
    double left = 0;
    int other_word = 0;
    for (const StepRecord<double>& r : rec) {
      double e = r.edep;
      // By the volume and not by fWorldBoundary: step_lepton ends an e- or e+ that has left with fStopAndKill. Its e+ also
      // makes its two photons there; those start outside, and what left is counted once, with the e+.
      if (r.volume_post == geom::kOutsideWorld && r.volume_pre != geom::kOutsideWorld) {
        other_word += r.status != static_cast<int>(StepStatus::fWorldBoundary) ? 1 : 0;
        const double away = r.ekin_post + (r.species == static_cast<int>(ParticleType::kPositron) ? two_m : 0.0);
        e += away;
        left += away;
      }
      out[static_cast<std::size_t>(r.event)] += e;
    }
    int off = 0, first = -1;
    double worst = 0, in_all = 0, missing = 0;
    for (int i = 0; i < n; ++i) {
      const Primary<double>& p = prim[static_cast<std::size_t>(i)];
      const double in = p.ekin + (p.particle == ParticleType::kPositron ? two_m : 0.0);
      const double gap = in - out[static_cast<std::size_t>(i)];
      in_all += in;
      worst = std::fmax(worst, std::fabs(gap));
      if (std::fabs(gap) > 1e-6) {  // MeV; the sums have some thousand terms of at most 100
        ++off;
        missing += gap;
        if (first < 0) { first = i; }
      }
    }
    std::printf("%s: %d steps, %.6g MeV in, %.6g left the world (%d tracks without the word for it); worst event %.3g MeV",
                way.name, count[0], in_all, left, other_word, worst);
    if (off > 0) {
      std::printf("; energy is missing: %.6g MeV in %d events, the first %d", missing, off, first);
      ++bad;
    }
    std::printf("\n");
    int shown = 0;
    for (const StepRecord<double>& r : rec) {  // the first event that does not balance
      if (first < 0 || &way != &ways[0] || r.event != first || ++shown > 60) { continue; }
      std::printf("  species %d track %u step %u volume %d to %d: %.6g to %.6g MeV, deposit %.6g, %d children, status %d, process %d\n",
                  r.species, r.track_key, r.step_index, r.volume_pre, r.volume_post, r.ekin_pre, r.ekin_post, r.edep,
                  r.n_secondaries, r.status, r.process);
    }
    // An empty comparison proves nothing.
    if (left <= 0 || left > 0.99 * in_all) { ++bad; }
  }
  std::printf("test_seat_energy: %s\n", bad == 0 ? "all passed" : "FAILED");
  return bad == 0 ? 0 : 1;
}
