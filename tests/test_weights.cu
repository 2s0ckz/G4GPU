// The weight of a primary: what the scorers, their squares, a filter and the stepping action make of it (docs/RISK.md V1202). Host only.
//
// In the engine's place stands a table: primary i leaves an energy in each slot that is known here. What Geant4 11.1.1 does with it is in its source:
// G4PrimaryTransformer gives the track the weight of the vertex times that of the particle, the secondaries take it over, G4PSEnergyDeposit and G4PSDoseDeposit
// multiply each deposit by it, and an event is squared after its deposits are added up. G4Step::GetTotalEnergyDeposit has no weight in it.
//
// The weight goes to the card with the primary, for the cells of a voxel grid and for a step hook (V1209); what the card does with it is tests/test_voxel_scoring.cu.
// test_weights -refuse nan runs into a refusal.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "g4/G4GeneralParticleSource.hh"
#include "g4/G4MultiFunctionalDetector.hh"
#include "g4/G4NistManager.hh"
#include "g4/G4PSDoseDeposit.hh"
#include "g4/G4PSEnergyDeposit.hh"
#include "g4/G4RunManager.hh"
#include "g4/G4SDManager.hh"
#include "g4/G4Solids.hh"
#include "g4/G4UImanager.hh"
#include "g4/G4UserActions.hh"
#include "g4/G4VoxelGrid.hh"
#include "g4/QBBC.hh"

namespace {
/// The energy that a primary leaves in a slot: numbers whose sums do not come out even.
std::vector<double> g_handed_over;  // the weights of the primaries as the engine got them
double left(int primary, int slot) { return 0.1 * (1 + primary % 7) + 0.03 * slot * (primary % 3); }
}  // namespace

namespace g4gpu::host {
template <typename R, typename H>
void TransportEngine<R, H>::Upload(const g4::FlatScene& s, int batch, int) { batch_ = batch > 0 ? batch : 1000; (void)s; }
template <typename R, typename H>
RunStats TransportEngine<R, H>::BeamOn(int, PrimaryFeed<R>& feed, unsigned long long, std::vector<double>& sum, std::vector<double>& sq, vis::TrajectoryBuffer, EventSink* sink, long long) {
  const std::size_t slots = G4SDManager::GetSDMpointer()->Scorers().size();
  sum.assign(slots, 0.);
  sq.assign(slots, 0.);
  std::vector<double> e(slots);
  // As the engine does: windows, of which the last primaries may be asked for again, and an event given to the sink before the sums have it.
  g_handed_over.clear();
  for (int first = 0, got = 0; const Primary<R>* const p = feed.Take(first, 7, &got); first += got) {
    if (got == 0) { break; }
    got = got > 5 ? 5 : got;
    for (int i = first; i < first + got; ++i) {
      g_handed_over.push_back(static_cast<double>(p[i - first].weight));
      for (std::size_t s = 0; s < slots; ++s) { e[s] = left(i, static_cast<int>(s)); }
      if (sink != nullptr) { sink->Event(i, e.data(), static_cast<int>(slots)); }
      for (std::size_t s = 0; s < slots; ++s) {
        sum[s] += e[s];
        sq[s] += e[s] * e[s];
      }
    }
  }
  return {};
}
template <typename R, typename H>
void TransportEngine<R, H>::Free() {}
template class TransportEngine<double, G4StepHook>;
}  // namespace g4gpu::host

namespace {
int g_fails = 0;
void check(bool ok, const std::string& what) {
  if (!ok) { std::printf("  FAIL %s\n", what.c_str()); }
  g_fails += !ok;
}
void same(double a, double b, const std::string& what) {
  char t[200];
  std::snprintf(t, sizeof t, "%s: %.17g, should be %.17g", what.c_str(), a, b);
  check(a == b, t);
}

/// Drops the events below a threshold, whose value it sees with the weight.
class Above : public G4PSEnergyDeposit {
 public:
  using G4PSEnergyDeposit::G4PSEnergyDeposit;
  G4bool IsFiltered() const override { return true; }
  G4bool Accept(G4double& v, G4int) override { return v > 2.; }
};
G4PSEnergyDeposit* g_edep;
G4PSDoseDeposit* g_dose;
Above* g_above;

class Detector : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* const water = G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER");
    auto* const world = new G4LogicalVolume(new G4Box("World", 50 * cm, 50 * cm, 50 * cm), water, "World");
    auto* const wp = new G4PVPlacement(nullptr, G4ThreeVector(), world, "World", nullptr, false, 0);
    for (const char* const name : {"A", "B", "C"}) {
      auto* const box = new G4LogicalVolume(new G4Box(name, 5 * cm, 5 * cm, 5 * cm), water, name);
      new G4PVPlacement(nullptr, G4ThreeVector(0, 0, 15 * cm * (name[0] - 'B')), box, name, world, false, 0);
    }
    return wp;
  }
  void ConstructSDandField() override {
    const auto put = [this](const char* volume, G4VPrimitiveScorer* s) {
      auto* const d = new G4MultiFunctionalDetector(G4String("det") + volume);
      G4SDManager::GetSDMpointer()->AddNewDetector(d);
      d->RegisterPrimitive(s);
      SetSensitiveDetector(volume, d);
    };
    put("A", g_edep = new G4PSEnergyDeposit("edep"));
    put("B", g_dose = new G4PSDoseDeposit("dose"));
    put("C", g_above = new Above("above"));
  }
};

/// Two primaries an event, or one; the weights by number.
struct Generator : G4VUserPrimaryGeneratorAction {
  G4int each = 1;
  double (*weight)(int primary) = nullptr;
  void GeneratePrimaries(G4Event* e) override {
    auto* const p = G4ParticleTable::GetParticleTable()->FindParticle("proton");
    G4PrimaryVertex& v = e->NewPrimaryVertex(G4ThreeVector(0, 0, -30 * cm), 0);
    // The weight is that of the vertex times that of the particle. Every other event sets none for its vertex, which must not have that of the event before.
    const double of_vertex = e->GetEventID() % 2 == 0 ? 2. : 1.;
    if (of_vertex != 1) { v.SetWeight(of_vertex); }
    for (G4int i = 0; i < each; ++i) {
      G4PrimaryParticle one(p, G4ThreeVector(0, 0, 1), 100 * MeV);
      one.SetWeight(weight(e->GetEventID() * each + i) / of_vertex);
      v.SetPrimary(one);
    }
  }
};
Generator* g_gen;
double g_seen = 0;  // by the stepping action, in slot 0
struct Stepping : G4UserSteppingAction {
  void UserSteppingAction(const G4Step* s) override {
    if (s->GetPreStepPoint()->GetTouchableHandle()->GetVolume()->GetName() == "A") { g_seen += s->GetTotalEnergyDeposit(); }
  }
};
struct Actions : G4VUserActionInitialization {
  void Build() const override {
    SetUserAction(g_gen = new Generator);
    SetUserAction(new Stepping);
  }
};

double one(int) { return 1; }
double some(int i) { return i < 3 ? 1. : 0.25 + 0.3 * (i % 5); }
double late(int i) { return i < 64 ? 1. : some(i); }  // with three an event, the first weight is that of a second primary, windows after the start

/// The run against the sums done here in the way of Geant4's scorers.
void run(G4RunManager& rm, const std::string& what, G4int events, G4int each, double (*weight)(int)) {
  g_gen->each = each;
  g_gen->weight = weight;
  g_seen = 0;
  rm.BeamOn(events);
  double sum[3] = {}, sq[3] = {}, plain = 0;
  for (int e = 0; e < events; ++e) {
    double v[3] = {}, w[3] = {};
    for (int i = e * each; i < (e + 1) * each; ++i) {
      for (int s = 0; s < 3; ++s) {
        v[s] += left(i, s) * weight(i);
        w[s] += left(i, s);
      }
    }
    if (!(v[2] > 2.)) { v[2] = 0; }
    plain += w[0];
    for (int s = 0; s < 3; ++s) {
      sum[s] += v[s];
      sq[s] += v[s] * v[s];
    }
  }
  int off = g_handed_over.size() != static_cast<std::size_t>(events * each);
  for (std::size_t i = 0; i < g_handed_over.size(); ++i) { off += std::fabs(g_handed_over[i] - weight(static_cast<int>(i))) > 1e-15; }
  check(off == 0, what + ": the weights that the engine is given");
  const auto& r = *rm.GetCurrentRun();
  same(r.score_sum[0], sum[0], what + ": energy");
  same(r.score_sum_sq[0], sq[0], what + ": the squares of its events");
  same(r.score_sum[1], sum[1], what + ": the energy of the dose scorer");
  same(r.score_sum_sq[1], sq[1], what + ": the squares of the dose scorer");
  same(r.score_sum[2], sum[2], what + ": the filtered scorer");
  same(r.score_sum_sq[2], sq[2], what + ": the squares of the filtered scorer");
  const double kg = rm.ScoredMass(1);
  check(std::fabs(g_dose->total * kg / (sum[1] * 1.602176634e-13) - 1) < 1e-7, what + ": the dose in Gy");
  same(g_seen, plain, what + ": what the stepping action adds up");
}
}  // namespace

int main(int argc, char** argv) {
  const std::string refuse = argc > 2 && std::strcmp(argv[1], "-refuse") == 0 ? argv[2] : "";
  G4RunManager rm;
  rm.SetUserInitialization(new Detector);
  auto* const list = new QBBC(0, "QBBC");  // Geant4's two arguments, which our class did not take
  check(list->GetVerboseLevel() == 0, "QBBC(0) sets another verbose level");
  rm.SetUserInitialization(list);
  rm.SetUserInitialization(new Actions);
  rm.Initialize();
  if (!refuse.empty()) {
    g_gen->weight = [](int i) { return i == 5 ? std::numeric_limits<double>::quiet_NaN() : 1.; };
    rm.BeamOn(10);
    std::printf("not refused\n");
    return 0;
  }
  run(rm, "weights 1", 100, 1, one);
  run(rm, "weights of single primaries", 100, 1, some);
  run(rm, "three primaries of different weight in an event", 40, 3, some);
  run(rm, "a first weight long after the start", 100, 1, late);
  run(rm, "the same within an event of three", 40, 3, late);
  run(rm, "weights 1 again", 100, 1, one);
  std::printf(g_fails == 0 ? "test_weights: OK\n" : "test_weights: %d FAILED\n", g_fails);
  return g_fails == 0 ? 0 : 1;
}
