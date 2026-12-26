// When a window of the two-copy loop is over (host/progress.hh, docs/RISK.md V1033). First the rule on made-up tracks, on the host. Then the engine:
//   - a proton beam in a pool so small that most steps are put off, looked at from its 300th round on: it ends with every event done and the dose of
//     a run with all the room there is. With a bound of rounds, 300 or 20,000, it left most of its tracks behind and printed a dose.
//   - a window that is given up: the run says how many tracks and how much energy, and has no dose (exit code 3), without any help from a user action.
//   - given up in its last rounds, when next to nothing is left: said as well, and the run goes on.
//   - protons and carbon at three sizes of the pool have the same dose.
// A child process a case, because the engine ends the process. Alone: `rule`, the first part; `loop`, all but the last.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "g4/G4Element.hh"
#include "g4/G4IonTable.hh"
#include "g4/G4NistManager.hh"
#include "g4/G4RunManager.hh"
#include "g4/G4SDManager.hh"
#include "g4/G4Solids.hh"
#include "g4/G4UserActions.hh"
#include "g4/QBBC.hh"
#include "host/progress.hh"

using namespace g4gpu;

namespace {

int g_fails = 0;
std::string g_said;  // the end of what the last child printed, for a check that fails
void Check(bool ok, const std::string& what) {
  std::printf("  %-5s %s\n", ok ? "ok:" : "FAIL:", what.c_str());
  std::fflush(stdout);
  if (!ok) { ++g_fails; if (!g_said.empty()) { std::printf("%s\n", g_said.c_str()); } }
}

/// 50 tracks that `move` advances by `rounds` rounds; the round at which the window is given up, or -1 after 200,000.
template <typename Move>
int Ends(int bound, Move move) {
  host::Progress p(bound);
  std::vector<host::Place> t(50);
  for (int i = 0; i < 50; ++i) { t[static_cast<std::size_t>(i)] = {i, 1000u + static_cast<unsigned>(i), 5u, 1.0 + i, 1.0 * i, 0, 0}; }
  for (int round = 0; round < 200000; ++round) {
    if (p.due(round, 0) && p.over(round, std::vector<host::Place>(t))) { return round; }
    for (std::size_t i = 0; i < t.size(); ++i) { move(t[i], static_cast<int>(i), round); }
  }
  return -1;
}

void Rule() {
  std::printf("the rule\n");
  const auto stands = [](host::Place& t) { ++t.step; };
  const auto goes = [](host::Place& t) { ++t.step; t.x += 1e-3; };
  Check(Ends(20000, [&](auto& t, int, int) { stands(t); }) == 20000, "tracks that stand end the window at its second look");
  Check(Ends(20000, [&](auto& t, int, int) { ++t.step; t.y += 1e-7; }) == 20000, "tracks that creep by the navigator's push do too");
  Check(Ends(20000, [&](auto& t, int, int) { goes(t); }) == -1, "tracks that go 0.001 mm a step never do");
  Check(Ends(20000, [&](auto& t, int, int) { ++t.step; t.ekin *= 1 - 1e-12; }) == -1, "nor those that lose energy where they are");
  Check(Ends(20000, [&](auto& t, int i, int) { i == 17 ? goes(t) : stands(t); }) == -1, "one that gets on keeps the window open");
  Check(Ends(20000, [&](auto& t, int i, int r) { if (r % 50 == i) { goes(t); } }) == -1, "steps that are put off, 49 of 50, end nothing");
  Check(Ends(20000, [&](auto& t, int i, int r) { if (r % 50 == i) { stands(t); } }) > 22000, "a track that stands is asked for more than 100 steps");
  const int held = Ends(20000, [&](auto& t, int i, int) { if (i == 0) { stands(t); } });
  Check(held >= 39000 && held < 60000, "one that stands and holds up all others ends it after a whole bound of rounds more");
  Check(Ends(20000, [&](auto& t, int i, int r) { stands(t); if (i == 3 && r % 900 == 0) { t.key += 50; t.step = 0; } }) == -1, "new tracks keep it open");
  host::Progress p(2000);
  int looks = 0;
  for (int r = 0; r < 1000000; ++r) { if (p.due(r, 0)) { ++looks; p.over(r, {{0, 1, static_cast<unsigned>(r), 1, 0.1 * r, 0, 0}}); } }
  Check(looks < 600, "a million rounds are looked at " + std::to_string(looks) + " times");
  Check(!p.due(1000000, 999999) && p.due(1001900, 999999), "and an event seeded late has its rounds before it");
  using P = ParticleType;
  Check(host::available_energy(P::kGamma, 2) == 2 && std::fabs(host::available_energy(P::kPositron, 2) - 3.022) < 1e-3
            && std::fabs(host::available_energy(P::kAntiProton, 2) - 1878.54) < 0.01 && std::fabs(host::available_energy(P::kPionMinus, 2) - 141.57) < 0.01 && std::fabs(host::available_energy(P::kLambda, 2) - 179.41) < 0.01,
        "a positron, an antiproton, a pion and a Lambda are worth what their masses set free too");
}

// ---- the engine
bool carbon = false;  // of 290 MeV per nucleon, instead of the protons
class Block : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* world_l = new G4LogicalVolume(new G4Box("World", 600, 600, 600), nist->FindOrBuildMaterial("G4_AIR"), "World");
    auto* world = new G4PVPlacement(nullptr, G4ThreeVector(), world_l, "World", nullptr, false, 0);
    block_ = new G4LogicalVolume(new G4Box("Block", 500, 500, 500), nist->FindOrBuildMaterial("G4_WATER"), "Block");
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
class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  void GeneratePrimaries(G4Event* e) override {
    gun_.SetParticleMomentumDirection(G4ThreeVector(0, 0, 1));
    gun_.SetParticlePosition(G4ThreeVector(0, 0, -550));
    if (carbon) {
      gun_.SetParticleDefinition(G4IonTable::GetIonTable()->GetIon(6, 12, 0.0));
      gun_.SetParticleEnergy(290 * 12 * MeV);
    } else {
      gun_.SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle("proton"));
      gun_.SetParticleEnergy(150 * MeV);
    }
    gun_.GeneratePrimaryVertex(e);
  }

 private:
  G4ParticleGun gun_{1};
};

constexpr int kEvents = 20000, kCarbons = 2000;
/// The child: one run, and what a program of a user's would know of it.
int Child(double live, bool allowed) {
  auto* rm = new G4RunManager;
  rm->SetUserInitialization(new Block);
  rm->SetUserInitialization(new QBBC);
  rm->SetUserAction(new Gun);
  if (live > 0) { rm->GetEngine().SetLiveTracksPerEvent(live); }
  rm->Initialize();
  rm->GetEngine().AllowDroppedTracks(allowed);
  std::vector<double> sum, sum_sq;
  const host::RunStats st = rm->RunEvents(carbon ? kCarbons : kEvents, sum, sum_sq);
  std::printf("\nRESULT %.17g steps %lld put_off %lld rounds %d given_up %lld mev %.17g pool %d\n", sum.at(0), st.track_steps, st.throttled, st.max_iterations,
              st.abandoned, st.abandoned_energy, rm->GetEngine().batch());
  return 0;
}
struct Said {
  int exit = -1;
  std::string text;
  double dose = -1, mev = 0;
  long long steps = 0, put_off = 0, given_up = -1;
  int rounds = -1, pool = 0;
};
Said Run(const char* self, const char* settings, const char* args) {
  Said s;
  const std::string cmd = std::string("\"") + settings + " \"" + self + "\" " + args + " 2>&1\"";
  std::FILE* p = _popen(cmd.c_str(), "r");
  if (p == nullptr) { return s; }
  char line[1024];
  while (std::fgets(line, sizeof line, p) != nullptr) { s.text += line; }
  s.exit = _pclose(p);
  g_said = "    the last run's end:\n" + s.text.substr(s.text.size() > 2500 ? s.text.size() - 2500 : 0);
  if (const auto at = s.text.find("RESULT "); at != std::string::npos) {
    std::sscanf(s.text.c_str() + at, "RESULT %lf steps %lld put_off %lld rounds %d given_up %lld mev %lf pool %d", &s.dose, &s.steps, &s.put_off, &s.rounds,
                &s.given_up, &s.mev, &s.pool);
  }
  std::printf("%s %s: exit %d, dose sum %.10g MeV, %lld steps, %lld put off, %d rounds, %lld given up with %.6g MeV\n", settings, args, s.exit, s.dose, s.steps,
              s.put_off, s.rounds, s.given_up, s.mev);
  return s;
}

/// The gate compares a photon beam at 8, 4 and 2.5 places an event; here protons and carbon with their reactions. Doses are sums in the order of the card's threads,
/// so their last bits are free: 1e-9 is far below a printed digit, and one reaction that went another way is 1e-5 and more.
void SizesOfThePool(const char* self) {
  for (const char* beam : {"", " carbon"}) {
    std::printf("\n%s at three sizes of the pool\n", *beam ? "2,000 carbon of 290 MeV per nucleon" : "20,000 protons of 150 MeV");
    Said s[3];
    const char* places[3] = {"8", "4", "2.5"};
    for (int i = 0; i < 3; ++i) { s[i] = Run(self, "set G4GPU_BATCH=20000&&", (std::string("child ") + places[i] + beam).c_str()); }
    bool same = true;
    for (int i = 0; i < 3; ++i) { same = same && s[i].exit == 0 && s[i].given_up == 0 && s[i].dose > 0 && s[i].steps == s[0].steps && std::fabs(s[i].dose / s[0].dose - 1) < 1e-9; }
    Check(same, "the same steps and the same dose");
    Check(s[2].put_off > s[0].put_off, "though the smaller pool puts off more of them");
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 2 && std::string(argv[1]) == "child") {
    const std::string third = argc > 3 ? argv[3] : "";
    carbon = third == "carbon";
    return Child(std::atof(argv[2]), third == "allowed");
  }
  Rule();
  if (argc > 1 && std::string(argv[1]) == "rule") { return g_fails ? 1 : 0; }
  const double beam = 150.0 * kEvents;
  const auto name = [](const Said& s, const char* what) { return s.text.find(what) != std::string::npos; };
  std::printf("\n%d protons of 150 MeV in water\n", kEvents);
  const Said wide = Run(argv[0], "set G4GPU_IN_FLIGHT=0&&", "child 0");
  Check(wide.exit == 0 && wide.given_up == 0 && wide.put_off == 0 && wide.dose > 0.9 * beam, "with room for all, every track is followed to its end");
  const Said small = Run(argv[0], "set G4GPU_IN_FLIGHT=0&& set G4GPU_BATCH=20000&& set G4GPU_TEST_ROUNDS=300&&", "child 3");
  Check(small.put_off > 5 * small.steps, "in the small pool most steps are put off");
  Check(small.rounds > 600, "and the window takes many more rounds than the first look");
  Check(small.exit == 0 && small.given_up == 0, "still nothing is given up");
  Check(name(small, "still on its way: round 300 "), "and the user is told that it goes on");
  Check(std::fabs(small.dose / wide.dose - 1) < 1e-10 && small.steps == wide.steps, "and the dose and the steps are those of the wide pool");
  const Said lost = Run(argv[0], "set G4GPU_TEST_GIVE_UP=40&&", "child 0");
  Check(lost.exit == 3 && lost.dose < 0, "a window given up in its 40th round has no dose, and the program does not go on");
  Check(name(lost, "TRACKS WERE GIVEN UP") && name(lost, "ABANDONED: ") && name(lost, " MeV in event "), "the engine says so itself, and names tracks");
  const Said taken = Run(argv[0], "set G4GPU_IN_FLIGHT=5000&& set G4GPU_TEST_GIVE_UP=20&&", "child 0 allowed");
  Check(taken.exit == 0 && taken.given_up > 0 && taken.rounds == 20, "who asks for a short answer gets it, with the round it ended in");
  Check(!name(wide, "still on its way") && !name(wide, "given up:"), "a run like any other says nothing of all this");
  // 15,000 of the protons have not been seeded then: they are missing as well. What was named is an upper bound of what the dose lacks: a full run deposits 97% of the
  // beam, the rest leaves the block or goes into nuclei.
  Check(taken.given_up >= 15000 && taken.mev >= wide.dose - taken.dose && taken.mev <= (beam - taken.dose) * (1 + 1e-9), "and what was named covers what is missing, and is no more than the beam had left");
  const Said late = Run(argv[0], ("set G4GPU_TEST_GIVE_UP=" + std::to_string(wide.rounds - 1) + "&&").c_str(), "child 0");
  Check(late.exit == 0 && late.given_up > 0 && name(late, "so the run goes on"), "what is left in the last round but one is less than 1e-5 of the beam: named, and the run goes on");
  if (argc < 2) { SizesOfThePool(argv[0]); }
  std::printf("%s (%d failures)\n", g_fails ? "FAILED" : "PASSED", g_fails);
  return g_fails ? 1 : 0;
}
