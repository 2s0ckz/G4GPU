// What the scheduler's fixed numbers must hold, counted in Geant4 11.1.1's own showers (P49, docs/RISK.md
// V1002): one particle at the centre of a cube's face, QBBC as it ships, default cuts.
//
//   children per step      a step launch grants a fixed number of seats an item; a step that makes more
//                          is done again
//   products per reaction  the staging buffer and the captain's own buffer
//   the captain's line     the tracks that wait when one ancestry is followed depth-first, one step at a
//                          time, the parent kept under its children: the reserve
//
// An observer: it draws no random number and kills nothing. A nuclear reaction is any step limited by a
// hadronic process other than elastic, in the port's sense: such a step's products come from an
// interaction kernel, every other step's children from the step kernel itself.
//
//   p49trees <pdg> <MeV> <material> <events> <seed> <cube side mm> [tree file]
//
// The tree file holds the first event, one record a track in the order Geant4 finished them:
// int32 parent index (-1: the primary), int32 the parent's step it was born in, int32 its steps,
// int32 pdg, float32 MeV, int32 bit 0: born in a reaction.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "G4Box.hh"
#include "G4Event.hh"
#include "G4EventManager.hh"
#include "G4IonTable.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4RunManagerFactory.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include "G4UserEventAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4UserTrackingAction.hh"
#include "G4VProcess.hh"
#include "G4VUserActionInitialization.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "QBBC.hh"
#include "Randomize.hh"

namespace {

struct Args {
  int pdg = 11, events = 1, seed = 1;
  double mev = 1000, side = 1000;
  std::string material = "G4_Pb", file;
} g_args;

struct Node {
  std::int32_t parent = -1, born_step = 0, steps = 0, pdg = 0;
  float mev = 0;
  std::int32_t reaction = 0;
};

// By Geant4's track id - 1.
std::vector<Node> g_tree;
long long g_steps = 0, g_reactions = 0, g_tracks = 0;
std::map<int, long long> g_children, g_products;
std::map<std::string, std::map<int, long long>> g_by_species;
long long g_line_worst = 0;
int g_most_children = 0, g_most_products = 0;
std::string g_most_children_by, g_most_products_by;

bool IsReaction(const G4VProcess* p) {
  // fHadronic; 111 is elastic. The electro-, muon- and photonuclear processes are in it (121).
  return p != nullptr && p->GetProcessType() == fHadronic && p->GetProcessSubType() != 111;
}

class Detector : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    G4NistManager* n = G4NistManager::Instance();
    const G4double h = 0.5 * g_args.side * mm;
    auto* ws = new G4Box("World", 2 * h, 2 * h, 2 * h);
    auto* wl = new G4LogicalVolume(ws, n->FindOrBuildMaterial("G4_Galactic"), "World");
    auto* wp = new G4PVPlacement(nullptr, {}, wl, "World", nullptr, false, 0);
    auto* bl = new G4LogicalVolume(new G4Box("Cube", h, h, h), n->FindOrBuildMaterial(g_args.material), "Cube");
    new G4PVPlacement(nullptr, {}, bl, "Cube", wl, false, 0);
    return wp;
  }
};

class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  void GeneratePrimaries(G4Event* e) override {
    if (gun_ == nullptr) {
      gun_ = new G4ParticleGun(1);
      G4ParticleDefinition* d = (g_args.pdg > 1000000000) ? G4IonTable::GetIonTable()->GetIon(g_args.pdg)
                                                     : G4ParticleTable::GetParticleTable()->FindParticle(g_args.pdg);
      if (d == nullptr) {
        std::printf("no such particle %d\n", g_args.pdg);
        std::exit(1);
      }
      gun_->SetParticleDefinition(d);
      if (g_args.pdg > 1000000000) { gun_->SetParticleCharge(d->GetPDGCharge()); }
      gun_->SetParticleEnergy(g_args.mev * MeV);
      gun_->SetParticleMomentumDirection({0, 0, 1});
      gun_->SetParticlePosition({0, 0, -0.5 * g_args.side * mm + 0.001 * mm});
    }
    gun_->GeneratePrimaryVertex(e);
  }

 private:
  G4ParticleGun* gun_ = nullptr;
};

class Tracking : public G4UserTrackingAction {
 public:
  void PostUserTrackingAction(const G4Track* t) override {
    const std::size_t i = static_cast<std::size_t>(t->GetTrackID()) - 1;
    if (g_tree.size() <= i) { g_tree.resize(i + 1); }
    Node& n = g_tree[i];
    n.parent = t->GetParentID() - 1;
    n.steps = t->GetCurrentStepNumber();
    n.pdg = t->GetDefinition()->GetPDGEncoding();
    n.mev = static_cast<float>(t->GetVertexKineticEnergy() / MeV);
    n.born_step = static_cast<std::int32_t>(born_[t->GetTrackID()].first);
    n.reaction = born_[t->GetTrackID()].second;
    born_.erase(t->GetTrackID());
  }
  // Track ids are given when the parent has finished, in the order its secondaries were made
  // (G4StackManager/G4TrackingManager), after every id given before: the running count gives them.
  std::map<int, std::pair<int, int>> born_;
  int next_id_ = 2;
  std::vector<std::pair<int, int>> mine_;
};
Tracking* g_tracking = nullptr;

class Stepping : public G4UserSteppingAction {
 public:
  void UserSteppingAction(const G4Step* s) override {
    ++g_steps;
    const G4Track* t = s->GetTrack();
    const int k = static_cast<int>(s->GetNumberOfSecondariesInCurrentStep());
    const G4VProcess* p = s->GetPostStepPoint()->GetProcessDefinedStep();
    bool reaction = IsReaction(p);
    // A capture at rest: Geant4 names the at-rest process as the one that defined the step only when it
    // was the limiting one, so ask the products as well.
    for (const G4Track* c : *s->GetSecondaryInCurrentStep()) {
      reaction = reaction || IsReaction(c->GetCreatorProcess());
    }
    if (reaction) {
      ++g_reactions;
      ++g_products[k];
      if (k > g_most_products) {
        g_most_products = k;
        g_most_products_by = t->GetDefinition()->GetParticleName() + " "
                             + std::to_string(s->GetPreStepPoint()->GetKineticEnergy() / MeV) + " MeV";
      }
    } else {
      ++g_children[k];
      const G4String& name = t->GetDefinition()->GetParticleName();
      ++g_by_species[t->GetDefinition()->GetAtomicNumber() > 2 ? std::string("ion") : name][k];
      if (k > g_most_children) {
        g_most_children = k;
        g_most_children_by = t->GetDefinition()->GetParticleName() + " by "
                             + (p != nullptr ? p->GetProcessName() : G4String("?"));
      }
    }
    for (int i = 0; i < k; ++i) {
      g_tracking->mine_.push_back({t->GetCurrentStepNumber(), reaction ? 1 : 0});
    }
  }
};

class TrackEnd : public G4UserEventAction {
 public:
  void BeginOfEventAction(const G4Event*) override {
    g_tree.clear();
    g_tracking->born_.clear();
    g_tracking->mine_.clear();
    g_tracking->next_id_ = 2;
  }
  void EndOfEventAction(const G4Event* e) override {
    const int n = static_cast<int>(g_tree.size());
    g_tracks += n;
    for (int i = 1; i < n; ++i) {  // the numbering above must be Geant4's own
      const Node& c = g_tree[static_cast<std::size_t>(i)];
      if (c.parent < 0 || c.parent >= i || c.born_step < 1
          || c.born_step > g_tree[static_cast<std::size_t>(c.parent)].steps) {
        std::printf("track %d has no such birth\n", i + 1);
        std::exit(2);
      }
    }
    // The line under each track, children before parents (a child's id is above its parent's). The captain
    // steps the top of its line; the last child made is on top, so when child j of a step's k is
    // followed, the parent (if it lives) and the j children made before it wait under it.
    std::vector<std::vector<int>> kids(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
      if (g_tree[i].parent >= 0) { kids[static_cast<std::size_t>(g_tree[i].parent)].push_back(i); }
    }
    std::vector<int> line(static_cast<std::size_t>(n), 1);
    for (int i = n - 1; i >= 0; --i) {
      const std::vector<int>& k = kids[static_cast<std::size_t>(i)];
      int most = 1;
      for (std::size_t a = 0; a < k.size();) {
        std::size_t b = a;
        while (b < k.size() && g_tree[k[b]].born_step == g_tree[k[a]].born_step) { ++b; }
        const int alive = g_tree[k[a]].born_step < g_tree[i].steps ? 1 : 0;
        most = std::max(most, alive + static_cast<int>(b - a));
        for (std::size_t j = a; j < b; ++j) {
          most = std::max(most, alive + static_cast<int>(j - a) + line[static_cast<std::size_t>(k[j])]);
        }
        a = b;
      }
      line[static_cast<std::size_t>(i)] = most;
    }
    if (n > 0) { g_line_worst = std::max<long long>(g_line_worst, line[0]); }
    std::printf("event %d: %d tracks, captain's line from the primary %d\n", e->GetEventID(), n,
                n > 0 ? line[0] : 0);
    std::fflush(stdout);
    if (e->GetEventID() == 0 && !g_args.file.empty()) {
      std::FILE* f = std::fopen(g_args.file.c_str(), "wb");
      if (f != nullptr) {
        std::fwrite(g_tree.data(), sizeof(Node), g_tree.size(), f);
        std::fclose(f);
      }
    }
  }
};

/// Hands the ids out: called as each track ends, before Geant4 numbers its secondaries.
class Numbering : public Tracking {
 public:
  void PreUserTrackingAction(const G4Track*) override { mine_.clear(); }
  void PostUserTrackingAction(const G4Track* t) override {
    Tracking::PostUserTrackingAction(t);
    // G4EventManager::StackTracks numbers the secondaries in the vector's order: the tracking manager's
    // list, which is appended step by step.
    for (const auto& m : mine_) { born_[next_id_++] = m; }
    mine_.clear();
  }
};

class Actions : public G4VUserActionInitialization {
 public:
  void Build() const override {
    SetUserAction(new Gun);
    g_tracking = new Numbering;
    SetUserAction(g_tracking);
    SetUserAction(new Stepping);
    SetUserAction(new TrackEnd);
  }
};

void Histogram(const char* name, const std::map<int, long long>& h) {
  long long all = 0, above3 = 0, sum = 0;
  for (const auto& k : h) {
    all += k.second;
    sum += k.second * k.first;
    if (k.first > 3) { above3 += k.second; }
  }
  std::printf("%s: %lld, mean %.4f, above 3: %lld = %.5f%%\n ", name, all,
              all > 0 ? static_cast<double>(sum) / static_cast<double>(all) : 0.0, above3,
              all > 0 ? 100.0 * static_cast<double>(above3) / static_cast<double>(all) : 0.0);
  int shown = 0;
  for (const auto& k : h) {
    if (++shown > 24) { break; }
    std::printf(" %d:%lld", k.first, k.second);
  }
  std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 7) {
    std::printf("p49trees <pdg> <MeV> <material> <events> <seed> <cube side mm> [tree file]\n");
    return 1;
  }
  g_args.pdg = std::atoi(argv[1]);
  g_args.mev = std::atof(argv[2]);
  g_args.material = argv[3];
  g_args.events = std::atoi(argv[4]);
  g_args.seed = std::atoi(argv[5]);
  g_args.side = std::atof(argv[6]);
  if (argc > 7) { g_args.file = argv[7]; }
  auto* rm = G4RunManagerFactory::CreateRunManager(G4RunManagerType::Serial);
  rm->SetUserInitialization(new Detector);
  auto* physics = new QBBC(0);
  rm->SetUserInitialization(physics);
  rm->SetUserInitialization(new Actions);
  G4Random::setTheSeed(g_args.seed);
  rm->Initialize();
  rm->BeamOn(g_args.events);
  std::printf("== pdg %d %g MeV %s %d events, %lld tracks, %lld steps, %lld reactions\n", g_args.pdg, g_args.mev,
              g_args.material.c_str(), g_args.events, g_tracks, g_steps, g_reactions);
  Histogram("children per step", g_children);
  std::printf("  most: %d, %s\n", g_most_children, g_most_children_by.c_str());
  for (const auto& s : g_by_species) {
    std::printf("  %-10s", s.first.c_str());
    for (const auto& k : s.second) { std::printf(" %d:%lld", k.first, k.second); }
    std::printf("\n");
  }
  Histogram("products per reaction", g_products);
  std::printf("  most: %d, %s\n", g_most_products, g_most_products_by.c_str());
  std::printf("captain's line: %lld at most\n", g_line_worst);
  delete rm;
  return 0;
}
