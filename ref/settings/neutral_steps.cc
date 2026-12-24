// Whole steps of neutrons, pi0 and the neutral strange hadrons in the running QBBC (P52, docs/RISK.md V1076): one line per step
// G4SteppingManager took, as hadron_steps.cc writes them for what has a charge, with the same kinds of random numbers.
//
// A neutral hadron has no continuous part: its step is the shortest of a few lengths and what the process of that length does.
// The neutron's elastic scattering, inelastic reaction and capture are one process in 11.1.1, G4NeutronGeneralProcess. Its number
// of interaction lengths is written as it is when the step begins, before it charges the step before at today's length, and with
// it the length of that step. The capture is one interaction in some 20,000: every seventh step below 20 MeV the number that
// chooses among the three is not drawn but set just below 1, and it is written like any other.
//
// neutral_steps.exe <csv> [metals]
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "globals.hh"
#include "G4Box.hh"
#include "G4DynamicParticle.hh"
#include "G4Event.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4PVPlacement.hh"
#include "G4ProcessManager.hh"
#include "G4ProcessVector.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4Track.hh"
#include "G4UserStackingAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4UserTrackingAction.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "Randomize.hh"
#include "repair2531.hh"
#define private public
#define protected public
#include "G4HadronicProcess.hh"
#include "G4NeutronGeneralProcess.hh"
#undef private
#undef protected

namespace {

enum Part : int { kLengths = 0, kPost = 4 };

/// hadron_steps.cc's numbers: splitmix64 from the number of the step and the part of it.
class Tape : public CLHEP::HepRandomEngine {
 public:
  void start(Part part) {
    x_ = (step * 8 + part) * 0x9E3779B97F4A7C15ull ^ 0x5252525252525252ull;
    n[part] = 0;
    part_ = part;
  }
  double flat() override {
    const bool first = n[part_]++ == 0;
    x_ += 0x9E3779B97F4A7C15ull;
    if (part_ == kPost && first && set_first > 0) { return set_first; }
    std::uint64_t z = x_;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (static_cast<double>(z >> 11) + 0.5) / 9007199254740992.0;
  }
  void flatArray(const int size, double* vect) override {
    for (int i = 0; i < size; ++i) { vect[i] = flat(); }
  }
  void setSeed(long, int) override {}
  void setSeeds(const long*, int) override {}
  void saveStatus(const char[]) const override {}
  void restoreStatus(const char[]) override {}
  void showStatus() const override {}
  std::string name() const override { return "Tape"; }
  std::uint64_t step = 1;
  double set_first = 0;  ///< what the first number after the step is instead, 0 for none
  int n[5] = {};

 private:
  std::uint64_t x_ = 0;
  Part part_ = kLengths;
};
Tape g_tape;
std::FILE* g_out = nullptr;
int g_lines = 0;
constexpr int kLinesPerTrack = 40, kLinesPerKind = 150;  // what stops is always written
std::map<std::string, int> g_kind;  // lines of this beam by species and process

/// In the order the port draws their lengths. A neutron has the first two, the others the decay and up to two more.
enum Slot : int { kDecay = 0, kGeneral, kElastic, kInelastic, kSlots };
struct Processes { G4VProcess* p[kSlots] = {}; };
std::map<const G4ProcessManager*, Processes> g_proc;
const Processes* of(const G4Track& t) {
  const auto it = g_proc.find(t.GetDefinition()->GetProcessManager());
  return it == g_proc.end() ? nullptr : &it->second;
}

struct Open : G4VProcess {  // the two numbers G4VProcess keeps to itself and its processes
  static G4double& left(G4VProcess* p) { return p->*(&Open::theNumberOfInteractionLengthLeft); }
  static G4double length(G4VProcess* p) { return p->*(&Open::currentInteractionLength); }
};

double g_mass = 0;  ///< the one the track has: a reaction may leave its product a little off its particle's

struct Seen {
  double kept = 0;      ///< the number of lengths the general process brought from the step before, below 0 for none
  double begin = 0;     ///< the same after `hurry`
  double previous = 0;  ///< the step before
  double left[kSlots] = {}, length[kSlots] = {};
} g_seen;

/// Every third step one process in its turn is given a number of lengths that ends it within 5 mm. The general process charges
/// the step before at the length of here and now, the others at the length that step was taken with.
void hurry(const Processes& g, const G4Track& t, double previous) {
  if (g_tape.step % 3 != 0) { return; }
  const double want = 0.02 * static_cast<double>(1 + (g_tape.step * 7919) % 250);
  G4VProcess* p = g.p[(g_tape.step / 3) % kSlots];
  if (g.p[kGeneral] != nullptr && (g_tape.step / 3) % kSlots != kDecay) {
    auto* n = static_cast<G4NeutronGeneralProcess*>(g.p[kGeneral]);
    if (t.GetGlobalTime() >= n->fTimeLimit) { return; }
    G4ForceCondition c;
    Open::left(n) = (previous + want) / n->GetMeanFreePath(t, previous, &c);
  } else if (p != nullptr && Open::left(p) > 0 && Open::length(p) > 0 && Open::length(p) < (g.p[kGeneral] != nullptr ? 1e12 : DBL_MAX)) {
    // of a fast neutron's 1e13 mm nothing would be left in the number the test hands over
    Open::left(p) = (previous + want) / Open::length(p);
  }
}

class Marker : public G4VProcess {
 public:
  explicit Marker(const char* name) : G4VProcess(name, fUserDefined) {}
  /// Before every other length.
  G4double PostStepGetPhysicalInteractionLength(const G4Track& t, G4double previous, G4ForceCondition* c) override {
    *c = NotForced;
    g_mass = t.GetDynamicParticle()->GetMass();
    g_seen = Seen{};
    const Processes& g = *of(t);
    g_seen.kept = g.p[kGeneral] != nullptr ? Open::left(g.p[kGeneral]) : -1;
    hurry(g, t, previous);
    g_seen.begin = g.p[kGeneral] != nullptr ? Open::left(g.p[kGeneral]) : -1;
    g_seen.previous = previous;
    return DBL_MAX;
  }
  /// After all of them.
  G4double AlongStepGetPhysicalInteractionLength(const G4Track& t, G4double, G4double, G4double&, G4GPILSelection* s) override {
    *s = NotCandidateForSelection;
    lengths(t);
    return DBL_MAX;
  }
  G4double AtRestGetPhysicalInteractionLength(const G4Track& t, G4ForceCondition* c) override {
    *c = NotForced;
    g_mass = t.GetDynamicParticle()->GetMass();
    g_seen = Seen{};
    lengths(t);
    g_tape.set_first = 0;
    g_tape.start(kPost);
    return DBL_MAX;
  }
  G4VParticleChange* AlongStepDoIt(const G4Track& t, const G4Step&) override {
    pParticleChange->Initialize(t);
    const bool neutron = of(t)->p[kGeneral] != nullptr;
    g_tape.set_first = neutron && g_tape.step % 7 == 0 && t.GetKineticEnergy() < 20 ? 1 - 1e-9 : 0;
    g_tape.start(kPost);
    return pParticleChange;
  }
  G4VParticleChange* PostStepDoIt(const G4Track&, const G4Step&) override { return nullptr; }
  G4VParticleChange* AtRestDoIt(const G4Track&, const G4Step&) override { return nullptr; }

 private:
  static void lengths(const G4Track& t) {
    const Processes& g = *of(t);
    for (int i = 0; i < kSlots; ++i) {
      const double l = g.p[i] != nullptr ? Open::length(g.p[i]) : DBL_MAX;
      g_seen.left[i] = g.p[i] != nullptr && l < DBL_MAX ? Open::left(g.p[i]) : -1;
      g_seen.length[i] = std::min(1e30, l);
    }
  }
};

/// The materials of the blocks a, b and c; with "metals" those of the second file (hadron_steps.cc).
const char* const kNames[] = {"G4_WATER", "G4_BONE_COMPACT_ICRU", "G4_WATER"};
const char* const kMetals[] = {"G4_Pb", "G4_Al", "G4_POLYETHYLENE"};
const char* const* g_names = kNames;

/// hadron_steps.cc's: air, with 100 mm of block a from z = 0 and 30 mm of block b behind it, and a tank.
class Block : public G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* w = new G4LogicalVolume(new G4Box("w", 3000, 1000, 1000), nist->FindOrBuildMaterial("G4_AIR"), "w");
    auto* top = new G4PVPlacement(nullptr, G4ThreeVector(), w, "w", nullptr, false, 0);
    auto* a = new G4LogicalVolume(new G4Box("a", 100, 100, 50), nist->FindOrBuildMaterial(g_names[0]), "a");
    new G4PVPlacement(nullptr, G4ThreeVector(0, 0, 50), a, "a", w, false, 0);
    auto* b = new G4LogicalVolume(new G4Box("b", 100, 100, 15), nist->FindOrBuildMaterial(g_names[1]), "b");
    new G4PVPlacement(nullptr, G4ThreeVector(0, 0, 115), b, "b", w, false, 0);
    auto* c = new G4LogicalVolume(new G4Box("c", 700, 700, 700), nist->FindOrBuildMaterial(g_names[2]), "c");
    new G4PVPlacement(nullptr, G4ThreeVector(2000, 0, 0), c, "c", w, false, 0);
    return top;
  }
};

struct Beam { const char* particle; double energy; int events; double z = -5, x = 0.3; };
/// From 0.025 eV to 5 GeV, through the two blocks and in the tank; at 0 a particle that is born at rest. A neutron of 5e-6 eV that an
/// elastic scattering leaves below 6e-8 eV has a kinetic energy of 0, the last bit of its total energy: it stops and decays.
const Beam kBeams[] = {
    {"neutron", 2.5e-8, 60}, {"neutron", 2.5e-8, 40, 0, 2000}, {"neutron", 1e-6, 60}, {"neutron", 1e-4, 60}, {"neutron", 0.01, 60},
    {"neutron", 0.01, 40, 0, 2000}, {"neutron", 0.3, 60}, {"neutron", 1, 60}, {"neutron", 2, 60, 101}, {"neutron", 5, 60}, {"neutron", 14, 80},
    {"neutron", 14, 40, 0, 2000}, {"neutron", 19.9, 60}, {"neutron", 21, 60}, {"neutron", 60, 60}, {"neutron", 150, 60, 101}, {"neutron", 300, 60},
    {"neutron", 1000, 60}, {"neutron", 1000, 40, 101}, {"neutron", 5000, 60}, {"neutron", 5e-12, 5000, 0, 2000}, {"neutron", 0, 40}, {"pi0", 100, 40}, {"pi0", 0, 20}, {"pi0", 5000, 40},
    {"kaon0L", 100, 80}, {"kaon0L", 1000, 80}, {"kaon0L", 10000, 60}, {"kaon0L", 0, 20}, {"kaon0S", 100, 80}, {"kaon0S", 1000, 80},
    {"kaon0S", 10000, 80}, {"kaon0S", 0, 20}, {"lambda", 100, 80}, {"lambda", 1000, 80}, {"lambda", 10000, 80}, {"lambda", 0, 20},
    {"sigma0", 500, 40}, {"sigma0", 0, 20}, {"xi0", 300, 80}, {"xi0", 5000, 80}, {"xi0", 0, 20}, {"eta", 300, 20}, {"eta_prime", 300, 20},
    {"anti_neutron", 1, 60}, {"anti_neutron", 100, 60}, {"anti_neutron", 2000, 60}, {"anti_neutron", 10000, 60}, {"anti_neutron", 0, 20},
    {"anti_lambda", 300, 80}, {"anti_lambda", 5000, 80}, {"anti_lambda", 0, 20}, {"anti_sigma0", 500, 40}, {"anti_xi0", 1000, 80}, {"anti_xi0", 0, 20}};
const Beam* g_beam = &kBeams[0];

class Gun : public G4VUserPrimaryGeneratorAction {
  void GeneratePrimaries(G4Event* e) override {
    G4ParticleGun g(G4ParticleTable::GetParticleTable()->FindParticle(g_beam->particle), 1);
    g.SetParticleEnergy(g_beam->energy);
    g.SetParticlePosition(G4ThreeVector(g_beam->x, -0.2, g_beam->energy > 0 ? g_beam->z : 50));
    g.SetParticleMomentumDirection(G4ThreeVector(0.06, 0, std::sqrt(1 - 0.06 * 0.06)));
    g.GeneratePrimaryVertex(e);
  }
};
class Stacking : public G4UserStackingAction {
  G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* t) override { return of(*t) != nullptr ? fUrgent : fKill; }
};
class Tracking : public G4UserTrackingAction {
  void PreUserTrackingAction(const G4Track*) override {
    ++g_tape.step;
    g_lines = 0;
    g_tape.start(kLengths);
  }
};
class Stepping : public G4UserSteppingAction {
  void UserSteppingAction(const G4Step* s) override {
    const G4Track& t = *s->GetTrack();
    const Processes* g = of(t);
    if (g == nullptr) { return; }
    const G4StepPoint &a = *s->GetPreStepPoint(), &b = *s->GetPostStepPoint();
    const G4VProcess* by = b.GetProcessDefinedStep();
    if (by != nullptr && by == g->p[kGeneral]) {
      const auto* n = static_cast<const G4NeutronGeneralProcess*>(by);
      by = n->fSelectedProc != nullptr ? static_cast<const G4VProcess*>(n->fSelectedProc) : by;
    }
    const auto* d = t.GetDefinition();
    const bool stops = by != nullptr && t.GetTrackStatus() != fStopAndKill && b.GetKineticEnergy() <= 0;
    if (by != nullptr && ((g_lines < kLinesPerTrack && ++g_kind[d->GetParticleName() + by->GetProcessName()] <= kLinesPerKind) || stops)) {
      ++g_lines;
      const G4ThreeVector p = a.GetPosition(), u = a.GetMomentumDirection(), q = b.GetPosition(), v = b.GetMomentumDirection();
      std::fprintf(g_out, "%llu,%s,%s,%.17g,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g",
                   static_cast<unsigned long long>(g_tape.step), d->GetParticleName().c_str(), a.GetMaterial()->GetName().c_str(),
                   a.GetKineticEnergy(), a.GetStepStatus() == fGeomBoundary ? 1 : 0, a.GetGlobalTime(), p.x(), p.y(), p.z(), u.x(), u.y(),
                   u.z(), g_seen.kept, g_seen.begin, g_seen.previous);
      for (int k = 0; k < kSlots; ++k) { std::fprintf(g_out, ",%.17g,%.17g", g_seen.left[k], g_seen.length[k]); }
      const auto* h = dynamic_cast<const G4HadronicProcess*>(by);
      const bool hit = h != nullptr && by != g->p[kGeneral];
      std::string model = hit && h->theInteraction != nullptr ? h->theInteraction->GetModelName() : "-";
      std::fprintf(g_out, ",%.17g,%s,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%d,%d,%s,%d,%d,%.17g", g_tape.set_first,
                   by->GetProcessName().c_str(), static_cast<int>(b.GetStepStatus()), s->GetStepLength(), s->GetTotalEnergyDeposit(),
                   s->GetNonIonizingEnergyDeposit(), b.GetKineticEnergy(), q.x(), q.y(), q.z(), v.x(), v.y(), v.z(), b.GetGlobalTime(),
                   g_tape.n[kPost], static_cast<int>(t.GetTrackStatus()), model.c_str(), hit ? h->targetNucleus.GetZ_asInt() : 0,
                   hit ? h->targetNucleus.GetA_asInt() : 0, g_mass);
      const auto* sec = s->GetSecondaryInCurrentStep();
      std::fprintf(g_out, ",%d", static_cast<int>(sec->size()));
      if (by == g->p[kInelastic] || by->GetProcessName() == "neutronInelastic") {  // the models have their own tests
        std::fprintf(g_out, "\n");
      } else {
        for (const G4Track* k : *sec) {
          const G4ThreeVector w = k->GetMomentumDirection();
          std::fprintf(g_out, ",%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g", k->GetDefinition()->GetPDGEncoding(),
                       k->GetDefinition()->GetAtomicNumber(), k->GetDefinition()->GetAtomicMass(), k->GetKineticEnergy(), w.x(), w.y(),
                       w.z(), k->GetGlobalTime());
        }
        std::fprintf(g_out, "\n");
      }
    }
    for (int& n : g_tape.n) { n = 0; }
    ++g_tape.step;
    g_tape.start(kLengths);
  }
};
}  // namespace

int main(int argc, char** argv) {
  G4Random::setTheEngine(&g_tape);
  G4RunManager run;
  if (argc > 2 && std::string(argv[2]) == "metals") { g_names = kMetals; }
  run.SetUserInitialization(new Block);
  run.SetUserInitialization(make_qbbc(false));
  run.SetUserAction(new Gun);
  run.SetUserAction(new Stacking);
  run.SetUserAction(new Tracking);
  run.SetUserAction(new Stepping);
  run.Initialize();
  run.BeamOn(1);  // the models are given to their processes when the first run begins
  g_out = argc > 1 ? std::fopen(argv[1], "w") : nullptr;
  if (g_out == nullptr) { return 1; }
  std::fprintf(g_out, "step,particle,material,energy,on_face,time,x,y,z,ux,uy,uz,left_kept,left_begin,step_before");
  for (const char* n : {"decay", "general", "elastic", "inelastic"}) { std::fprintf(g_out, ",left_%s,mfp_%s", n, n); }
  std::fprintf(g_out, ",first_number,process,status,length,deposit,non_ionizing,energy_post,qx,qy,qz,vx,vy,vz,time_post,n_post,"
                      "track_status,model,target_z,target_a,mass,secondaries,then of each pdg,z,a,energy,ux,uy,uz,time\n");
  for (const char* pn : {"neutron", "pi0", "kaon0L", "kaon0S", "lambda", "sigma0", "xi0", "eta", "eta_prime", "anti_neutron",
                         "anti_lambda", "anti_sigma0", "anti_xi0"}) {
    auto* pm = G4ParticleTable::GetParticleTable()->FindParticle(pn)->GetProcessManager();
    const G4ProcessVector* pv = pm->GetProcessList();
    Processes g;
    for (std::size_t k = 0; k < pv->size(); ++k) {
      G4VProcess* q = (*pv)[static_cast<G4int>(k)];
      const std::string n = q->GetProcessName();
      auto ends = [&](const char* e) { const std::string x = e; return n.size() >= x.size() && n.compare(n.size() - x.size(), x.size(), x) == 0; };
      if (n == "Decay") { g.p[kDecay] = q; }
      else if (dynamic_cast<G4NeutronGeneralProcess*>(q) != nullptr) { g.p[kGeneral] = q; }
      else if (ends("Elastic")) { g.p[kElastic] = q; }
      else if (ends("Inelastic")) { g.p[kInelastic] = q; }
    }
    auto* m = new Marker("marker");
    pm->AddProcess(m, 1, 9000, 9999);
    g_proc[pm] = g;
    std::printf("%s:", pn);
    for (const auto w : {idxAtRest, idxAlongStep, idxPostStep}) {
      const auto* v = pm->GetProcessVector(w, typeGPIL);
      for (std::size_t k = 0; k < v->size(); ++k) { std::printf(" %s", (*v)[static_cast<G4int>(k)]->GetProcessName().c_str()); }
      std::printf(" |");
    }
    std::printf("\n");
  }
  for (const Beam& b : kBeams) {
    g_beam = &b;
    g_kind.clear();
    run.BeamOn(b.events);
  }
  std::fclose(g_out);
  return 0;
}
