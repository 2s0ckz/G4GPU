// Whole steps of muons, charged hadrons and ions in the running QBBC (P52, docs/RISK.md V1066): one line per step
// G4SteppingManager took, as lepton_steps.cc writes them for e- and e+, with the same five streams of random numbers.
//
// Nothing of Geant4's is reset here. What a process keeps from step to step - the energy its majorant was taken at and the
// number of interaction lengths left - is written as it is when the step begins, and test_hadron_steps starts from it.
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
#include "G4IonTable.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4PVPlacement.hh"
#include "G4ProcessManager.hh"
#include "G4ProcessVector.hh"
#include "G4ProductionCutsTable.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4Track.hh"
#include "G4UserSteppingAction.hh"
#include "G4UserTrackingAction.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "Randomize.hh"
#include "repair2531.hh"
#include "solid_world.hh"
#define private public
#define protected public
#include "G4VMscModel.hh"
#include "G4UrbanMscModel.hh"
#include "G4WentzelVIModel.hh"
#include "G4VMultipleScattering.hh"
#include "G4VEnergyLossProcess.hh"
#include "G4VEmProcess.hh"
#include "G4EmModelManager.hh"
#include "G4HadronicProcess.hh"
#undef private
#undef protected

namespace {

enum Part : int { kLengths = 0, kLimit = 1, kScatter = 2, kLoss = 3, kPost = 4 };

/// splitmix64 from the number of the step and the part of it.
class Tape : public CLHEP::HepRandomEngine {
 public:
  void start(Part part) { x_ = (step * 8 + part) * 0x9E3779B97F4A7C15ull ^ 0x5252525252525252ull; n[part] = 0; part_ = part; }
  double flat() override {
    ++n[part_];
    x_ += 0x9E3779B97F4A7C15ull;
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
  int n[5] = {};

 private:
  std::uint64_t x_ = 0;
  Part part_ = kLengths;
};
Tape g_tape;
std::FILE* g_out = nullptr;
int g_lines = 0;
constexpr int kLinesPerTrack = 60, kLinesPerKind = 150;
std::map<std::string, int> g_kind;  // lines of this beam by species and process

/// In the order the port draws their lengths.
enum Slot : int { kIoni = 0, kDecay, kCoul, kElastic, kInelastic, kMuNuc, kMuBrem, kMuPair, kSlots };
struct Processes {
  G4VMultipleScattering* msc = nullptr;
  G4UrbanMscModel* urban = nullptr;
  G4VProcess* p[kSlots] = {};
};
std::map<const G4ProcessManager*, Processes> g_proc;
const Processes* of(const G4Track& t) {
  const auto it = g_proc.find(t.GetDefinition()->GetProcessManager());
  return it == g_proc.end() ? nullptr : &it->second;
}

/// The energy a process keeps, 0 for none - and none is also what another material leaves of it when the lengths are asked for.
double kept(const G4VProcess* p, const G4Track& t) {
  double e = DBL_MAX;
  if (auto* a = dynamic_cast<const G4VEnergyLossProcess*>(p)) {
    if (a->currentCouple == t.GetMaterialCutsCouple()) { e = a->mfpKinEnergy; }
  } else if (auto* b = dynamic_cast<const G4VEmProcess*>(p)) {
    if (b->currentCouple == t.GetMaterialCutsCouple()) { e = b->mfpKinEnergy; }
  } else if (auto* c = dynamic_cast<const G4HadronicProcess*>(p)) {
    if (c->currentMat == t.GetMaterial()) { e = c->mfpKinEnergy; }
  }
  return e < 1e100 ? e : 0;
}

struct Open : G4VProcess {  // the two numbers G4VProcess keeps to itself and its processes
  static G4double& left(G4VProcess* p) { return p->*(&Open::theNumberOfInteractionLengthLeft); }
  static G4double length(G4VProcess* p) { return p->*(&Open::currentInteractionLength); }
};
struct Beam { const char* particle; double energy; int events; double z; double cosine; double x = 0.3; int ion_z = 0, ion_a = 0; double near = 0; };

extern const Beam* g_beam;  // below, with the beams

/// Every third step one process, each in its turn, is given a number of interaction lengths that ends it within 5 mm:
/// most of these processes would not be seen once in a table of this size. The number is read below as any other is.
void hurry(const Processes& g, double previous) {
  if (g_beam->near > 0) {  // every step an elastic scattering 1 to 25 times this far away, mm
    G4VProcess* e = g.p[kElastic];
    if (e != nullptr && Open::left(e) > 0 && Open::length(e) > 0 && Open::length(e) < DBL_MAX) {
      Open::left(e) = (previous + g_beam->near * static_cast<double>(1 + (g_tape.step * 7919) % 25)) / Open::length(e);
    }
    return;
  }
  if (g_tape.step % 3 != 0) { return; }
  G4VProcess* p = g.p[(g_tape.step / 3) % kSlots];
  if (p == nullptr || Open::left(p) <= 0 || !(Open::length(p) > 0)
      || Open::length(p) >= DBL_MAX) { return; }
  const double want = 0.02 * static_cast<double>(1 + (g_tape.step * 7919) % 250);
  Open::left(p) = (previous + want) / Open::length(p);
}

double g_computed = 0;  // the scaled energy the ionisation's majorant was computed at, as long as the process keeps it

struct Seen {
  double computed = 0;
  double kept[kSlots] = {}, left[kSlots] = {}, length[kSlots] = {};
  double tlimit_pre = 0, safety = 0, tlimit = 0, range = 0, e_along = 0;
  G4ThreeVector u_along;
} g_seen;

class Marker : public G4VProcess {
 public:
  enum Where { kFirst, kBeforeMsc, kBeforeLoss, kAfterLoss };
  Marker(const char* name, Where w) : G4VProcess(name, fUserDefined), w_(w) {}
  G4double AlongStepGetPhysicalInteractionLength(const G4Track& t, G4double, G4double, G4double&, G4GPILSelection* s) override {
    *s = NotCandidateForSelection;
    const Processes& g = *of(t);
    if (w_ == kBeforeLoss) {  // the lengths are asked for in the reverse order: ionisation has answered, scattering has not
      for (int i = 0; i < kSlots; ++i) {
        const double l = g.p[i] != nullptr ? g.p[i]->GetCurrentInteractionLength() : DBL_MAX;
        g_seen.left[i] = g.p[i] != nullptr && l < DBL_MAX ? g.p[i]->GetNumberOfInteractionLengthLeft() : -1;
        g_seen.length[i] = std::min(1e30, l);
      }
      const auto* ioni = static_cast<const G4VEnergyLossProcess*>(g.p[kIoni]);
      if (kept(ioni, t) != g_seen.kept[kIoni]) { g_computed = t.GetKineticEnergy() * ioni->massRatio; }
      g_seen.tlimit_pre = g.urban != nullptr ? g.urban->tlimit : 0;
      g_tape.start(kLimit);
    } else if (w_ == kBeforeMsc) {
      g_seen.safety = g.urban != nullptr ? g.urban->presafety : t.GetStep()->GetPreStepPoint()->GetSafety();
      g_seen.tlimit = g.urban != nullptr ? g.urban->tlimit : 0;
      g_seen.range = static_cast<G4VEnergyLossProcess*>(g.p[kIoni])->fRange;
    }
    return DBL_MAX;
  }
  G4VParticleChange* AlongStepDoIt(const G4Track& t, const G4Step& s) override {
    pParticleChange->Initialize(t);
    if (w_ == kAfterLoss) {
      g_seen.e_along = s.GetPostStepPoint()->GetKineticEnergy();
      g_seen.u_along = s.GetPostStepPoint()->GetMomentumDirection();
    }
    g_tape.start(w_ == kBeforeMsc ? kScatter : (w_ == kBeforeLoss ? kLoss : kPost));
    return pParticleChange;
  }
  G4double PostStepGetPhysicalInteractionLength(const G4Track& t, G4double previous, G4ForceCondition* c) override {
    *c = NotForced;
    if (w_ == kFirst) {
      g_seen = Seen{};
      const Processes& g = *of(t);
      hurry(g, previous);
      for (int i = 0; i < kSlots; ++i) { g_seen.kept[i] = g.p[i] != nullptr ? kept(g.p[i], t) : 0; }
      if (!(g_seen.kept[kIoni] > 0)) { g_computed = 0; }
      g_seen.computed = g_computed;
    }
    return DBL_MAX;
  }
  G4VParticleChange* PostStepDoIt(const G4Track&, const G4Step&) override { return nullptr; }
  G4double AtRestGetPhysicalInteractionLength(const G4Track&, G4ForceCondition* c) override {
    *c = NotForced;
    return DBL_MAX;
  }
  G4VParticleChange* AtRestDoIt(const G4Track&, const G4Step&) override { return nullptr; }

 private:
  Where w_;
};

/// The materials of the blocks a, b and c; with "metals" those of the second file (lepton_steps.cc).
const char* const kNames[] = {"G4_WATER", "G4_BONE_COMPACT_ICRU", "G4_WATER"};
const char* const kMetals[] = {"G4_Pb", "G4_Al", "G4_POLYETHYLENE"};
const char* const* g_names = kNames;
bool g_solids = false;  ///< "solids": solids of every kind one by one in water (solid_world.hh, V1243)

/// Air, with 100 mm of water from z = 0 and 30 mm of bone behind it, and a tank an electron of 100 MeV stops in.
class Block : public G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    if (g_solids) { return build_solid_world(); }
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

const Beam kBeams[] = {
    {"proton", 150, 60, -5, 1}, {"proton", 10, 60, 1, 0.5}, {"proton", 1000, 40, -5, 1}, {"proton", 3, 40, 99.9, 0.7},
    {"proton", 60, 20, 0, 1, 2000}, {"pi+", 200, 50, -5, 1}, {"pi-", 50, 50, -5, 1}, {"pi+", 1000, 30, -5, 1},
    {"kaon+", 300, 40, -5, 1}, {"kaon-", 100, 40, -5, 1}, {"mu-", 100, 60, -5, 1}, {"mu+", 1000, 40, -5, 1},
    {"mu-", 10000, 60, -5, 1}, {"mu+", 5, 40, 1, 0.5}, {"alpha", 400, 40, -5, 1}, {"alpha", 1200, 30, -5, 1},
    {"alpha", 5, 40, 0.01, 0.5}, {"triton", 300, 50, -5, 1}, {"deuteron", 200, 50, -5, 1}, {"He3", 300, 40, -5, 1},
    {"ion", 1200, 40, -5, 1, 0.3, 6, 12}, {"ion", 3600, 40, -5, 1, 0.3, 6, 12}, {"ion", 16800, 30, -5, 1, 0.3, 26, 56},
    {"anti_proton", 100, 40, -5, 1},
    // Urban's limit is 0.2 of the range or of the transport mean free path at the last face, whichever is more. Only an ion of some
    // 10 keV scatters so much that it is less than the loss allows, and then an interaction can still be nearer than both (V1066).
    {"alpha", 0.02, 300, -1e-5, 1, 0.3, 0, 0, 1e-6}, {"ion", 0.03, 300, -1e-5, 1, 0.3, 6, 12, 1e-6},
    // A C12 whose ionisation keeps its majorant while its energy falls from 1.25 of the peak to it: as a rule the ionisation
    // itself ends such a step and forgets it (V1068).
    {"ion", 12, 150, -0.01, 1, 0.3, 6, 12, 1e-4},
    // hBrems and hPairProd (P53): from 100 MeV, and from 1.1, 3.9 and 7.5 GeV.
    {"pi+", 20000, 60, -5, 1}, {"pi-", 5000, 60, -5, 1}, {"kaon+", 30000, 60, -5, 1}, {"kaon-", 20000, 60, -5, 1},
    {"proton", 50000, 60, -5, 1}, {"anti_proton", 30000, 60, -5, 1}};
/// In lead to z = 100, aluminium to 130 and polyethylene.
const Beam kMetalBeams[] = {
    {"proton", 150, 60, -5, 1}, {"proton", 10, 60, 1, 0.5}, {"proton", 1000, 40, -5, 1}, {"proton", 60, 40, 101, 0.8}, {"proton", 5, 40, 101, 0.7},
    {"proton", 100, 40, -699, 1, 2000}, {"proton", 5, 40, -699, 0.5, 2000}, {"pi+", 200, 50, -5, 1}, {"pi-", 50, 50, 101, 1}, {"pi+", 100, 40, -699, 1, 2000},
    {"kaon+", 300, 40, -5, 1}, {"kaon-", 100, 40, -699, 1, 2000}, {"mu-", 100, 60, -5, 1}, {"mu-", 300, 60, -5, 1}, {"mu+", 1000, 40, -5, 1},
    {"mu-", 10000, 60, -5, 1}, {"mu+", 5, 40, 1, 0.5}, {"mu-", 30, 40, 101, 1}, {"mu+", 20, 40, -699, 1, 2000},
    {"alpha", 400, 40, -5, 1}, {"alpha", 1200, 30, -5, 1}, {"alpha", 5, 40, 0.01, 0.5}, {"alpha", 100, 40, 101, 1}, {"alpha", 200, 40, -699, 1, 2000},
    {"triton", 300, 50, -5, 1}, {"triton", 100, 40, 101, 1}, {"deuteron", 200, 50, -5, 1}, {"deuteron", 100, 40, -699, 1, 2000},
    {"He3", 300, 40, -5, 1}, {"He3", 200, 40, -699, 1, 2000}, {"ion", 1200, 40, -5, 1, 0.3, 6, 12}, {"ion", 3600, 40, -5, 1, 0.3, 6, 12},
    {"ion", 1200, 40, 101, 1, 0.3, 6, 12}, {"ion", 1800, 40, -699, 1, 2000, 6, 12}, {"ion", 16800, 30, -5, 1, 0.3, 26, 56},
    {"ion", 16800, 30, -699, 1, 2000, 26, 56}, {"anti_proton", 100, 40, -5, 1}, {"anti_proton", 50, 40, -699, 1, 2000},
    {"pi+", 20000, 60, -5, 1}, {"kaon-", 20000, 60, -5, 1}, {"proton", 50000, 60, -5, 1}, {"proton", 50000, 40, -699, 1, 2000}};
/// The charged hyperons and the antinuclei (V1077), a recording of their own, in either set of materials.
const Beam kStrangeBeams[] = {
    {"sigma+", 200, 80, -5, 1}, {"sigma+", 1000, 80, -5, 1}, {"sigma+", 20, 60, 1, 0.5}, {"sigma-", 200, 80, -5, 1}, {"sigma-", 1000, 60, 101, 1},
    {"sigma-", 20, 60, 1, 0.5}, {"xi-", 300, 80, -5, 1}, {"xi-", 3000, 80, -5, 1}, {"xi-", 20, 60, 1, 0.5}, {"omega-", 400, 80, -5, 1},
    {"omega-", 3000, 80, -5, 1}, {"omega-", 20, 60, 1, 0.5}, {"anti_sigma+", 300, 80, -5, 1}, {"anti_sigma+", 3000, 80, -5, 1},
    {"anti_sigma-", 300, 80, -5, 1}, {"anti_sigma-", 3000, 80, -5, 1}, {"anti_xi-", 1000, 80, -5, 1}, {"anti_xi-", 30, 60, 1, 0.5},
    {"anti_omega-", 1000, 80, -5, 1}, {"anti_omega-", 30, 60, 1, 0.5}, {"anti_deuteron", 200, 60, -5, 1}, {"anti_deuteron", 2000, 60, -5, 1},
    {"anti_deuteron", 20, 60, 1, 0.5}, {"anti_deuteron", 200, 40, 0, 1, 2000}, {"anti_triton", 300, 60, -5, 1}, {"anti_triton", 3000, 60, -5, 1},
    {"anti_triton", 20, 60, 1, 0.5}, {"anti_He3", 600, 60, -5, 1}, {"anti_He3", 3000, 60, -5, 1}, {"anti_He3", 60, 60, 1, 0.5},
    {"anti_alpha", 800, 60, -5, 1}, {"anti_alpha", 4000, 60, -5, 1}, {"anti_alpha", 60, 60, 1, 0.5}, {"anti_alpha", 800, 40, 0, 1, 2000}};
/// Hyperons that stop within their lifetime (V1075), a recording of their own: about one in 200 has a decay limit the step in which the loss
/// takes all its energy, and then does not decay in it.
const Beam kSlowBeams[] = {
    {"xi-", 0.2, 3000, 1, 0.5}, {"omega-", 0.2, 3000, 1, 0.5}, {"sigma-", 0.2, 3000, 1, 0.5}, {"sigma+", 0.2, 3000, 1, 0.5},
    {"anti_sigma-", 0.2, 3000, 1, 0.5}, {"anti_sigma+", 0.2, 3000, 1, 0.5}, {"xi-", 0.5, 2000, -5, 1}, {"omega-", 0.5, 2000, -5, 1}};
/// Below 1 keV, where Geant4 takes one more step over the range that is left (V1075): begun there, 1 nm before a face, and scattered to it
/// by an elastic scattering, whose recoil may be as light as the hadron. These begin in the air 1e-5 mm before the water, for the lengths that
/// are shortened are drawn in a track's first step.
const Beam kColdBeams[] = {
    {"proton", 0.0009, 40, 1, 0.5}, {"proton", 0.00005, 40, 1, 0.5}, {"proton", 0.0009, 80, 99.999999, 1}, {"proton", 0.0009, 40, -1e-6, 1},
    {"proton", 0.002, 1500, -1e-5, 1, 0.3, 0, 0, 1e-6}, {"proton", 0.005, 1000, -1e-5, 1, 0.3, 0, 0, 1e-6}, {"deuteron", 0.0009, 40, 1, 0.5},
    {"deuteron", 0.002, 1000, -1e-5, 1, 0.3, 0, 0, 1e-6}, {"triton", 0.0009, 40, 1, 0.5}, {"triton", 0.002, 600, -1e-5, 1, 0.3, 0, 0, 1e-6},
    {"He3", 0.0009, 40, 1, 0.5}, {"alpha", 0.0009, 40, 1, 0.5}, {"alpha", 0.003, 1000, -1e-5, 1, 0.3, 0, 0, 1e-6}, {"ion", 0.0009, 40, 1, 0.5, 0.3, 6, 12},
    {"ion", 0.005, 600, -1e-5, 1, 0.3, 6, 12, 1e-6}, {"mu-", 0.0009, 60, 1, 0.5}, {"mu+", 0.0009, 60, 99.999999, 1}, {"pi+", 0.0009, 60, 1, 0.5},
    {"pi-", 0.0009, 60, 1, 0.5}, {"pi-", 0.0015, 1500, -1e-5, 1, 0.3, 0, 0, 1e-6}, {"kaon+", 0.0009, 60, 1, 0.5}, {"kaon-", 0.0009, 60, 1, 0.5},
    {"kaon-", 0.002, 600, -1e-5, 1, 0.3, 0, 0, 1e-6}, {"anti_proton", 0.0009, 60, 1, 0.5}};
// Nuclei without a ground state in G4ENSDFSTATE, to which G4IonTable::CreateIon gives spin 0 (docs/RISK.md V985).
const Beam kBareBeams[] = {{"ion", 4000, 60, 1, 0.5, 0.3, 1, 4}, {"ion", 3000, 60, 1, 0.5, 0.3, 3, 10}, {"ion", 9000, 60, 1, 0.5, 0.3, 6, 19}, {"ion", 25000, 60, 99, -0.5, 0.3, 8, 25}};
/// Into each solid from the front and from within, off its middle; x is counted from there. mu, pi and p scatter by WentzelVI, the others by Urban.
const Beam kSolidBeams[] = {
    {"mu-", 60, 4, -90, 1, 31}, {"mu+", 5, 6, 5, 0.6, 36}, {"proton", 100, 4, -70, 1, -28}, {"proton", 15, 6, -8, -0.5, 33}, {"pi+", 40, 3, 2, 0.2, 38},
    {"alpha", 300, 4, -60, 0.9, -45}, {"deuteron", 40, 5, 5, 0.6, 36}, {"triton", 30, 3, -8, -0.5, -30}, {"ion", 1500, 3, -70, 1, 31, 6, 12}};
const Beam* g_beam = &kBeams[0];

class Gun : public G4VUserPrimaryGeneratorAction {
  void GeneratePrimaries(G4Event* e) override {
    auto* p = g_beam->ion_z > 0 ? G4IonTable::GetIonTable()->GetIon(g_beam->ion_z, g_beam->ion_a, 0.0)
                                : G4ParticleTable::GetParticleTable()->FindParticle(g_beam->particle);
    G4ParticleGun g(p, 1);
    if (g_beam->ion_z > 0) { g.SetParticleCharge(g_beam->ion_z); }
    g.SetParticleEnergy(g_beam->energy);
    g.SetParticlePosition(G4ThreeVector(g_beam->x, -0.2, g_beam->z));
    g.SetParticleMomentumDirection(G4ThreeVector(std::sqrt(1 - g_beam->cosine * g_beam->cosine), 0, g_beam->cosine));
    g.GeneratePrimaryVertex(e);
  }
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
    if (of(t) == nullptr) { return; }
    const G4StepPoint &a = *s->GetPreStepPoint(), &b = *s->GetPostStepPoint();
    const auto* by = b.GetProcessDefinedStep();
    if (a.GetKineticEnergy() > 0 && by != nullptr && g_lines < kLinesPerTrack && !(g_solids && a.GetMaterial()->GetName() == "G4_AIR")
        && ++g_kind[(t.GetDefinition()->IsGeneralIon() ? "ion" : t.GetDefinition()->GetParticleName()) + by->GetProcessName()] <= (g_solids ? kLinesPerKind / 6 : kLinesPerKind)) {
      ++g_lines;
      const auto* d = t.GetDefinition();
      const G4ThreeVector p = a.GetPosition(), u = a.GetMomentumDirection(), q = b.GetPosition(), v = b.GetMomentumDirection();
      std::fprintf(g_out, "%llu,%s,%d,%d,%s,%.17g,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g", static_cast<unsigned long long>(g_tape.step),
                   d->GetParticleName().c_str(), d->GetAtomicNumber(), d->GetAtomicMass(), a.GetMaterial()->GetName().c_str(),
                   a.GetKineticEnergy(), a.GetStepStatus() == fGeomBoundary ? 1 : 0, p.x(), p.y(), p.z(), u.x(), u.y(), u.z());
      for (int k = 0; k < kSlots; ++k) { std::fprintf(g_out, ",%.17g,%.17g,%.17g", g_seen.kept[k], g_seen.left[k], g_seen.length[k]); }
      std::fprintf(g_out, ",%.17g,%.17g,%.17g,%.17g,%s,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%d,%d,%d,%d,%d",
                   g_seen.tlimit_pre, g_seen.safety, g_seen.tlimit, g_seen.range, by->GetProcessName().c_str(),
                   static_cast<int>(b.GetStepStatus()), s->GetStepLength(), s->GetTotalEnergyDeposit(), b.GetKineticEnergy(), q.x(),
                   q.y(), q.z(), v.x(), v.y(), v.z(), g_tape.n[kLimit], g_tape.n[kScatter], g_tape.n[kLoss], g_tape.n[kPost],
                   static_cast<int>(t.GetTrackStatus()));
      const auto* sec = s->GetSecondaryInCurrentStep();
      std::fprintf(g_out, ",%d", static_cast<int>(sec->size()));
      for (std::size_t k = 0; k < 2; ++k) {
        const bool have = k < sec->size();
        const G4ThreeVector w = have ? (*sec)[k]->GetMomentumDirection() : G4ThreeVector();
        std::fprintf(g_out, ",%.17g,%.17g,%.17g,%.17g", have ? (*sec)[k]->GetKineticEnergy() : 0., w.x(), w.y(), w.z());
      }
      std::fprintf(g_out, ",%.17g,%.17g,%.17g,%.17g,%.17g\n", g_seen.e_along, g_seen.u_along.x(), g_seen.u_along.y(), g_seen.u_along.z(),
                   g_seen.computed);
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
  const std::string mode = argc > 2 ? argv[2] : "";
  const bool slow = mode == "slow", strange = slow || mode == "strange" || mode == "strange_metals", metals = mode == "metals" || mode == "strange_metals";
  if (metals) { g_names = kMetals; }
  g_solids = mode == "solids";
  const bool fine = mode == "fine" || mode == "fine_cold";  // the port's default: problem 2531 repaired, 50 points per decade, the long rule above 1e-6 (V1245)
  run.SetUserInitialization(new Block);
  run.SetUserInitialization(make_qbbc(mode == "repair" || fine, fine));
  run.SetUserAction(new Gun);
  run.SetUserAction(new Tracking);
  run.SetUserAction(new Stepping);
  run.Initialize();
  run.BeamOn(1);  // the models are given to their processes when the first run begins
  if (fine) { refine_delta_rates(); }
  g_out = argc > 1 ? std::fopen(argv[1], "w") : nullptr;
  if (g_out == nullptr) { return 1; }
  std::fprintf(g_out, "step,particle,Z,A,material,energy,on_face,x,y,z,ux,uy,uz");
  for (const char* n : {"ioni", "decay", "coul", "elastic", "inelastic", "munuc", "mubrem", "mupair"}) {
    std::fprintf(g_out, ",kept_%s,left_%s,mfp_%s", n, n, n);
  }
  std::fprintf(g_out, ",tlimit_pre,safety,tlimit_post,range,process,status,length,deposit,energy_post,qx,qy,qz,vx,vy,vz,n_limit,"
                      "n_scatter,n_loss,n_post,track_status,secondaries,e1,x1,y1,z1,e2,x2,y2,z2,e_along,ax,ay,az,computed_ioni\n");
  std::vector<const char*> names = {"proton", "anti_proton", "pi+", "pi-", "kaon+", "kaon-", "mu+", "mu-", "deuteron", "triton", "He3", "alpha",
                                    "GenericIon"};
  if (strange) {
    names = {"sigma+", "sigma-", "xi-", "omega-", "anti_sigma+", "anti_sigma-", "anti_xi-", "anti_omega-", "anti_deuteron", "anti_triton",
             "anti_He3", "anti_alpha"};
  }
  for (const char* pn : names) {
    auto* pm = G4ParticleTable::GetParticleTable()->FindParticle(pn)->GetProcessManager();
    const G4ProcessVector* pv = pm->GetProcessList();
    Processes g;
    for (std::size_t k = 0; k < pv->size(); ++k) {
      G4VProcess* q = (*pv)[static_cast<G4int>(k)];
      const std::string n = q->GetProcessName();
      auto ends = [&](const char* e) { const std::string x = e; return n.size() >= x.size() && n.compare(n.size() - x.size(), x.size(), x) == 0; };
      if (auto* m = dynamic_cast<G4VMultipleScattering*>(q)) { g.msc = m; }
      else if (ends("Ioni")) { g.p[kIoni] = q; }
      else if (n == "Decay") { g.p[kDecay] = q; }
      else if (n == "CoulombScat") { g.p[kCoul] = q; }
      else if (ends("Elastic")) { g.p[kElastic] = q; }
      else if (ends("Inelastic")) { g.p[kInelastic] = q; }
      else if (n == "muonNuclear") { g.p[kMuNuc] = q; }
      else if (n == "muBrems" || n == "hBrems") { g.p[kMuBrem] = q; }
      else if (n == "muPairProd" || n == "hPairProd") { g.p[kMuPair] = q; }
    }
    if (g.msc == nullptr || g.p[kIoni] == nullptr) { return 1; }
    for (auto* e : g.msc->modelManager->models) { if (auto* u = dynamic_cast<G4UrbanMscModel*>(e)) { g.urban = u; } }
    auto* before = new Marker("before_msc", Marker::kBeforeMsc);
    pm->AddProcess(before);
    pm->SetProcessOrderingToSecond(before, idxAlongStep);
    pm->AddProcess(new Marker("before_loss", Marker::kBeforeLoss), -1, 1, -1);
    pm->AddProcess(new Marker("after_loss", Marker::kAfterLoss), -1, 9000, -1);
    pm->AddProcess(new Marker("first", Marker::kFirst), -1, -1, 9999);
    g_proc[pm] = g;
    std::printf("%s:", pn);
    for (std::size_t k = 0; k < pm->GetAlongStepProcessVector(typeDoIt)->size(); ++k) {
      const auto* q = (*pm->GetAlongStepProcessVector(typeDoIt))[static_cast<G4int>(k)];
      std::printf(" %s", q == nullptr ? "-" : q->GetProcessName().c_str());
    }
    std::printf(" |");
    for (std::size_t k = 0; k < pm->GetPostStepProcessVector(typeGPIL)->size(); ++k) {
      const auto* q = (*pm->GetPostStepProcessVector(typeGPIL))[static_cast<G4int>(k)];
      std::printf(" %s", q == nullptr ? "-" : q->GetProcessName().c_str());
    }
    std::printf("\n");
  }
  std::vector<Beam> beams(std::begin(kBeams), std::end(kBeams));
  if (metals) { beams.assign(std::begin(kMetalBeams), std::end(kMetalBeams)); }
  if (strange) { beams.assign(std::begin(kStrangeBeams), std::end(kStrangeBeams)); }
  if (slow) { beams.assign(std::begin(kSlowBeams), std::end(kSlowBeams)); }
  if (mode == "cold" || mode == "fine_cold") { beams.assign(std::begin(kColdBeams), std::end(kColdBeams)); }
  if (mode == "bare") { beams.assign(std::begin(kBareBeams), std::end(kBareBeams)); }
  if (g_solids) {
    beams.clear();
    for (std::size_t i = 0; i < step_solids::make().size() + 2; ++i) { for (Beam b : kSolidBeams) { b.x += step_solids::kApart * static_cast<double>(i); beams.push_back(b); } }
  }
  for (const Beam& b : beams) {
    g_beam = &b;
    g_kind.clear();
    run.BeamOn(b.events);
  }
  std::fclose(g_out);
  return 0;
}
