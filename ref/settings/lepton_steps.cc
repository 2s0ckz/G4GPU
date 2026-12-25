// Whole steps of e- and e+ in the running QBBC (P52, docs/RISK.md V1064).
//
// One line per step that G4SteppingManager took: the state before it, what every process proposed, the length and the
// energy it became, and what came out of it. test_lepton_steps puts the port's step_lepton in the same state with the
// same random numbers.
//
// The order of the draws is not the port's (Geant4 scatters before it loses energy), so the numbers come in five
// streams, one for each part of a step: the interaction lengths, multiple scattering's limit, its deflection, the loss, the
// interaction. Three processes that do nothing stand between the real ones and change the stream. A new step draws its
// interaction lengths anew, as the port does. The exponential law has no memory, but Urban's random limit has one: it is drawn
// only if it is shorter than the distance to the next interaction (V1070). Single steps cannot show that, so the tests ask for
// it apart. With "keep" or "keep_metals" the lengths are left as Geant4 keeps them, with the energy its majorant was taken at (V1065);
// test_lepton_steps does not read that file.
// "solids": solids of every kind, one by one in water, and only the steps in or beside them (step_solids.hh, V1263).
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
#include "G4ProductionCutsTable.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4Track.hh"
#include "G4UserSteppingAction.hh"
#include "G4UserTrackingAction.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "Randomize.hh"
#include "G4Cons.hh"
#include "G4Ellipsoid.hh"
#include "G4EllipticalTube.hh"
#include "G4IntersectionSolid.hh"
#include "G4Orb.hh"
#include "G4Para.hh"
#include "G4PhysicalConstants.hh"
#include "G4Polycone.hh"
#include "G4Polyhedra.hh"
#include "G4RotationMatrix.hh"
#include "G4Sphere.hh"
#include "G4SubtractionSolid.hh"
#include "G4SystemOfUnits.hh"
#include "G4ThreeVector.hh"
#include "G4Torus.hh"
#include "G4Trd.hh"
#include "G4TessellatedSolid.hh"
#include "G4TriangularFacet.hh"
#include "G4Tubs.hh"
#include "G4Trap.hh"
#include "G4Tet.hh"
#include "G4Hype.hh"
#include "G4Paraboloid.hh"
#include "G4EllipticalCone.hh"
#include "G4UnionSolid.hh"
#include "repair2531.hh"
#include "step_solids.hh"
#define private public
#define protected public
#include "G4VMscModel.hh"
#include "G4UrbanMscModel.hh"
#include "G4WentzelVIModel.hh"
#include "G4VMultipleScattering.hh"
#include "G4VEnergyLossProcess.hh"
#include "G4VEmProcess.hh"
#include "G4EmModelManager.hh"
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
int g_event_lines = 0;
constexpr int kLinesPerEvent = 400;

/// G4VProcess is read before the switch of its keywords; a member of it can still be named from a class derived from it.
struct Open : G4VProcess {
  static G4double G4VProcess::*left() { return &Open::theNumberOfInteractionLengthLeft; }
};
struct Processes {
  G4VMultipleScattering* msc = nullptr;
  G4UrbanMscModel* urban = nullptr;
  G4WentzelVIModel* wentzel = nullptr;
  G4VEnergyLossProcess *ioni = nullptr, *brem = nullptr;
  G4VEmProcess *annihil = nullptr, *coul = nullptr;
};
Processes g_proc[2];  // e-, e+
bool g_ready = false, g_keep = false, g_solids = false;
int index_of(const G4Track& t) {
  if (!g_ready) { return -1; }
  const int c = t.GetDefinition()->GetPDGEncoding();
  return c == 11 ? 0 : (c == -11 ? 1 : -1);
}

/// What only stands between the DoIts: the numbers of interaction lengths left and Urban's state before and after its limit.
struct Seen {
  double left[4], length[4], tlimit_pre = 0, tlimitmin_pre = 0, safety = 0, tlimit = 0, tlimitmin = 0, range = 0, t = 0, z = 0;
  bool msc = false;
} g_seen;

/// `mfpKinEnergy` of eIoni, eBrem, annihil and CoulombScat before the lengths of this step are asked for; 0 for none, which is
/// also what another material leaves of it.
double g_kept[4];
template <typename P>
double kept(const P* p, const G4Track& t) {
  return p != nullptr && p->currentCouple == t.GetMaterialCutsCouple() && p->mfpKinEnergy < 1e100 ? p->mfpKinEnergy : 0;
}

/// fr*rangeinit is what the port carries; 0 asks for a new one.
double urban_base(const G4UrbanMscModel& u) { return u.firstStep ? 0 : u.fr * u.rangeinit; }

class Marker : public G4VProcess {
 public:
  Marker(const char* name, Part gpil, Part doit) : G4VProcess(name, fUserDefined), gpil_(gpil), doit_(doit) {}
  G4double AlongStepGetPhysicalInteractionLength(const G4Track& t, G4double, G4double, G4double&,
                                                 G4GPILSelection* s) override {
    *s = NotCandidateForSelection;
    const Processes& p = g_proc[index_of(t)];
    if (gpil_ == kLimit) {  // before multiple scattering
      g_seen = Seen{};
      const G4VEnergyLossProcess* loss[2] = {p.ioni, p.brem};
      const G4VEmProcess* em[2] = {p.annihil, p.coul};
      for (int i = 0; i < 2; ++i) {
        g_seen.left[i] = loss[i]->GetNumberOfInteractionLengthLeft();
        g_seen.length[i] = std::min(1e30, loss[i]->GetCurrentInteractionLength());
        g_seen.left[2 + i] = em[i] != nullptr ? em[i]->GetNumberOfInteractionLengthLeft() : -1;
        g_seen.length[2 + i] = em[i] != nullptr ? std::min(1e30, em[i]->GetCurrentInteractionLength()) : 1e30;
      }
      g_seen.tlimit_pre = urban_base(*p.urban);
      g_seen.tlimitmin_pre = p.urban->tlimitmin;
      g_tape.start(kLimit);
    } else if (gpil_ == kScatter) {  // after it
      const bool urban = p.msc->currentModel == p.urban;
      g_seen.msc = p.msc->isActive;
      g_seen.safety = urban ? p.urban->presafety : t.GetStep()->GetPreStepPoint()->GetSafety();
      g_seen.tlimit = urban_base(*p.urban);
      g_seen.tlimitmin = p.urban->tlimitmin;
      g_seen.range = p.ioni->fRange;
      g_seen.t = p.msc->tPathLength;
      g_seen.z = std::min(1e30, p.msc->gPathLength);
    }
    return DBL_MAX;
  }
  G4VParticleChange* AlongStepDoIt(const G4Track& t, const G4Step&) override {
    pParticleChange->Initialize(t);
    g_tape.start(doit_);
    return pParticleChange;
  }
  G4double PostStepGetPhysicalInteractionLength(const G4Track& t, G4double, G4ForceCondition* c) override {
    *c = NotForced;
    if (gpil_ == kLengths) {  // the last to act is the first to be asked
      const Processes& p = g_proc[index_of(t)];
      g_kept[0] = kept(p.ioni, t);
      g_kept[1] = kept(p.brem, t);
      g_kept[2] = kept(p.annihil, t);
      g_kept[3] = kept(p.coul, t);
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
  Part gpil_, doit_;
};

/// The materials of the blocks a, b and c; with "metals" those of the second file.
const char* const kNames[] = {"G4_WATER", "G4_BONE_COMPACT_ICRU", "G4_WATER"};
const char* const kMetals[] = {"G4_Pb", "G4_Al", "G4_POLYETHYLENE"};
const char* const* g_names = kNames;

/// Air, with 100 mm of water from z = 0 and 30 mm of bone behind it, and a tank an electron of 100 MeV stops in.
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

/// "solids": bone in water, the boxes of water in air.
class Solids : public G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto* w = new G4LogicalVolume(new G4Box("w", 12000, 1000, 1000), nist->FindOrBuildMaterial("G4_AIR"), "w");
    auto* top = new G4PVPlacement(nullptr, G4ThreeVector(), w, "w", nullptr, false, 0);
    const auto all = step_solids::make();
    for (std::size_t i = 0; i < all.size(); ++i) {
      auto* a = new G4LogicalVolume(new G4Box("a", step_solids::kHalf, step_solids::kHalf, step_solids::kHalf), nist->FindOrBuildMaterial(g_names[0]), "a");
      new G4PVPlacement(nullptr, G4ThreeVector(step_solids::kApart * static_cast<double>(i), 0, 0), a, "a", w, false, 0);
      new G4PVPlacement(nullptr, G4ThreeVector(), new G4LogicalVolume(all[i], nist->FindOrBuildMaterial(g_names[1]), "s"), "s", a, false, 0);
    }
    return top;
  }
};

struct Beam { const char* particle; double energy; int events; double z; double cosine; double x = 0.3; bool hurry = false; };
/// The rows that are open, and electrons of a photon's energies near the face, some of them on their way out.
/// CoulombScat of a lepton comes once in some 500 m: in the last four every fourth step of more than 100 MeV gets a number of its
/// interaction lengths that ends it within 20 mm.
const Beam kBeams[] = {{"e-", 1000, 30, -5, 1}, {"e+", 1000, 20, -5, 1}, {"e-", 100, 40, -5, 1}, {"e+", 100, 40, -5, 1},
                       {"e-", 6, 60, 1, 0.6}, {"e-", 3, 60, 0.3, -0.5}, {"e-", 1, 80, 0.2, -0.8}, {"e+", 3, 60, 1, 0.6},
                       {"e-", 0.3, 80, 0.1, 0.1}, {"e-", 0.05, 80, 0.01, -0.3}, {"e+", 0.2, 80, 99.95, 0.5},
                       {"e-", 2, 40, 114, 0.5}, {"e-", 130, 20, 0, 1, 2000}, {"e+", 20, 40, -690, 0.2, 2000},
                       {"e-", 1000, 30, -5, 1, 0.3, true}, {"e+", 1000, 30, -5, 1, 0.3, true}, {"e-", 300, 30, -5, 1, 0.3, true},
                       {"e+", 200, 30, 0, 1, 2000, true}};
/// In lead to z = 100, aluminium to 130 and polyethylene. 14 MeV is the energy of the slab of lead of V922.
const Beam kMetalBeams[] = {{"e-", 14, 60, -1, 1}, {"e+", 14, 60, -1, 1}, {"e-", 20, 40, -1, 1}, {"e+", 20, 40, -1, 1},
                            {"e-", 6, 60, -1, 1}, {"e+", 6, 60, -1, 1}, {"e-", 3, 60, 0.2, 0.6}, {"e+", 3, 60, 0.2, -0.5},
                            {"e-", 1, 80, 0.1, 0.3}, {"e+", 1, 80, 0.1, -0.8}, {"e-", 0.2, 80, 0.01, -0.3}, {"e+", 0.1, 60, 0.01, 0.3},
                            {"e-", 14, 60, 99, 1}, {"e+", 14, 60, 100.5, 1}, {"e-", 6, 60, 101, 0.7}, {"e+", 3, 60, 101, 0.7},
                            {"e-", 1, 80, 129.8, 0.4}, {"e+", 0.3, 80, 129.9, -0.4},
                            {"e-", 14, 40, -699, 1, 2000}, {"e+", 14, 40, -699, 1, 2000}, {"e-", 6, 40, -699, 1, 2000}, {"e+", 3, 60, -699, 1, 2000},
                            {"e-", 1, 60, -699.9, 0.5, 2000}, {"e+", 0.2, 60, -699.9, -0.5, 2000},
                            {"e-", 1000, 30, -5, 1}, {"e+", 1000, 30, -5, 1}, {"e-", 100, 40, 100.5, 1}, {"e+", 100, 40, 100.5, 1},
                            {"e-", 100, 40, -699, 1, 2000}, {"e+", 300, 30, -699, 1, 2000},
                            {"e-", 1000, 30, -5, 1, 0.3, true}, {"e+", 300, 30, -5, 1, 0.3, true}};
/// Below 1 keV, where Geant4 takes one more step over the range that is left (V1078): begun there, 1 nm before a face, and in air.
const Beam kColdBeams[] = {{"e-", 0.0009, 1500, 1, 0.5}, {"e+", 0.0009, 1500, 1, 0.5}, {"e-", 0.00005, 500, 1, 0.5}, {"e+", 0.00005, 500, 1, 0.5},
                           {"e-", 0.0009, 1500, 99.999999, 1}, {"e+", 0.0009, 1500, 99.999999, 1}, {"e-", 0.0009, 1000, -5, 1}, {"e+", 0.0009, 1000, -0.01, 1},
                           {"e-", 0.0011, 2000, 1, 0.5}, {"e+", 0.0011, 2000, 1, 0.5}, {"e-", 0.002, 300, -5, 1}, {"e+", 0.002, 300, 129.999999, 1}};
/// Into each solid from the front and from within, off its middle; x is counted from there.
const Beam kSolidBeams[] = {{"e-", 20, 6, -70, 1, 31}, {"e-", 6, 12, 5, 0.6, 36}, {"e+", 3, 12, -8, -0.5, 33}, {"e-", 1, 18, 2, 0.2, 38}, {"e-", 100, 3, -60, 0.9, -45}};
const Beam* g_beam = nullptr;

class Gun : public G4VUserPrimaryGeneratorAction {
  void GeneratePrimaries(G4Event* e) override {
    G4ParticleGun g(G4ParticleTable::GetParticleTable()->FindParticle(g_beam->particle), 1);
    g.SetParticleEnergy(g_beam->energy);
    g.SetParticlePosition(G4ThreeVector(g_beam->x, -0.2, g_beam->z));
    g.SetParticleMomentumDirection(G4ThreeVector(std::sqrt(1 - g_beam->cosine * g_beam->cosine), 0, g_beam->cosine));
    g.GeneratePrimaryVertex(e);
    g_event_lines = 0;
  }
};

void next_step(const G4Track& t, double previous = 0) {
  const int i = index_of(t);
  if (i < 0) { return; }
  ++g_tape.step;
  g_tape.start(kLengths);
  const double coul = g_proc[i].coul->GetCurrentInteractionLength();
  if (!g_keep) {
    for (auto* p : {g_proc[i].ioni, g_proc[i].brem}) { p->*Open::left() = -1; p->mfpKinEnergy = DBL_MAX; }
    for (auto* p : {g_proc[i].annihil, g_proc[i].coul}) {
      if (p != nullptr) { p->*Open::left() = -1; p->mfpKinEnergy = DBL_MAX; }
    }
  }
  if (g_beam->hurry && g_tape.step % 4 == 0 && previous > 0 && coul > 0 && coul < 1e30 && t.GetKineticEnergy() > 100) {
    g_proc[i].coul->*Open::left() = (previous + 0.1 * static_cast<double>(1 + (g_tape.step * 7919) % 200)) / coul;
  }
}
class Tracking : public G4UserTrackingAction {
  void PreUserTrackingAction(const G4Track* t) override { next_step(*t); }
};
class Stepping : public G4UserSteppingAction {
  void UserSteppingAction(const G4Step* s) override {
    const G4Track& t = *s->GetTrack();
    const int i = index_of(t);
    if (i < 0) { return; }
    const G4StepPoint &a = *s->GetPreStepPoint(), &b = *s->GetPostStepPoint();
    const auto* by = b.GetProcessDefinedStep();
    if (a.GetKineticEnergy() > 0 && by != nullptr && g_event_lines < kLinesPerEvent && !(g_solids && a.GetMaterial()->GetName() == "G4_AIR")) {
      ++g_event_lines;
      const G4ThreeVector p = a.GetPosition(), u = a.GetMomentumDirection(), q = b.GetPosition(), v = b.GetMomentumDirection();
      std::fprintf(g_out, "%llu,%s,%s,%.17g,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g", static_cast<unsigned long long>(g_tape.step),
                   i == 0 ? "e-" : "e+", a.GetMaterial()->GetName().c_str(), a.GetKineticEnergy(),
                   a.GetStepStatus() == fGeomBoundary ? 1 : 0, p.x(), p.y(), p.z(), u.x(), u.y(), u.z());
      for (int k = 0; k < 4; ++k) { std::fprintf(g_out, ",%.17g,%.17g", g_seen.left[k], g_seen.length[k]); }
      std::fprintf(g_out, ",%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%s,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g",
                   g_seen.tlimit_pre, g_seen.tlimitmin_pre, g_seen.safety, g_seen.tlimit, g_seen.tlimitmin, g_seen.range, g_seen.t,
                   g_seen.z, by->GetProcessName().c_str(), static_cast<int>(b.GetStepStatus()), s->GetStepLength(),
                   s->GetTotalEnergyDeposit(), b.GetKineticEnergy(), q.x(), q.y(), q.z(), v.x(), v.y(), v.z());
      const auto* sec = s->GetSecondaryInCurrentStep();
      std::fprintf(g_out, ",%d,%d,%d,%d,%d", g_tape.n[kLimit], g_tape.n[kScatter], g_tape.n[kLoss], g_tape.n[kPost],
                   static_cast<int>(sec->size()));
      for (std::size_t k = 0; k < 2; ++k) {
        const bool have = k < sec->size();
        const G4ThreeVector w = have ? (*sec)[k]->GetMomentumDirection() : G4ThreeVector();
        std::fprintf(g_out, ",%.17g,%.17g,%.17g,%.17g", have ? (*sec)[k]->GetKineticEnergy() : 0., w.x(), w.y(), w.z());
      }
      std::fprintf(g_out, ",%.17g,%.17g,%.17g,%.17g\n", g_kept[0], g_kept[1], g_kept[2], g_kept[3]);
      for (int& n : g_tape.n) { n = 0; }
    }
    next_step(t, s->GetStepLength());
  }
};

template <typename T>
T* model_of(G4VMultipleScattering* m) {
  for (auto* e : m->modelManager->models) {
    if (auto* t = dynamic_cast<T*>(e)) { return t; }
  }
  return nullptr;
}
}  // namespace

int main(int argc, char** argv) {
  G4Random::setTheEngine(&g_tape);
  G4RunManager run;
  const std::string mode = argc > 2 ? argv[2] : "";
  const bool metals = mode == "metals" || mode == "keep_metals";
  if (metals) { g_names = kMetals; }
  g_solids = mode == "solids";
  if (g_solids) { run.SetUserInitialization(new Solids); } else { run.SetUserInitialization(new Block); }
  run.SetUserInitialization(make_qbbc(argc > 2 && std::string(argv[2]) == "repair"));
  g_keep = mode == "keep" || mode == "keep_metals" || mode == "cold" || g_solids;
  run.SetUserAction(new Gun);
  run.SetUserAction(new Tracking);
  run.SetUserAction(new Stepping);
  run.Initialize();
  g_beam = &kBeams[6];
  run.BeamOn(1);  // the models are given to their processes when the first run begins
  g_out = argc > 1 ? std::fopen(argv[1], "w") : nullptr;
  if (g_out == nullptr) { return 1; }
  std::fprintf(g_out, "step,particle,material,energy,on_face,x,y,z,ux,uy,uz,left_ioni,mfp_ioni,left_brem,mfp_brem,left_annihil,"
                      "mfp_annihil,left_coul,mfp_coul,tlimit_pre,tlimitmin_pre,safety,tlimit_post,tlimitmin_post,range,msc_t,msc_z,"
                      "process,status,length,deposit,energy_post,qx,qy,qz,vx,vy,vz,n_limit,n_scatter,n_loss,n_post,secondaries,"
                      "e1,x1,y1,z1,e2,x2,y2,z2,kept_ioni,kept_brem,kept_annihil,kept_coul\n");
  for (int i = 0; i < 2; ++i) {
    auto* p = G4ParticleTable::GetParticleTable()->FindParticle(i == 0 ? "e-" : "e+");
    auto* pm = p->GetProcessManager();
    G4ProcessVector* pv = pm->GetProcessList();
    Processes& g = g_proc[i];
    G4VProcess* nuclear = nullptr;
    for (std::size_t k = 0; k < pv->size(); ++k) {
      G4VProcess* q = (*pv)[static_cast<G4int>(k)];
      const G4String& n = q->GetProcessName();
      if (n == "msc") { g.msc = dynamic_cast<G4VMultipleScattering*>(q); }
      if (n == "eIoni") { g.ioni = dynamic_cast<G4VEnergyLossProcess*>(q); }
      if (n == "eBrem") { g.brem = dynamic_cast<G4VEnergyLossProcess*>(q); }
      if (n == "annihil") { g.annihil = dynamic_cast<G4VEmProcess*>(q); }
      if (n == "CoulombScat") { g.coul = dynamic_cast<G4VEmProcess*>(q); }
      if (n == "electronNuclear" || n == "positronNuclear") { nuclear = q; }
    }
    g.urban = model_of<G4UrbanMscModel>(g.msc);
    g.wentzel = model_of<G4WentzelVIModel>(g.msc);
    if (g.urban == nullptr || g.wentzel == nullptr || g.ioni == nullptr || g.brem == nullptr || g.coul == nullptr) { return 1; }
    // Transportation 0, multiple scattering 1, ionisation 2. The lengths are asked for in the reverse order.
    auto* before = new Marker("before_msc", kScatter, kScatter);
    pm->AddProcess(before);
    pm->SetProcessOrderingToSecond(before, idxAlongStep);
    pm->AddProcess(new Marker("before_loss", kLimit, kLoss), -1, 1, -1);
    pm->AddProcess(new Marker("after_loss", kLengths, kPost), -1, 9000, -1);
    pm->AddProcess(new Marker("first", kLengths, kPost), -1, -1, 9999);  // sees the energies kept, before the first length
    pm->SetProcessActivation(nuclear, false);  // last: a process added finds a hole in the lists otherwise
    for (auto type : {typeGPIL, typeDoIt}) {
      const G4ProcessVector* v = pm->GetAlongStepProcessVector(type);
      std::printf("%s", type == typeGPIL ? "GPIL:" : "DoIt:");
      for (std::size_t k = 0; k < v->size(); ++k) { std::printf(" %s", (*v)[static_cast<G4int>(k)]->GetProcessName().c_str()); }
      std::printf("\n");
    }
  }
  const auto* cuts = G4ProductionCutsTable::GetProductionCutsTable();
  for (std::size_t i = 0; i < cuts->GetTableSize(); ++i) {
    std::printf("cuts %s", cuts->GetMaterialCutsCouple(static_cast<G4int>(i))->GetMaterial()->GetName().c_str());
    for (std::size_t k = 0; k < 3; ++k) { std::printf(" %.15g", (*cuts->GetEnergyCutsVector(k))[i]); }
    std::printf("\n");
  }
  g_ready = true;
  std::vector<Beam> beams(std::begin(kBeams), std::end(kBeams));
  if (metals) { beams.assign(std::begin(kMetalBeams), std::end(kMetalBeams)); }
  if (mode == "cold") { beams.assign(std::begin(kColdBeams), std::end(kColdBeams)); }
  if (g_solids) {
    beams.clear();
    for (std::size_t i = 0; i < step_solids::make().size(); ++i) { for (Beam b : kSolidBeams) { b.x += step_solids::kApart * static_cast<double>(i); beams.push_back(b); } }
  }
  for (const Beam& b : beams) {
    g_beam = &b;
    run.BeamOn(b.events);
  }
  std::fclose(g_out);
  return 0;
}
