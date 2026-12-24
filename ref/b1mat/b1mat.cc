// Example B1 with ONE macro command added - /B1/det/material <NIST name> - for P27's acceptance
// sweep (docs/RISK.md V336): the Geant4 11.1.1 side of every row, QBBC as it ships.
//
// WHY A BUILD OF ITS OWN. ref/B1build, the Geant4 B1 that ref/run/runb1.bat runs, compiles the
// files of the Geant4 SOURCE TREE's examples/basic/B1 - the user's install, which nothing in this
// repository edits. So the command is added here the way ref/b1ion adds its counters: Geant4's own
// B1 sources compiled unchanged, and what is ours is this file. The sweep needs the scoring
// trapezoid (Shape2) in six materials; Geant4's B1 hard-codes G4_BONE_COMPACT_ICRU, and the port's
// examples/B1 got the same command in its DetectorConstruction.
//
// HOW. `MaterialDetectorConstruction` IS Geant4's B1::DetectorConstruction: its Construct() calls
// B1's, then - only if the command named a material - sets that material on the logical volume B1
// made the scoring volume (`fScoringVolume`, protected in B1's header for exactly this kind of
// derived class). Everything else B1 builds, places and scores is B1's own code. The command is a
// G4UIcmdWithAString available in G4State_PreInit only, so it must come before /run/initialize, as
// on the port's side; it is not broadcast, because only the master constructs the geometry (the
// workers share the master's logical volumes).
//
// WITH THE COMMAND UNSET THIS IS GEANT4'S exampleB1 TO THE DIGIT: the main below is
// exampleB1.cc's batch path - G4RunManagerFactory's default run manager (so G4FORCE_RUN_MANAGER_
// TYPE and G4FORCENUMBEROFTHREADS act as they do on ref/B1build), QBBC at verbose 1, B1's own
// ActionInitialization - less the visualisation manager, which draws no random number. V336
// records the shipped macro's dose from both executables.
//
// One difference the command does make, and it is not physics: B1's Construct() still builds
// G4_BONE_COMPACT_ICRU before this class replaces it, so the material table carries bone (and
// its elements Mg, P, S, Ca) on every run. A material no volume uses has no couple, no table and
// no step; Geant4's element-wise cross-section loaders may read its elements' data at
// initialisation, which costs start-up time and moves no dose.
//
// Usage:  run.bat <macro>      (MT as the install ships it; the caller sets the environment)
#include "ActionInitialization.hh"
#include "DetectorConstruction.hh"
#include "EventAction.hh"
#include "PrimaryGeneratorAction.hh"
#include "RunAction.hh"
#include "SteppingAction.hh"

#include "G4Box.hh"
#include "G4Exception.hh"
#include "G4LogicalVolumeStore.hh"
#include "G4ParticleGun.hh"
#include "G4SystemOfUnits.hh"
#include "G4UIcmdWithADoubleAndUnit.hh"
#include "G4VUserActionInitialization.hh"
#include "Randomize.hh"
#include "G4LogicalVolume.hh"
#include "G4Material.hh"
#include "G4NistManager.hh"
#include "G4RunManagerFactory.hh"
#include "G4SteppingVerbose.hh"
#include "G4UIcmdWithAString.hh"
#include "G4UIdirectory.hh"
#include "G4UImanager.hh"
#include "G4UImessenger.hh"
#include "G4ios.hh"
#include "QBBC.hh"

#include "../settings/repair2531.hh"

#include <cstdio>
#include <iomanip>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "G4CascadeInterface.hh"
#include "G4EmCalculator.hh"
#include "G4HadronicParameters.hh"
#include "G4HadronicProcess.hh"
#include "G4ProcessManager.hh"
#include "G4UIcmdWithABool.hh"
#include "G4Event.hh"
#include "G4Ions.hh"
#include "G4EventManager.hh"
#include "G4ParticleTable.hh"
#include "G4ProductionCutsTable.hh"
#include "G4Run.hh"
#include "G4Step.hh"
#include "G4Track.hh"
#include "G4UIcmdWithoutParameter.hh"
#include "G4UserTrackingAction.hh"
#include "G4VProcess.hh"

namespace {

// ---- /B1/tape/on (P46, docs/RISK.md V346): the per-process deposit tape.
//
// WHY. P27 found the muon 0.6% low at 10 GeV in every material and for both charges (V337,
// V338). B1 scores one number per event; which process the missing energy belongs to is not in
// it. The tape splits the scoring trapezoid's deposit by the FIRST-GENERATION process the
// depositing track descends from - the primary's own steps are "primary", a delta ray and its
// whole shower are "muIoni", a bremsstrahlung photon's shower is "muBrems", and so on - and
// counts the primary's own discrete interactions anywhere in the world. It is an observer:
// B1's stepping action still runs first, unchanged, so the dose B1 prints is the dose B1
// prints without the tape (it draws no random number). Off unless the command is given, which
// keeps every P27 row's executable exactly what V336 measured.
G4bool gTape = false;
std::mutex gTapeMutex;
struct TapeSum {
  double sum = 0, sum2 = 0;  // per-event deposit in the trapezoid: sum and sum of squares
};
std::map<std::string, TapeSum> gTapeEdep;
std::map<std::string, double> gTapeFirstGenN, gTapeFirstGenE, gTapePrimaryHits;
long long gTapeEvents = 0;

struct TapeThread {
  G4int event = -1;
  std::unordered_map<G4int, std::string> root;
  std::map<std::string, double> ev;  // this event's deposit per root process
  std::map<std::string, TapeSum> edep;
  std::map<std::string, double> fgn, fge, hits;
  long long events = 0;
  G4LogicalVolume* shape2 = nullptr;

  void flush_event() {
    if (event < 0) { return; }
    for (auto& kv : ev) {
      edep[kv.first].sum += kv.second;
      edep[kv.first].sum2 += kv.second * kv.second;
    }
    ev.clear();
    ++events;
  }
  void merge() {
    flush_event();
    event = -1;
    std::lock_guard<std::mutex> lock(gTapeMutex);
    for (auto& kv : edep) {
      gTapeEdep[kv.first].sum += kv.second.sum;
      gTapeEdep[kv.first].sum2 += kv.second.sum2;
    }
    for (auto& kv : fgn) { gTapeFirstGenN[kv.first] += kv.second; }
    for (auto& kv : fge) { gTapeFirstGenE[kv.first] += kv.second; }
    for (auto& kv : hits) { gTapePrimaryHits[kv.first] += kv.second; }
    gTapeEvents += events;
    edep.clear();
    fgn.clear();
    fge.clear();
    hits.clear();
    events = 0;
  }
};
G4ThreadLocal TapeThread* tTape = nullptr;
TapeThread& tape() {
  if (tTape == nullptr) { tTape = new TapeThread; }
  return *tTape;
}

class TapeTrackingAction : public G4UserTrackingAction {
 public:
  void PreUserTrackingAction(const G4Track* t) override {
    TapeThread& tp = tape();
    const G4int ev = G4EventManager::GetEventManager()->GetConstCurrentEvent()->GetEventID();
    if (ev != tp.event) {
      tp.flush_event();
      tp.event = ev;
      tp.root.clear();
    }
    std::string r;
    if (t->GetParentID() == 0) {
      r = "primary";
    } else if (t->GetParentID() == 1) {
      r = (t->GetCreatorProcess() != nullptr) ? std::string(t->GetCreatorProcess()->GetProcessName())
                                              : std::string("none");
      tp.fgn[r] += 1;
      tp.fge[r] += t->GetKineticEnergy();
    } else {
      auto it = tp.root.find(t->GetParentID());
      r = (it != tp.root.end()) ? it->second : std::string("orphan");
    }
    tp.root[t->GetTrackID()] = r;
  }
};

class TapeSteppingAction : public B1::SteppingAction {
 public:
  using B1::SteppingAction::SteppingAction;
  void UserSteppingAction(const G4Step* step) override {
    B1::SteppingAction::UserSteppingAction(step);
    TapeThread& tp = tape();
    const G4Track* t = step->GetTrack();
    if (t->GetTrackID() == 1) {
      const G4VProcess* pr = step->GetPostStepPoint()->GetProcessDefinedStep();
      if (pr != nullptr) { tp.hits[std::string(pr->GetProcessName())] += 1; }
    }
    if (tp.shape2 == nullptr) {
      tp.shape2 = G4LogicalVolumeStore::GetInstance()->GetVolume("Shape2");
    }
    if (step->GetPreStepPoint()->GetTouchableHandle()->GetVolume()->GetLogicalVolume()
        != tp.shape2) {
      return;
    }
    const G4double e = step->GetTotalEnergyDeposit();
    if (e == 0.) { return; }
    auto it = tp.root.find(t->GetTrackID());
    tp.ev[(it != tp.root.end()) ? it->second : std::string("untracked")] += e;
  }
};

// Each worker's run action merges its thread's tape at the end of its run. The master's run
// action is B1's own: G4MTRunManager calls BuildForMaster when the action initialisation is SET,
// before any macro command, so the master never sees /B1/tape/on - main prints the merged tape
// after the macro instead (PrintTape). Serial mode has one run action, which merges here.
class TapeRunAction : public B1::RunAction {
 public:
  void EndOfRunAction(const G4Run* run) override {
    B1::RunAction::EndOfRunAction(run);
    if (!IsMaster() || !G4Threading::IsMultithreadedApplication()) { tape().merge(); }
  }
};

void PrintTape() {
  {
    std::lock_guard<std::mutex> lock(gTapeMutex);
    const double n = static_cast<double>(gTapeEvents);
    G4cout << "\nTAPE events " << gTapeEvents << "\n"
           << "TAPE edep,root,MeV_per_event,sigma_MeV_per_event\n";
    double tot = 0;
    for (auto& kv : gTapeEdep) {
      const double m = kv.second.sum / n;
      const double var = (kv.second.sum2 / n - m * m) / n;
      tot += m;
      G4cout << "TAPE edep," << kv.first << "," << std::setprecision(9) << m / MeV << ","
             << std::sqrt(var > 0 ? var : 0) / MeV << "\n";
    }
    G4cout << "TAPE edep,TOTAL," << tot / MeV << ",\n";
    G4cout << "TAPE firstgen,process,per_event,MeV_per_event_at_birth\n";
    for (auto& kv : gTapeFirstGenN) {
      G4cout << "TAPE firstgen," << kv.first << "," << kv.second / n << ","
             << gTapeFirstGenE[kv.first] / n / MeV << "\n";
    }
    G4cout << "TAPE primary_step_end,process,per_event\n";
    for (auto& kv : gTapePrimaryHits) {
      G4cout << "TAPE primary_step_end," << kv.first << "," << kv.second / n << "\n";
    }
    G4cout << G4endl;
    gTapeEdep.clear();
    gTapeFirstGenN.clear();
    gTapeFirstGenE.clear();
    gTapePrimaryHits.clear();
    gTapeEvents = 0;
  }
}

// ---- /B1/nuc/on (P52, docs/RISK.md V1069): what photo- and electronuclear reactions take out of a shower and give back.
//
// Anywhere in the world, by process and by the energy of the photon, or the energy the electron lost: how many, that energy,
// what is left of it on the spot (the photon's step has no other deposit; for an electron what is not in a product, binding
// energy included, can only be told as the difference), and the kinetic energy of the products by kind. And of the
// trapezoid's deposit the part whose track descends from such a product. An observer as the tape is: no random number.
G4bool gNuc = false;
enum { kNucN, kNucIn, kNucLocal, kNucNeutron, kNucProton, kNucGamma, kNucPi, kNucPi0, kNucIon, kNucOther, kNucCols };
struct NucSum {
  double events = 0, dep = 0, dep2 = 0;
  std::map<std::string, std::vector<double>> rows;
};
NucSum gNucSum;
struct NucThread {
  G4int event = -1;
  double dep = 0;
  NucSum sum;
  std::unordered_map<G4int, bool> descends;
  G4LogicalVolume* shape2 = nullptr;
  void next(G4int ev) {
    if (event >= 0) {
      sum.events += 1;
      sum.dep += dep;
      sum.dep2 += dep * dep;
    }
    event = ev;
    dep = 0;
    descends.clear();
  }
  void merge() {
    next(-1);
    std::lock_guard<std::mutex> lock(gTapeMutex);
    for (auto& kv : sum.rows) {
      auto& to = gNucSum.rows[kv.first];
      to.resize(kNucCols);
      for (int i = 0; i < kNucCols; ++i) { to[i] += kv.second[i]; }
    }
    gNucSum.events += sum.events;
    gNucSum.dep += sum.dep;
    gNucSum.dep2 += sum.dep2;
    sum = NucSum();
  }
};
G4ThreadLocal NucThread* tNuc = nullptr;
NucThread& nuc() {
  if (tNuc == nullptr) { tNuc = new NucThread; }
  return *tNuc;
}
/// The general photon process names the process it has chosen, both to the step and to its products.
bool IsNuc(const G4VProcess* p) {
  if (p == nullptr) { return false; }
  const G4String& n = p->GetProcessName();
  return n == "photonNuclear" || n == "electronNuclear" || n == "positronNuclear";
}

class NucTrackingAction : public G4UserTrackingAction {
 public:
  void PreUserTrackingAction(const G4Track* t) override {
    NucThread& n = nuc();
    const G4int ev = G4EventManager::GetEventManager()->GetConstCurrentEvent()->GetEventID();
    if (ev != n.event) { n.next(ev); }
    n.descends[t->GetTrackID()] = IsNuc(t->GetCreatorProcess()) || (t->GetParentID() > 0 && n.descends[t->GetParentID()]);
  }
};

class NucSteppingAction : public B1::SteppingAction {
 public:
  using B1::SteppingAction::SteppingAction;
  void UserSteppingAction(const G4Step* step) override {
    B1::SteppingAction::UserSteppingAction(step);
    NucThread& n = nuc();
    if (n.shape2 == nullptr) { n.shape2 = G4LogicalVolumeStore::GetInstance()->GetVolume("Shape2"); }
    const G4Track* t = step->GetTrack();
    if (step->GetPreStepPoint()->GetTouchableHandle()->GetVolume()->GetLogicalVolume() == n.shape2 && n.descends[t->GetTrackID()]) {
      n.dep += step->GetTotalEnergyDeposit();
    }
    const G4VProcess* by = step->GetPostStepPoint()->GetProcessDefinedStep();
    if (!IsNuc(by)) { return; }
    const bool photon = t->GetDefinition()->GetPDGCharge() == 0;
    const double in = step->GetPreStepPoint()->GetKineticEnergy() - step->GetPostStepPoint()->GetKineticEnergy()
                      - (photon ? 0 : step->GetTotalEnergyDeposit());
    // A photon of the beam that nothing has touched yet has a row of its own, whose energy is the beam's.
    const bool first = photon && t->GetTrackID() == 1 && in == t->GetVertexKineticEnergy()
                       && step->GetPreStepPoint()->GetMaterial()->GetName() == "G4_WATER";  // not B1's cone of tissue, nor the air
    const char* bin = first ? "beam" : in < 30 ? "to 30" : in < 140 ? "30 to 140" : in < 500 ? "140 to 500" : "above 500";
    auto& row = n.sum.rows[by->GetProcessName() + "," + bin];
    row.resize(kNucCols);
    row[kNucN] += 1;
    row[kNucIn] += in;
    if (photon) { row[kNucLocal] += step->GetTotalEnergyDeposit(); }
    for (const G4Track* k : *step->GetSecondaryInCurrentStep()) {
      if (!IsNuc(k->GetCreatorProcess())) { continue; }
      const G4String& name = k->GetDefinition()->GetParticleName();
      row[name == "neutron" ? kNucNeutron : name == "proton" ? kNucProton : name == "gamma" ? kNucGamma
          : name == "pi+" || name == "pi-" ? kNucPi : name == "pi0" ? kNucPi0
          : k->GetDefinition()->GetBaryonNumber() > 1 ? kNucIon : kNucOther] += k->GetKineticEnergy();
    }
  }
};

class NucRunAction : public B1::RunAction {
 public:
  void EndOfRunAction(const G4Run* run) override {
    B1::RunAction::EndOfRunAction(run);
    if (!IsMaster() || !G4Threading::IsMultithreadedApplication()) { nuc().merge(); }
  }
};

void PrintNuc() {
  const NucSum& s = gNucSum;
  const double m = s.dep / s.events, var = (s.dep2 / s.events - m * m) / s.events;
  G4cout << "\nNUC events " << s.events << "\nNUC trapezoid,MeV_per_event_from_products," << std::setprecision(9) << m << ","
         << std::sqrt(var) << "\nNUC process,MeV,number,sum_MeV,local,neutron,proton,gamma,charged_pion,pi0,ion,other\n";
  for (auto& kv : s.rows) {
    G4cout << "NUC " << kv.first;
    for (double x : kv.second) { G4cout << "," << x; }
    G4cout << "\n";
  }
  G4cout << G4endl;
}

// /B1/tape/tables: G4EmCalculator's answers for mu- and mu+ in every material with a couple, at
// P46's five energies - the restricted dE/dx the transport reads (GetDEDX, every energy-loss
// process summed), each process's restricted dE/dx at the couple's own cut (ComputeDEDX), the
// range, and each discrete process's cross section from its table (GetCrossSectionPerVolume) and
// from the model (ComputeCrossSectionPerVolume). After a /run/beamOn, so the tables exist.
void PrintMuonTables() {
  G4EmCalculator calc;
  const G4ProductionCutsTable* ct = G4ProductionCutsTable::GetProductionCutsTable();
  const char* parts[2] = {"mu-", "mu+"};
  const double es[] = {100., 300., 1000., 3000., 10000.};
  const char* procs[] = {"muIoni", "muBrems", "muPairProd", "muonNuclear", "CoulombScat"};
  G4cout << "TABLE particle,material,E_MeV,ecut_MeV,gcut_MeV,dedx_total,range_mm,"
            "dedx_muIoni,dedx_muBrems,dedx_muPairProd,"
            "xs_tab_muIoni,xs_tab_muBrems,xs_tab_muPairProd,xs_tab_muonNuclear,"
            "xs_tab_CoulombScat,xs_mod_muIoni,xs_mod_muBrems,xs_mod_muPairProd,"
            "xs_mod_muonNuclear\n";
  for (const char* pn : parts) {
    const G4ParticleDefinition* p = G4ParticleTable::GetParticleTable()->FindParticle(pn);
    for (std::size_t i = 0; i < ct->GetTableSize(); ++i) {
      const G4MaterialCutsCouple* c = ct->GetMaterialCutsCouple(static_cast<G4int>(i));
      const G4Material* m = c->GetMaterial();
      const double ecut = (*ct->GetEnergyCutsVector(1))[c->GetIndex()];
      const double gcut = (*ct->GetEnergyCutsVector(0))[c->GetIndex()];
      for (double e : es) {
        G4cout << std::setprecision(10) << "TABLE " << pn << "," << m->GetName() << "," << e
               << "," << ecut << "," << gcut << "," << calc.GetDEDX(e, p, m) * mm / MeV << ","
               << calc.GetRangeFromRestricteDEDX(e, p, m) / mm;
        G4cout << "," << calc.ComputeDEDX(e, p, "muIoni", m, ecut) * mm / MeV << ","
               << calc.ComputeDEDX(e, p, "muBrems", m, gcut) * mm / MeV << ","
               << calc.ComputeDEDX(e, p, "muPairProd", m, ecut) * mm / MeV;
        for (const char* pr : procs) {
          G4cout << "," << calc.GetCrossSectionPerVolume(e, p, pr, m) * mm;
        }
        G4cout << "," << calc.ComputeCrossSectionPerVolume(e, p, "muIoni", m, ecut) * mm << ","
               << calc.ComputeCrossSectionPerVolume(e, p, "muBrems", m, gcut) * mm << ","
               << calc.ComputeCrossSectionPerVolume(e, p, "muPairProd", m, ecut) * mm << ","
               << calc.ComputeCrossSectionPerVolume(e, p, "muonNuclear", m, ecut) * mm << "\n";
      }
    }
  }
  G4cout << G4endl;
}

class MaterialDetectorConstruction : public B1::DetectorConstruction {
 public:
  void SetShape2Material(const G4String& name) { fShape2Material = name; }

  G4VPhysicalVolume* Construct() override {
    G4VPhysicalVolume* world = B1::DetectorConstruction::Construct();
    if (!fShape2Material.empty()) {
      G4Material* mat = G4NistManager::Instance()->FindOrBuildMaterial(fShape2Material);
      if (mat == nullptr) {
        G4ExceptionDescription ed;
        ed << "/B1/det/material " << fShape2Material << ": no such NIST material";
        G4Exception("MaterialDetectorConstruction::Construct", "B1MAT001", FatalException, ed);
      }
      fScoringVolume->SetMaterial(mat);
      G4cout << "/B1/det/material: Shape2 (the scoring volume) is " << mat->GetName() << G4endl;
    }
    return world;
  }

 private:
  G4String fShape2Material;  // empty: Shape2 stays B1's G4_BONE_COMPACT_ICRU
};

// /B1/gun/z (P27's tier 4, V336): the plane B1's gun fires from. Set on the master before the
// workers' first event and only read after, so a plain global is enough; unset, the generator is
// B1's own GeneratePrimaries, call for call.
G4bool gHasGunZ = false;
G4double gGunZ = 0.;

// B1::PrimaryGeneratorAction with z0 replaced when the command was given: the same envelope
// lookup, the same two G4UniformRand draws in the same order for x0 and y0, the same gun.
class GunZPrimaryGeneratorAction : public B1::PrimaryGeneratorAction {
 public:
  void GeneratePrimaries(G4Event* event) override {
    if (!gHasGunZ) {
      B1::PrimaryGeneratorAction::GeneratePrimaries(event);
      return;
    }
    if (fEnvelope == nullptr) {
      G4LogicalVolume* lv = G4LogicalVolumeStore::GetInstance()->GetVolume("Envelope");
      if (lv != nullptr) { fEnvelope = dynamic_cast<G4Box*>(lv->GetSolid()); }
    }
    const G4double envSizeXY = (fEnvelope != nullptr) ? fEnvelope->GetXHalfLength() * 2. : 0.;
    const G4double size = 0.8;
    const G4double x0 = size * envSizeXY * (G4UniformRand() - 0.5);
    const G4double y0 = size * envSizeXY * (G4UniformRand() - 0.5);
    auto* gun = const_cast<G4ParticleGun*>(GetParticleGun());
    gun->SetParticlePosition(G4ThreeVector(x0, y0, gGunZ));
    gun->GeneratePrimaryVertex(event);
  }

 private:
  G4Box* fEnvelope = nullptr;
};

// ---- /B1/fault/residual and /B1/fault/kaonPreco (P58, docs/RISK.md V1087): the port's two lead
// faults, put into Geant4, so that a row's shift can be PREDICTED before the fixed port runs it.
//
// residual: an observer, no random number, no change to the dose B1 prints. A residual left on a
// level longer than 1 ns is GetIon(Z, A, E*): the port paid E* out as the ion's kinetic energy
// where it was made (V1082). The sum of E* over such ions born in the scoring trapezoid IS that
// fault's extra dose, in the same events. It is not a dose Geant4 deposits.
// kaonPreco: every kaon's and hyperon's G4CascadeInterface gets usePreCompoundDeexcitation(), the
// call G4HadronInelasticQBBC.cc:139 makes for p/n and :144 for pions and nobody makes for these
// (V1081). This one changes the events.
G4bool gFaultResidual = false, gFaultKaonPreco = false;
std::mutex gFaultMutex;
double gFaultSum = 0, gFaultSum2 = 0, gFaultMass = 0;
long long gFaultIons = 0, gFaultEvents = 0, gFaultStrange = 0;
struct FaultThread { G4int event = -1; double ev = 0, sum = 0, sum2 = 0; long long ions = 0, events = 0, strange = 0; };
G4ThreadLocal FaultThread* tFault = nullptr;

class FaultTrackingAction : public G4UserTrackingAction {
 public:
  void PreUserTrackingAction(const G4Track* t) override {
    if (tFault == nullptr) { tFault = new FaultThread; }
    FaultThread& f = *tFault;
    const G4int ev = G4EventManager::GetEventManager()->GetConstCurrentEvent()->GetEventID();
    if (ev != f.event) { Flush(f); f.event = ev; }
    if (t->GetParentID() == 0) { return; }
    const auto* ion = dynamic_cast<const G4Ions*>(t->GetParticleDefinition());
    if (ion == nullptr || !(ion->GetExcitationEnergy() > 0.)) { return; }
    if (t->GetVolume()->GetLogicalVolume()->GetName() != "Shape2") { return; }
    f.ev += ion->GetExcitationEnergy() * t->GetWeight();
    ++f.ions;
  }
  // Inelastic interactions of kaons and hyperons in Shape2 below 6 GeV, where Bertini may run: how
  // often V1081's fault acts on a beam that only makes them (the 10 GeV rows).
  void PostUserTrackingAction(const G4Track* t) override {
    const G4StepPoint* post = t->GetStep()->GetPostStepPoint();
    const G4StepPoint* pre = t->GetStep()->GetPreStepPoint();
    const G4VProcess* pr = post->GetProcessDefinedStep();
    if (pr == nullptr || pr->GetProcessSubType() != 121 || pre->GetKineticEnergy() > 6. * GeV) { return; }
    const G4int c = std::abs(t->GetParticleDefinition()->GetPDGEncoding());
    if (c != 321 && c != 130 && c != 310
        && !(t->GetParticleDefinition()->GetPDGEncoding() > 3000 && c < 3400)) { return; }
    if (pre->GetPhysicalVolume()->GetLogicalVolume()->GetName() != "Shape2") { return; }
    ++tFault->strange;
  }
  static void Flush(FaultThread& f) {
    if (f.event < 0) { return; }
    f.sum += f.ev; f.sum2 += f.ev * f.ev; f.ev = 0; ++f.events; f.event = -1;
  }
};

class FaultRunAction : public B1::RunAction {
 public:
  void BeginOfRunAction(const G4Run* run) override {
    B1::RunAction::BeginOfRunAction(run);
    if (!gFaultKaonPreco || (IsMaster() && G4Threading::IsMultithreadedApplication())) { return; }
    int n = 0;
    for (const char* name : {"kaon+", "kaon-", "kaon0L", "kaon0S", "lambda", "sigma+", "sigma-", "xi0",
                             "xi-", "omega-"}) {
      auto* pv = G4ParticleTable::GetParticleTable()->FindParticle(name)->GetProcessManager()->GetProcessList();
      for (std::size_t i = 0; i < pv->size(); ++i) {
        auto* hp = dynamic_cast<G4HadronicProcess*>((*pv)[static_cast<G4int>(i)]);
        if (hp == nullptr || hp->GetProcessSubType() != 121) { continue; }  // fHadronInelastic
        for (auto* m : hp->GetHadronicInteractionList()) {
          auto* c = dynamic_cast<G4CascadeInterface*>(m);
          if (c != nullptr) { c->usePreCompoundDeexcitation(); ++n; }
        }
      }
    }
    if (n != 10) {
      G4ExceptionDescription d;
      d << "/B1/fault/kaonPreco reached " << n << " of 10 particles";
      G4Exception("FaultRunAction", "b1mat001", FatalException, d);
    }
  }
  void EndOfRunAction(const G4Run* run) override {
    B1::RunAction::EndOfRunAction(run);
    if (tFault == nullptr) { return; }
    FaultTrackingAction::Flush(*tFault);
    std::lock_guard<std::mutex> lock(gFaultMutex);
    gFaultSum += tFault->sum; gFaultSum2 += tFault->sum2;
    gFaultIons += tFault->ions; gFaultEvents += tFault->events; gFaultStrange += tFault->strange;
    gFaultMass = G4LogicalVolumeStore::GetInstance()->GetVolume("Shape2")->GetMass();
    *tFault = FaultThread{};
  }
};

void PrintFault() {
  const double n = static_cast<double>(gFaultEvents);
  const double rms = std::sqrt(std::max(0., gFaultSum2 - gFaultSum * gFaultSum / n));
  G4cout << "\nFAULT residual events " << gFaultEvents << " ions " << gFaultIons << " MeV "
         << std::setprecision(9) << gFaultSum / MeV << " extra_Gy " << gFaultSum / gFaultMass / gray
         << " rms_Gy " << rms / gFaultMass / gray << " kaonPreco " << gFaultKaonPreco
         << " strangeInelastic " << gFaultStrange << G4endl;
}

// B1::ActionInitialization's two methods with the generator above in Build().
class GunZActionInitialization : public G4VUserActionInitialization {
 public:
  void BuildForMaster() const override {
    SetUserAction(gTape ? new TapeRunAction : new B1::RunAction);
  }
  void Build() const override {
    SetUserAction(new GunZPrimaryGeneratorAction);
    const G4bool fault = gFaultResidual || gFaultKaonPreco;
    auto* runAction = gNuc ? new NucRunAction : gTape ? new TapeRunAction : fault ? new FaultRunAction : new B1::RunAction;
    SetUserAction(runAction);
    auto* eventAction = new B1::EventAction(runAction);
    SetUserAction(eventAction);
    if (gNuc) {
      SetUserAction(new NucSteppingAction(eventAction));
      SetUserAction(new NucTrackingAction);
    } else if (gTape) {
      // P46's tape: B1's stepping action runs first inside TapeSteppingAction, unchanged.
      SetUserAction(new TapeSteppingAction(eventAction));
      SetUserAction(new TapeTrackingAction);
    } else {
      SetUserAction(new B1::SteppingAction(eventAction));
      if (gFaultResidual) { SetUserAction(new FaultTrackingAction); }
    }
  }
};

/// One line per (particle, hadronic process, material): `had_peaks,<particle>,<process>,<subtype>,
/// <type>,<material>,e1peak,e1deep,e2peak,e2deep,e3peak,epeak`. -1 for DBL_MAX or no table.
void PrintHadronicPeaks() {
  const char* names[] = {"proton", "anti_proton", "pi+", "pi-", "kaon+", "kaon-", "deuteron",
                         "triton", "He3", "alpha", "GenericIon", "anti_deuteron", "anti_triton",
                         "anti_He3", "anti_alpha", "sigma+", "sigma-", "xi-", "omega-", "mu-",
                         "neutron"};
  auto num = [](G4double e) { return (e >= DBL_MAX) ? -1.0 : e; };
  G4cout << std::setprecision(17);
  for (const char* name : names) {
    G4ParticleDefinition* p = G4ParticleTable::GetParticleTable()->FindParticle(name);
    if (p == nullptr || p->GetProcessManager() == nullptr) { continue; }
    G4ProcessVector* pv = p->GetProcessManager()->GetProcessList();
    for (std::size_t i = 0; i < pv->size(); ++i) {
      auto* hp = dynamic_cast<G4HadronicProcess*>((*pv)[(G4int)i]);
      if (hp == nullptr) { continue; }
      const G4MaterialTable* mt = G4Material::GetMaterialTable();
      for (std::size_t m = 0; m < mt->size(); ++m) {
        G4cout << "had_peaks," << name << "," << hp->GetProcessName() << ","
               << hp->GetProcessSubType() << "," << (G4int)hp->CrossSectionType() << ","
               << (*mt)[m]->GetName();
        const auto* two = hp->TwoPeaksXS();
        if (two != nullptr) {
          const G4TwoPeaksHadXS* x = (*two)[m];
          G4cout << "," << num(x->e1peak) << "," << num(x->e1deep) << "," << num(x->e2peak) << ","
                 << num(x->e2deep) << "," << num(x->e3peak);
        } else {
          G4cout << ",-1,-1,-1,-1,-1";
        }
        const auto* one = hp->EnergyOfCrossSectionMax();
        G4cout << "," << ((one != nullptr) ? num((*one)[m]) : -1.0) << G4endl;
      }
    }
  }
}

class MaterialMessenger : public G4UImessenger {
 public:
  explicit MaterialMessenger(MaterialDetectorConstruction* det) : fDet(det) {
    fDir = new G4UIdirectory("/B1/det/");
    fDir->SetGuidance("Example B1's detector (P27's one added command).");
    fCmd = new G4UIcmdWithAString("/B1/det/material", this);
    fCmd->SetGuidance("The scoring trapezoid's (Shape2's) NIST material, before /run/initialize.");
    fCmd->SetParameterName("material", false);
    fCmd->AvailableForStates(G4State_PreInit);
    fCmd->SetToBeBroadcasted(false);
    fGunDir = new G4UIdirectory("/B1/gun/");
    fGunDir->SetGuidance("Example B1's gun (P27's tier 4).");
    fGunZ = new G4UIcmdWithADoubleAndUnit("/B1/gun/z", this);
    fGunZ->SetGuidance("The z plane the gun fires from (world coordinates); x-y and direction B1's.");
    fGunZ->SetParameterName("z", false);
    fGunZ->SetUnitCategory("Length");
    fGunZ->SetDefaultUnit("mm");
    fGunZ->AvailableForStates(G4State_PreInit, G4State_Idle);
    fGunZ->SetToBeBroadcasted(false);
    fTapeDir = new G4UIdirectory("/B1/tape/");
    fTapeDir->SetGuidance("P46's per-process deposit tape (docs/RISK.md V346); off by default.");
    fNucOn = new G4UIcmdWithoutParameter("/B1/nuc/on", this);
    fNucOn->SetGuidance("Count photo- and electronuclear reactions, their products and what those deposit (P52, V1069).");
    fNucOn->AvailableForStates(G4State_PreInit);
    fNucOn->SetToBeBroadcasted(false);
    fTapeOn = new G4UIcmdWithoutParameter("/B1/tape/on", this);
    fTapeOn->SetGuidance("Split Shape2's deposit by first-generation process; before init.");
    fTapeOn->AvailableForStates(G4State_PreInit);
    fTapeOn->SetToBeBroadcasted(false);
    fFaultDir = new G4UIdirectory("/B1/fault/");
    fFaultDir->SetGuidance("The port's lead faults put into Geant4 (P58, docs/RISK.md V1087); off.");
    fFaultRes = new G4UIcmdWithoutParameter("/B1/fault/residual", this);
    fFaultRes->SetGuidance("Sum E* of long-lived residuals born in Shape2 (observer); before init.");
    fFaultRes->AvailableForStates(G4State_PreInit);
    fFaultRes->SetToBeBroadcasted(false);
    fFaultK = new G4UIcmdWithoutParameter("/B1/fault/kaonPreco", this);
    fFaultK->SetGuidance("PreCompound de-excitation for the kaons' and hyperons' Bertini; before init.");
    fFaultK->AvailableForStates(G4State_PreInit);
    fFaultK->SetToBeBroadcasted(false);
    // P52 (docs/RISK.md V1040): Geant4's own switch for the hadronic integral approach, which has no
    // UI command. false makes every hadronic process fHadNoIntegral - the cross section at every
    // step's own energy, no cache - which is what separates the cache of
    // G4HadronicProcess::UpdateCrossSectionAndMFP from the cross section in a dose.
    fHadInt = new G4UIcmdWithABool("/B1/had/integral", this);
    fHadInt->SetGuidance("G4HadronicParameters::SetEnableIntegral{Inelastic,Elastic}XS.");
    fHadInt->SetParameterName("on", false);
    fHadInt->AvailableForStates(G4State_PreInit);
    fHadInt->SetToBeBroadcasted(false);
    // P52: the cross-section type and the peaks G4HadronicProcess::BuildPhysicsTable gave each hadronic
    // process - the oracle of tests/test_hadron_lambda.cu (after a /run/beamOn; serial).
    fHadPeaks = new G4UIcmdWithoutParameter("/B1/had/peaks", this);
    // V977: elastic, inelastic and capture of the neutron as processes of their own, which is what QBBC has again since 11.4: they have
    // neither fault of G4NeutronGeneralProcess. Geant4 has no UI command for it.
    fSeparate = new G4UIcmdWithoutParameter("/B1/had/neutronSeparate", this);
    fSeparate->SetGuidance("G4HadronicParameters::SetEnableNeutronGeneralProcess(false).");
    fSeparate->AvailableForStates(G4State_PreInit);
    fSeparate->SetToBeBroadcasted(false);
    fHadPeaks->SetGuidance("Print CrossSectionType, TwoPeaksXS and EnergyOfCrossSectionMax.");
    fHadPeaks->AvailableForStates(G4State_Idle);
    fHadPeaks->SetToBeBroadcasted(false);
    fTables = new G4UIcmdWithoutParameter("/B1/tape/tables", this);
    fTables->SetGuidance("Print G4EmCalculator's muon tables (after a /run/beamOn).");
    fTables->AvailableForStates(G4State_Idle);
    fTables->SetToBeBroadcasted(false);
  }
  ~MaterialMessenger() override {
    delete fHadInt;
    delete fSeparate;
    delete fHadPeaks;
    delete fTables;
    delete fFaultK;
    delete fFaultRes;
    delete fFaultDir;
    delete fNucOn;
    delete fTapeOn;
    delete fTapeDir;
    delete fGunZ;
    delete fGunDir;
    delete fCmd;
    delete fDir;
  }
  void SetNewValue(G4UIcommand* cmd, G4String value) override {
    if (cmd == fCmd) { fDet->SetShape2Material(value); }
    if (cmd == fGunZ) {
      gGunZ = fGunZ->GetNewDoubleValue(value);
      gHasGunZ = true;
      G4cout << "/B1/gun/z: the gun fires from z = " << gGunZ / mm << " mm" << G4endl;
    }
    if (cmd == fTapeOn) { gTape = true; }
    if (cmd == fNucOn) { gNuc = true; }
    if (cmd == fFaultRes) { gFaultResidual = true; }
    if (cmd == fFaultK) { gFaultKaonPreco = true; }
    if (cmd == fTables) { PrintMuonTables(); }
    if (cmd == fHadPeaks) { PrintHadronicPeaks(); }
    if (cmd == fSeparate) {
      G4HadronicParameters::Instance()->SetEnableNeutronGeneralProcess(false);
      G4cout << "/B1/had/neutronSeparate: general process " << G4HadronicParameters::Instance()->EnableNeutronGeneralProcess() << G4endl;
    }
    if (cmd == fHadInt) {
      const G4bool on = G4UIcmdWithABool::GetNewBoolValue(value);
      G4HadronicParameters::Instance()->SetEnableIntegralInelasticXS(on);
      G4HadronicParameters::Instance()->SetEnableIntegralElasticXS(on);
      G4cout << "/B1/had/integral: " << on << G4endl;
    }
  }

 private:
  MaterialDetectorConstruction* fDet;
  G4UIdirectory* fDir = nullptr;
  G4UIcmdWithAString* fCmd = nullptr;
  G4UIdirectory* fGunDir = nullptr;
  G4UIcmdWithADoubleAndUnit* fGunZ = nullptr;
  G4UIdirectory* fTapeDir = nullptr;
  G4UIcmdWithoutParameter* fNucOn = nullptr;
  G4UIcmdWithoutParameter* fTapeOn = nullptr;
  G4UIcmdWithoutParameter* fTables = nullptr;
  G4UIdirectory* fFaultDir = nullptr;
  G4UIcmdWithoutParameter* fFaultRes = nullptr;
  G4UIcmdWithoutParameter* fFaultK = nullptr;
  G4UIcmdWithABool* fHadInt = nullptr;
  G4UIcmdWithoutParameter* fHadPeaks = nullptr;
  G4UIcmdWithoutParameter* fSeparate = nullptr;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::printf("usage: b1mat.exe <macro> [repair2531]\n");
    return 1;
  }
  G4int precision = 4;
  G4SteppingVerbose::UseBestUnit(precision);
  auto* runManager = G4RunManagerFactory::CreateRunManager(G4RunManagerType::Default);
  auto* detector = new MaterialDetectorConstruction();
  // Deleted before the run manager, whose kernel takes the UI manager the command lives in.
  auto* messenger = new MaterialMessenger(detector);
  runManager->SetUserInitialization(detector);
  // "repair2531" as second argument: the loss tables Geant4 11.1.2 has (docs/RISK.md V1057).
  G4VModularPhysicsList* physicsList =
      argc > 2 && G4String(argv[2]) == "repair2531" ? dynamic_cast<G4VModularPhysicsList*>(make_qbbc(true)) : new QBBC;
  physicsList->SetVerboseLevel(1);
  runManager->SetUserInitialization(physicsList);
  // B1's ActionInitialization's code, with GunZPrimaryGeneratorAction - which IS B1's generator
  // until /B1/gun/z is given (V336's proof covers the default).
  runManager->SetUserInitialization(new GunZActionInitialization());
  G4UImanager::GetUIpointer()->ApplyCommand(G4String("/control/execute ") + argv[1]);
  if (gTape) { PrintTape(); }
  if (gNuc) { PrintNuc(); }
  if (gFaultResidual) { PrintFault(); }
  delete messenger;
  delete runManager;
  return 0;
}
