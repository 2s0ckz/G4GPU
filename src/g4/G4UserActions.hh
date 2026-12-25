// The user action base classes: detector construction, primary generation, run and event
// actions.
//
// Where Geant4 calls a virtual once per event, this calls it once per run and reads off what
// it configured. The reason is throughput - see src/physics/source.cuh - and the classes say
// so at the point where the difference bites, rather than leaving it to be discovered.
#pragma once
#include <vector>
#include "g4/G4Event.hh"
#include "g4/G4LogicalVolume.hh"
#include "Randomize.hh"
#include "g4/G4PVPlacement.hh"
#include "g4/G4ParticleGun.hh"
#include "g4/G4SDManager.hh"
#include "g4/G4Step.hh"

// Geant4 distinguishes the abstract G4VPhysicalVolume from its concrete G4PVPlacement. Here
// there is only placement, so the abstract name is an alias - which keeps Construct()'s
// return type reading the way it does in every Geant4 example.

using G4VPhysicalVolume = G4PVPlacement;

/// Several detectors of one volume, as Geant4 makes of a second SetSensitiveDetector on it. The parts are asked anew each time,
/// because a scorer may be registered after the detector was attached.
class G4MultiSensitiveDetector : public G4VSensitiveDetector {
 public:
  explicit G4MultiSensitiveDetector(const G4String& name) : G4VSensitiveDetector(name) {}
  void AddSD(G4VSensitiveDetector* sd) { parts_.push_back(sd); }
  void Replace(G4VSensitiveDetector* a, G4VSensitiveDetector* by) {
    for (G4VSensitiveDetector*& p : parts_) { if (p == a) { p = by; } }
  }
  std::vector<G4VPrimitiveScorer*> GetScorers() const override {
    std::vector<G4VPrimitiveScorer*> all;
    for (const G4VSensitiveDetector* sd : parts_) {
      for (G4VPrimitiveScorer* ps : sd->GetScorers()) { all.push_back(ps); }
    }
    return all;
  }

 private:
  std::vector<G4VSensitiveDetector*> parts_;
};

class G4VUserDetectorConstruction {
 public:
  virtual ~G4VUserDetectorConstruction() = default;

  /// Build the geometry and return the world placement.
  virtual G4VPhysicalVolume* Construct() = 0;

  /// Attach sensitive detectors. Called once, after Construct().
  virtual void ConstructSDandField() {}

 protected:
  /// Geant4's helper, with Geant4's signature.
  void SetSensitiveDetector(G4LogicalVolume* lv, G4VSensitiveDetector* sd) {
    if (sd != nullptr && dynamic_cast<G4MultiFunctionalDetector*>(sd) == nullptr) {
      g4gpu::g4::Refuse("a sensitive detector class of the user's own", "Its ProcessHits would never be called: the steps are on the card. "
                        "Use a G4MultiFunctionalDetector with G4PSEnergyDeposit or G4PSDoseDeposit, or a G4VUserDeviceSteppingAction.");
    }
    if (lv == nullptr || sd == nullptr) { return; }
    auto* const manager = G4SDManager::GetSDMpointer();
    manager->AddNewDetector(sd);
    G4VSensitiveDetector* const before = manager->DetectorFor(lv);
    if (before == nullptr || before == sd) {
      manager->Attach(lv, sd);
    } else if (auto* several = dynamic_cast<G4MultiSensitiveDetector*>(before)) {
      several->AddSD(sd);
    } else {
      several = new G4MultiSensitiveDetector("MultiSD_" + lv->GetName());
      several->AddSD(before);
      several->AddSD(sd);
      manager->Attach(lv, several);
    }
  }
  void SetSensitiveDetector(const G4String& logical_name, G4VSensitiveDetector* sd, G4bool multi = false) {
    std::vector<G4LogicalVolume*> named;
    for (G4LogicalVolume* lv : G4LogicalVolume::Registry()) {
      if (lv->GetName() == logical_name) { named.push_back(lv); }
    }
    // Geant4's rule. The first of them was taken until V1133, and the others scored nothing.
    if (named.size() > 1 && !multi) {
      std::printf("\nFATAL: SetSensitiveDetector: %d logical volumes have the name \"%s\", so it does not say which one\n"
                  "  detector \"%s\" belongs to. Give true as the third argument to mean all of them.\n",
                  static_cast<int>(named.size()), logical_name.c_str(), sd->GetName().c_str());
      std::exit(2);
    }
    for (G4LogicalVolume* lv : named) { SetSensitiveDetector(lv, sd); }
    if (!named.empty()) { return; }
    std::printf("\nFATAL: SetSensitiveDetector: no logical volume named \"%s\".\n",
                logical_name.c_str());
    std::exit(2);
  }
};

class G4VUserPrimaryGeneratorAction {
 public:
  virtual ~G4VUserPrimaryGeneratorAction() = default;

  /// Build this event's primary vertices. Called ONCE PER EVENT, as Geant4 calls it.
  ///
  /// Write whatever you like here. Draw random numbers, read a phase-space file, sample a
  /// Gaussian spot, fire different particles on alternate events - the method runs on the host
  /// once for every event of the run, and the vertices it adds to @p event are what gets
  /// transported. `fParticleGun->GeneratePrimaryVertex(event)` is the usual way to add one.
  ///
  /// This used to be called once per *run*, with the gun's configuration sampled on the device
  /// instead. That was faster and it was not Geant4: the set of things a primary could be was
  /// closed - the beam shapes the gun happened to offer - and anything else, a Gaussian spot
  /// included, could not be written at all. Even this project's own B1 had to be rewritten
  /// away from Geant4's idiom to fit it.
  ///
  /// What it costs: a host call and the primaries' upload, on the order of a tenth of the run.
  /// What it buys is that the method means what it means in Geant4.
  virtual void GeneratePrimaries(G4Event* event) = 0;
};

class G4HCtable;
class G4DCtable;

/// A run as Geant4 has it. A program derives its own, gives it in G4UserRunAction::GenerateRun, and adds up in RecordEvent.
///
/// RecordEvent is called once an event in the order of the events, after EndOfEventAction. The events come back from the card in one stream, so this is Geant4's sequential
/// run: one G4Run object, which sees every event, and nobody calls Merge. (Its multithreaded one has a run a thread and one of the master, and merges them.)
class G4Run {
 public:
  G4Run() = default;
  virtual ~G4Run() { for (const G4Event* e : events_) { delete e; } }
  G4Run(const G4Run&) = delete;
  G4Run& operator=(const G4Run&) = delete;

  /// An override has to count numberOfEvent itself, or call this one, as in Geant4.
  virtual void RecordEvent(const G4Event*) { ++numberOfEvent; }
  virtual void Merge(const G4Run* right) {
    numberOfEvent += right->numberOfEvent;
    events_.insert(events_.end(), right->events_.begin(), right->events_.end());
  }
  /// The run deletes the event at its end.
  void StoreEvent(G4Event* evt) { events_.push_back(evt); }

  G4int GetRunID() const { return runID; }
  /// The events recorded so far: 0 in BeginOfRunAction, all of them in EndOfRunAction.
  G4int GetNumberOfEvent() const { return numberOfEvent; }
  G4int GetNumberOfEventToBeProcessed() const { return numberOfEventToBeProcessed; }
  const std::vector<const G4Event*>* GetEventVector() const { return &events_; }
  void SetRunID(G4int id) { runID = id; }
  void SetNumberOfEventToBeProcessed(G4int n) { numberOfEventToBeProcessed = n; }
  const G4HCtable* GetHCtable() const { g4gpu::g4::Refuse("G4Run::GetHCtable", "There are no hits collections; read a scorer's total in EndOfRunAction."); }
  const G4DCtable* GetDCtable() const { g4gpu::g4::Refuse("G4Run::GetDCtable", "There are no digits here."); }
  const G4String& GetRandomNumberStatus() const {
    g4gpu::g4::Refuse("G4Run::GetRandomNumberStatus", "A run is repeated by its seeds and its place in the program: G4RunManager::GetRandomSeed, GetRandomStreamPosition.");
  }

  /// Of the port. Energy deposited in each scorer, MeV, summed over the run; for a G4PSDoseDeposit too, whose own total is the dose. There from EndOfRunAction on.
  std::vector<G4double> score_sum;
  /// Sum of squares over events, for the uncertainty.
  std::vector<G4double> score_sum_sq;

 protected:
  G4int runID = 0;
  G4int numberOfEvent = 0;
  G4int numberOfEventToBeProcessed = 0;

 private:
  std::vector<const G4Event*> events_;
};

class G4UserRunAction {
 public:
  virtual ~G4UserRunAction() = default;
  /// The run that this program wants for its next BeamOn, or null for a plain G4Run. The run manager deletes it when the next one starts.
  virtual G4Run* GenerateRun() { return nullptr; }
  virtual void BeginOfRunAction(const G4Run*) {}
  virtual void EndOfRunAction(const G4Run*) {}

  virtual void SetMaster(G4bool val = true) { isMaster = val; }
  /// True unless the program says otherwise: there is one process, as in Geant4's sequential run.
  /// An example that prints a different banner for each gets the master one.
  G4bool IsMaster() const { return isMaster; }

 protected:
  G4bool isMaster = true;
};

class G4UserEventAction {
 public:
  virtual ~G4UserEventAction() = default;
  virtual void BeginOfEventAction(const G4Event*) {}
  virtual void EndOfEventAction(const G4Event*) {}
};

/// The per-step hook. Read the note at the top of g4/G4Step.hh before writing one: the step
/// it is handed is one aggregate per event and per scored volume, not one step.
class G4UserSteppingAction {
 public:
  virtual ~G4UserSteppingAction() = default;
  virtual void UserSteppingAction(const G4Step*) {}
};

/// The per-track hooks. Tracks are created and killed on the device where a host virtual cannot
/// reach them, so neither would ever be called, and registering one ends the program with that
/// sentence. (Until V1133 it was a note on the terminal, and the run went on without the hook.)
class G4UserTrackingAction {
 public:
  virtual ~G4UserTrackingAction() = default;
  virtual void PreUserTrackingAction(const G4Track*) {}
  virtual void PostUserTrackingAction(const G4Track*) {}
};

class G4UserStackingAction {
 public:
  virtual ~G4UserStackingAction() = default;
};

/// Groups the user actions, as G4VUserActionInitialization does.
///
/// Geant4 calls Build() once per worker thread and BuildForMaster() once on the master, which
/// is why an example creates a fresh RunAction in each. There is one process here, so Build()
/// is called once and BuildForMaster() is not called at all - an example that puts its
/// RunAction in both, as B1 does, still gets exactly one.
class G4VUserActionInitialization {
 public:
  virtual ~G4VUserActionInitialization() = default;
  virtual void Build() const = 0;
  /// Not called. Defined so that an override of it compiles.
  virtual void BuildForMaster() const {}

 protected:
  // Defined in G4RunManager.hh, which is where the run manager these forward to is declared.
  void SetUserAction(G4VUserPrimaryGeneratorAction* a) const;
  void SetUserAction(G4UserRunAction* a) const;
  void SetUserAction(G4UserEventAction* a) const;
  void SetUserAction(G4UserSteppingAction* a) const;
  void SetUserAction(G4UserTrackingAction* a) const;
  void SetUserAction(G4UserStackingAction* a) const;
};
