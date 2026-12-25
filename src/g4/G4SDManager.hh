// Sensitive detectors and primitive scorers, as Geant4 arranges them.
//
// In Geant4 a logical volume becomes sensitive by being given a G4VSensitiveDetector, and the
// common case is a G4MultiFunctionalDetector carrying one or more G4VPrimitiveScorer objects
// (G4PSDoseDeposit, G4PSEnergyDeposit, ...). That structure is kept here, because it is what a
// veteran user reaches for and because it already expresses what the GUI needs: a named
// scorer, of a chosen quantity, attached to chosen volumes.
//
// What reaches the device is much simpler: each volume carries a `score_index`, and the
// stepping kernels add into that slot. The manager's job is to turn detector objects into
// those indices and to hold the results afterwards.
#pragma once
#include <algorithm>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <typeinfo>
#include <vector>
#include "g4/G4Exception.hh"
#include "g4/G4HCofThisEvent.hh"
#include "g4/G4HCtable.hh"
#include "g4/G4LogicalVolume.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4Types.hh"
#include "g4/G4UnitsTable.hh"
#include "g4/G4ios.hh"

/// What a scorer accumulates.
enum class G4ScoreQuantity {
  kEnergyDeposit,  ///< MeV summed in the volume
  kDoseDeposit,    ///< Gy: energy deposit divided by the volume's mass
  kFlatSurfaceFlux,
  kTrackLength,    ///< mm of track summed over the volume
  kCellFlux,       ///< track length / volume, i.e. fluence
  kNofStep,
  kOwn,  ///< a scorer class of the program's own, which is refused
};

class G4MultiFunctionalDetector;
class G4Step;
class G4TouchableHistory;

/// Base of the primitive scorers. Geant4's G4VPrimitiveScorer has a much larger interface;
/// what matters here is the name and the quantity, because the accumulation itself happens in
/// the stepping kernels rather than in a Fill() callback.
class G4VPrimitiveScorer {
 public:
  /// @param depth  which volume's copy number is the key of the scorer's map of an event: 0 for the scored volume, 1 for its mother, and so on
  G4VPrimitiveScorer(const G4String& name, G4ScoreQuantity q, G4int depth = 0) : name_(name), quantity_(q), depth_(depth) {}
  /// Geant4's, for a class of the program's own. It compiles with this and the virtuals below, and the run is refused by its name: the steps are on the card.
  G4VPrimitiveScorer(const G4String& name, G4int depth = 0) : G4VPrimitiveScorer(name, G4ScoreQuantity::kOwn, depth) {}
  virtual ~G4VPrimitiveScorer() = default;
  virtual void Initialize(G4HCofThisEvent*) {}
  virtual void EndOfEvent(G4HCofThisEvent*) {}
  virtual void clear() {}
  virtual void DrawAll() {}
  virtual void PrintAll() {}

  const G4String& GetName() const { return name_; }
  G4ScoreQuantity GetQuantity() const { return quantity_; }
  G4int GetDepth() const { return depth_; }

  /// The unit in which a program wants to print: *value / scorer->GetUnitValue(). The maps, and `total`, are in internal units and in MeV or Gy whatever it is.
  virtual void SetUnit(const G4String& unit) { unit_name_ = unit; }
  const G4String& GetUnit() const { return unit_name_; }
  G4double GetUnitValue() const { return unit_value_; }

  void SetMultiFunctionalDetector(G4MultiFunctionalDetector* d) { detector_ = d; }
  G4MultiFunctionalDetector* GetMultiFunctionalDetector() const { return detector_; }
  /// The number of its collection in G4HCofThisEvent, -1 before the scorer is in a detector.
  inline G4int GetCollectionID(G4int) const;

  /// Of the port, for a scorer that stands for a slot of the card: it is to be split by the copy numbers up to this depth, and by the mass of the copies too. -1 for no.
  G4int split_depth = -1;
  G4bool split_mass = false;

  /// Whether this scorer wants a value per voxel rather than one per volume. Only
  /// G4PSEnergyDeposit3D says yes, and only a voxel volume can honour it.
  virtual G4bool IsPerVoxel() const { return false; }

  /// Index into the run's score array, assigned when the detector is flattened.
  G4int device_index = -1;
  /// Accumulated value after a run, in the quantity's own unit.
  G4double total = 0;
  /// Sum of squares over events, for the statistical uncertainty.
  G4double total_sq = 0;

  /// Whether Accept() below does anything, and so whether the per-event path has to run.
  ///
  /// False for every stock scorer, and that is load-bearing rather than an optimisation. A
  /// stock scorer's total comes straight from the device's per-event array, summed in a fixed
  /// order - and those totals are what example B1's 0.09-sigma agreement with Geant4 is
  /// measured on. Routing them through a host-side loop, even one that changes nothing, would
  /// re-associate the additions and move the last digits of a validated number. So the filtered
  /// path is a separate path, taken only by scorers that say they need it.
  virtual G4bool IsFiltered() const { return false; }

  /// A per-event hook: whether this event's contribution counts, and how much of it.
  ///
  /// READ THIS BEFORE OVERRIDING. The value handed over is **one event's total in this
  /// scorer's volumes**, not one step's deposit. Individual steps happen inside a device
  /// kernel tens of thousands at a time and are never on the host; the same aggregation, and
  /// the same consequences, as the step given to a G4UserSteppingAction - the whole argument
  /// is at the top of g4/G4Step.hh.
  ///
  /// So a threshold written here is a threshold on the *event*, not on the step. That is a
  /// meaningful thing to want - it is a coincidence gate, a detector trigger - but it is not
  /// the same thing as "ignore deposits below 10 keV", and an override that means the second
  /// will quietly compute the first.
  ///
  /// Return false to drop the event. Scale @p value to weight it.
  virtual G4bool Accept(G4double& value, G4int event_id) {
    (void)value;
    (void)event_id;
    return true;
  }

  /// Accumulated through Accept(), when IsFiltered() is true. Ignored otherwise.
  G4double filtered_total = 0;
  G4double filtered_total_sq = 0;

 protected:
  virtual G4bool ProcessHits(G4Step*, G4TouchableHistory*) { return false; }
  virtual G4int GetIndex(G4Step*) { return 0; }
  /// Geant4's: a unit of another kind is not taken, and a warning says so.
  void CheckAndSetUnit(const G4String& unit, const G4String& category) {
    if (G4UnitDefinition::GetCategory(unit) == category) {
      unit_name_ = unit;
      unit_value_ = G4UnitDefinition::GetValueOf(unit);
    } else {
      G4Exception("G4VPrimitiveScorer::CheckAndSetUnit", "Det0151", JustWarning, ("Invalid unit [" + unit + "] (Current  unit is [" + GetUnit() + "] ) requested for " + GetName()).c_str());
    }
  }

 private:
  G4String name_;
  G4ScoreQuantity quantity_;
  G4int depth_;
  G4String unit_name_ = "NoUnit";
  G4double unit_value_ = 1;
  G4MultiFunctionalDetector* detector_ = nullptr;
};

class G4PSEnergyDeposit : public G4VPrimitiveScorer {
 public:
  explicit G4PSEnergyDeposit(const G4String& name, G4int depth = 0) : G4PSEnergyDeposit(name, "MeV", depth) {}
  G4PSEnergyDeposit(const G4String& name, const G4String& unit, G4int depth = 0) : G4VPrimitiveScorer(name, G4ScoreQuantity::kEnergyDeposit, depth) { G4PSEnergyDeposit::SetUnit(unit); }
  void SetUnit(const G4String& unit) override { CheckAndSetUnit(unit, "Energy"); }
};

/// Per-cell energy deposit in a voxel volume, as G4PSEnergyDeposit3D scores it.
///
/// Geant4's 3D scorers key a hits map by the copy number of the replica the step was in, which
/// for a parameterised voxel phantom is the cell. The same thing happens here, with the cell
/// index in the voxel store standing in for the copy number - it is the same number, computed
/// the same way from the same grid.
///
/// Attaching one changes the *stepping* of the volume it is attached to: steps then end at
/// every cell boundary rather than only where the material changes, so a deposit belongs to
/// exactly one cell. Geant4 pays the same cost, for the same reason, through the boundary at
/// every replica.
///
/// `total` and `total_sq` still hold the volume's sum, so the same scorer reports both the
/// distribution and the number it would have reported without this.
class G4PSEnergyDeposit3D : public G4VPrimitiveScorer {
 public:
  explicit G4PSEnergyDeposit3D(const G4String& name)
      : G4VPrimitiveScorer(name, G4ScoreQuantity::kEnergyDeposit) {}

  G4bool IsPerVoxel() const override { return true; }

  /// Energy deposit per cell in MeV, indexed by the cell's index in the voxel store. Filled
  /// by the run manager after a run; empty before one.
  std::vector<G4double> cells;
};

class G4PSDoseDeposit : public G4VPrimitiveScorer {
 public:
  explicit G4PSDoseDeposit(const G4String& name, G4int depth = 0) : G4PSDoseDeposit(name, "Gy", depth) {}
  G4PSDoseDeposit(const G4String& name, const G4String& unit, G4int depth = 0) : G4VPrimitiveScorer(name, G4ScoreQuantity::kDoseDeposit, depth) { G4PSDoseDeposit::SetUnit(unit); }
  void SetUnit(const G4String& unit) override { CheckAndSetUnit(unit, "Dose"); }
};

class G4PSTrackLength : public G4VPrimitiveScorer {
 public:
  explicit G4PSTrackLength(const G4String& name)
      : G4VPrimitiveScorer(name, G4ScoreQuantity::kTrackLength) {}
};

class G4PSCellFlux : public G4VPrimitiveScorer {
 public:
  explicit G4PSCellFlux(const G4String& name)
      : G4VPrimitiveScorer(name, G4ScoreQuantity::kCellFlux) {}
};

class G4PSNofStep : public G4VPrimitiveScorer {
 public:
  explicit G4PSNofStep(const G4String& name)
      : G4VPrimitiveScorer(name, G4ScoreQuantity::kNofStep) {}
};

/// The names of a detector's collections.
class G4CollectionNameVector : public std::vector<G4String> {
 public:
  void insert(const G4String& name) { push_back(name); }
};

/// The virtuals are there so that a class of the program's own compiles as it is and is then refused by name (Give, below): the steps are on the card, and nobody would call it.
class G4VSensitiveDetector {
 public:
  /// "a/b/name" is the detector "name" in the directory "/a/b/". Until V1216 GetName gave the whole.
  explicit G4VSensitiveDetector(const G4String& name) {
    const std::size_t slash = name.rfind('/');
    name_ = slash == std::string::npos ? name : G4String(name.substr(slash + 1));
    path_ = slash == std::string::npos ? G4String("/") : G4String(name.substr(0, slash + 1));
    if (path_[0] != '/') { path_ = "/" + path_; }
  }
  virtual ~G4VSensitiveDetector() = default;
  const G4String& GetName() const { return name_; }
  const G4String& GetPathName() const { return path_; }
  G4String GetFullPathName() const { return path_ + name_; }

  G4int GetNumberOfCollections() const { return static_cast<G4int>(collectionName.size()); }
  G4String GetCollectionName(G4int i) const { return collectionName[static_cast<std::size_t>(i)]; }

  virtual std::vector<G4VPrimitiveScorer*> GetScorers() const { return {}; }

  virtual void Initialize(G4HCofThisEvent*) {}
  virtual void EndOfEvent(G4HCofThisEvent*) {}
  virtual void clear() {}
  virtual void DrawAll() {}
  virtual void PrintAll() {}
  void SetVerboseLevel(G4int v) { verboseLevel = v; }

 protected:
  virtual G4bool ProcessHits(G4Step*, G4TouchableHistory*) { return false; }
  G4int verboseLevel = 0;
  G4CollectionNameVector collectionName;

 private:
  G4String name_, path_;
};

/// A detector that holds primitive scorers, exactly as G4MultiFunctionalDetector does.
class G4MultiFunctionalDetector : public G4VSensitiveDetector {
 public:
  explicit G4MultiFunctionalDetector(const G4String& name) : G4VSensitiveDetector(name) {}

  inline G4bool RegisterPrimitive(G4VPrimitiveScorer* s);
  G4bool RemovePrimitive(G4VPrimitiveScorer* s) {
    const auto at = std::find(scorers_.begin(), scorers_.end(), s);
    if (at == scorers_.end()) { return false; }
    scorers_.erase(at);
    s->SetMultiFunctionalDetector(nullptr);
    return true;
  }
  G4int GetNumberOfPrimitives() const { return static_cast<G4int>(scorers_.size()); }
  G4VPrimitiveScorer* GetPrimitive(G4int i) const { return scorers_[static_cast<std::size_t>(i)]; }
  std::vector<G4VPrimitiveScorer*> GetScorers() const override { return scorers_; }

 private:
  std::vector<G4VPrimitiveScorer*> scorers_;
};

class G4SDManager {
 public:
  static G4SDManager* GetSDMpointer() {
    static G4SDManager inst;
    return &inst;
  }

  /// Forgets every detector and attachment.
  ///
  /// The GUI rebuilds the whole G4 graph on every edit, and clears G4PVPlacement's,
  /// G4LogicalVolume's, G4Material's and G4Element's registries to do it - because they are
  /// global and additive, and a rebuild that did not clear them would keep the previous
  /// version's volumes in the scene. This one was missed.
  ///
  /// Keeping it was not merely a leak. `attached_` is keyed by G4LogicalVolume*, and a freed
  /// volume's address is reused by the next allocation - so a *fresh* logical volume could
  /// find a *stale* detector under its own address, and with it a stale device_index left over
  /// from a run with a different number of scorers. That index is what the kernels write
  /// through. The symptom was every score in the scene reading exactly zero, transport and
  /// geometry both provably correct, after adding a second scorer.
  void Reset() {
    for (G4VSensitiveDetector* sd : detectors_) {
      for (G4VPrimitiveScorer* ps : sd->GetScorers()) { ps->device_index = -1; }
    }
    detectors_.clear();
    scorers_.clear();
    attached_.clear();
    collections_ = G4HCtable();
  }

  void AddNewDetector(G4VSensitiveDetector* sd) {
    detectors_.push_back(sd);
    for (G4int i = 0; i < sd->GetNumberOfCollections(); ++i) { AddNewCollection(sd->GetName(), sd->GetCollectionName(i)); }
  }
  /// Of the port, for the run manager: a detector that is not the program's, so its scorer has no collection.
  void AddSlot(G4VSensitiveDetector* sd) { detectors_.push_back(sd); }
  void AddNewCollection(const G4String& detector, const G4String& collection) { collections_.Registor(detector, collection); }

  /// The number of a collection in G4HCofThisEvent, by "detector/scorer" or by the scorer's name alone. -1 if there is none, -2 if there are several, and Geant4's line.
  G4int GetCollectionID(const G4String& name) const {
    const G4int id = collections_.GetCollectionID(name);
    if (id == -1) { G4cout << "<" << name << "> is not found." << G4endl; }
    if (id == -2) { G4cout << "<" << name << "> is ambiguous." << G4endl; }
    return id;
  }
  G4int GetCollectionID(const G4VHitsCollection* c) const { return GetCollectionID(G4String(c->GetSDname() + "/" + c->GetName())); }
  G4HCtable* GetHCtable() const { return const_cast<G4HCtable*>(&collections_); }
  G4int GetCollectionCapacity() const { return collections_.entries(); }
  /// There is nothing it would print here.
  void SetVerboseLevel(G4int v) { (void)v; }

  /// Ends the program for a detector class of its own.
  static void NotOfItsOwn(const G4VSensitiveDetector* sd) {
    if (sd != nullptr && dynamic_cast<const G4MultiFunctionalDetector*>(sd) == nullptr) {
      g4gpu::g4::Refuse(("a sensitive detector class of the user's own (\"" + sd->GetName() + "\")").c_str(), "Its ProcessHits would never be called: the steps are on the card. "
                        "Use a G4MultiFunctionalDetector with G4PSEnergyDeposit or G4PSDoseDeposit, or a G4VUserDeviceSteppingAction.");
    }
  }

  /// By the name with its directory. Null, with Geant4's line unless @p warning is false, if there is none.
  G4VSensitiveDetector* FindSensitiveDetector(const G4String& name, G4bool warning = true) const {
    const G4String full = name.empty() || name[0] != '/' ? G4String("/" + name) : name;
    // Geant4 keeps one of a name, the last that came.
    for (auto sd = detectors_.rbegin(); sd != detectors_.rend(); ++sd) { if ((*sd)->GetFullPathName() == full) { return *sd; } }
    if (warning) { G4cout << full.substr(full.rfind('/') + 1) << " is not found in " << full.substr(0, full.rfind('/') + 1) << G4endl; }
    return nullptr;
  }

  /// Attaches @p sd to @p lv. Geant4 spells this
  /// G4VUserDetectorConstruction::SetSensitiveDetector; both routes end up here.
  void Attach(G4LogicalVolume* lv, G4VSensitiveDetector* sd) {
    if (lv == nullptr || sd == nullptr) { return; }
    attached_[lv] = sd;
    lv->SetSensitive(true);
  }

  void Detach(const G4LogicalVolume* lv) { attached_.erase(const_cast<G4LogicalVolume*>(lv)); }

  G4VSensitiveDetector* DetectorFor(const G4LogicalVolume* lv) const {
    const auto it = attached_.find(const_cast<G4LogicalVolume*>(lv));
    return (it == attached_.end()) ? nullptr : it->second;
  }

  const std::vector<G4VSensitiveDetector*>& Detectors() const { return detectors_; }

  /// Every scorer of every attached detector, in the order their indices were assigned.
  const std::vector<G4VPrimitiveScorer*>& Scorers() const { return scorers_; }

  /// Assigns device indices. Called once by the flattener; a scorer shared between volumes
  /// keeps one index, so the volumes sum into the same slot - which is what "one scorer over
  /// several volumes" has to mean.
  ///
  /// The walk is over `detectors_`, which is in registration order, and *not* over the
  /// attachment map, which is keyed by G4LogicalVolume* and so iterates in address order.
  /// Address order is arbitrary: with two scorers, whether the first one registered got slot 0
  /// or slot 1 depended on where the allocator happened to put two logical volumes. The run's
  /// score array is indexed by slot, so anything that assumed "result i belongs to the scorer I
  /// declared i-th" was right by luck and wrong on the next build. Registration order makes
  /// that assumption true.
  ///
  /// AddNewDetector is called for every SetSensitiveDetector, so a detector attached to three
  /// volumes appears three times; the device_index >= 0 test below is what makes that a no-op
  /// rather than three slots.
  void AssignIndices() {
    scorers_.clear();
    for (G4VSensitiveDetector* sd : detectors_) {
      for (G4VPrimitiveScorer* ps : sd->GetScorers()) {
        if (ps->device_index >= 0) { continue; }
        ps->device_index = static_cast<G4int>(scorers_.size());
        ps->total = 0;
        ps->total_sq = 0;
        scorers_.push_back(ps);
      }
    }
  }

  /// The scorer slot a logical volume feeds, or -1. A detector with several scorers uses the
  /// first; the kernels accumulate energy deposit once per volume and the host converts it
  /// into whatever each scorer reports, so the distinction between dose and energy deposit is
  /// made after the run, not during it.
  G4int SlotFor(G4LogicalVolume* lv) const {
    G4VSensitiveDetector* sd = DetectorFor(lv);
    if (sd == nullptr) { return -1; }
    const auto ps = sd->GetScorers();
    return ps.empty() ? -1 : ps.front()->device_index;
  }

  /// Whether the scorer a logical volume feeds wants a value per voxel. Same "the first one
  /// decides" rule as SlotFor, and for the same reason: the kernels accumulate once per step,
  /// so what the volume feeds is one slot however many scorers read it afterwards.
  G4bool PerVoxelFor(G4LogicalVolume* lv) const {
    G4VSensitiveDetector* sd = DetectorFor(lv);
    if (sd == nullptr) { return false; }
    const auto ps = sd->GetScorers();
    return !ps.empty() && ps.front()->IsPerVoxel();
  }

  /// Of the port: the scorer that stands for the slot of a volume, null for a volume without one.
  const G4VPrimitiveScorer* SlotScorer(const G4LogicalVolume* lv) const {
    const G4VSensitiveDetector* const sd = DetectorFor(lv);
    if (sd == nullptr) { return nullptr; }
    const auto ps = sd->GetScorers();
    return ps.empty() ? nullptr : ps.front();
  }

 private:
  G4HCtable collections_;
  std::vector<G4VSensitiveDetector*> detectors_;
  std::vector<G4VPrimitiveScorer*> scorers_;
  std::map<G4LogicalVolume*, G4VSensitiveDetector*> attached_;
};

inline G4bool G4MultiFunctionalDetector::RegisterPrimitive(G4VPrimitiveScorer* s) {
  if (std::find(scorers_.begin(), scorers_.end(), s) != scorers_.end()) {
    G4Exception("G4MultiFunctionalDetector::RegisterPrimitive", "Det0101", JustWarning,
                ("Primitive <" + s->GetName() + "> is already defined in <" + GetName() + ">.\nMethod RegisterPrimitive() is ignored.").c_str());
    return false;
  }
  scorers_.push_back(s);
  s->SetMultiFunctionalDetector(this);
  collectionName.insert(s->GetName());
  auto* const manager = G4SDManager::GetSDMpointer();
  const auto& known = manager->Detectors();
  if (std::find(known.begin(), known.end(), this) != known.end()) { manager->AddNewCollection(GetName(), s->GetName()); }
  return true;
}

inline G4int G4VPrimitiveScorer::GetCollectionID(G4int) const {
  return detector_ == nullptr ? -1 : G4SDManager::GetSDMpointer()->GetCollectionID(G4String(detector_->GetName() + "/" + name_));
}

inline G4int G4HCtable::GetCollectionID(G4VSensitiveDetector* sd) const {
  if (sd->GetNumberOfCollections() != 1) {
    G4cerr << "Sensitive detector <" << sd->GetName() << "> " << (sd->GetNumberOfCollections() < 1 ? "does not have a registered hits collection." : "has more than one registered hits collections.") << G4endl;
    if (sd->GetNumberOfCollections() > 1) {
      G4cerr << "Candidates are : ";
      for (G4int i = 0; i < sd->GetNumberOfCollections(); ++i) { G4cerr << sd->GetCollectionName(i) << " "; }
      G4cerr << G4endl;
    }
    return -1;
  }
  for (G4int i = 0; i < entries(); ++i) { if (GetSDname(i) == sd->GetName()) { return i; } }
  return -1;
}

inline void G4LogicalVolume::SetSensitiveDetector(G4VSensitiveDetector* sd) {
  auto* const manager = G4SDManager::GetSDMpointer();
  G4SDManager::NotOfItsOwn(sd);
  sensitive_ = false;
  manager->Detach(this);
  if (sd == nullptr) { return; }
  const auto& known = manager->Detectors();
  if (std::find(known.begin(), known.end(), sd) == known.end()) { manager->AddNewDetector(sd); }
  manager->Attach(this, sd);
}
inline G4VSensitiveDetector* G4LogicalVolume::GetSensitiveDetector() const { return G4SDManager::GetSDMpointer()->DetectorFor(this); }
