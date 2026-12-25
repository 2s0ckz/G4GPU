// G4Step, G4StepPoint, G4Track and the touchable, for a G4UserSteppingAction.
//
// READ THIS BEFORE WRITING A STEPPING ACTION. A step here is not one step.
//
// Geant4 calls UserSteppingAction once per step of every track, on the CPU, and a stepping
// action can therefore see each step individually. This transport takes about 370 nanoseconds
// per event on the whole GPU, with tens of thousands of tracks in flight at once; a host
// virtual call per step would cost more than the physics and would serialise the device.
//
// So the step handed to a stepping action here is an *aggregate*: one per event, per volume
// that has a sensitive detector, carrying the totals for that event in that volume. The
// numbers a stepping action reads off it are:
//
//   GetTotalEnergyDeposit()  the energy deposited in this volume during this event
//   GetPreStepPoint()        this volume, by its touchable, and its material
//
// Everything else that a step has in Geant4 - its length, its track, the point after it, the position, the energy and the time
// of a point - belongs to one step and does not exist here. Those calls end the program and say so (g4/G4Refusal.hh); until
// V1133 they returned zero, and a stepping action that added them up reported it.
//
// The consequence is worth being blunt about. A stepping action that *adds* what it reads -
// which is what B1's does, and what almost every dose or energy-deposit example does - gets
// exactly the right answer, because the sum over an event of the per-step deposits is the
// event's deposit. A stepping action that does anything else - takes a maximum, tests a
// threshold per step, counts steps - does not, and no amount of care inside the callback will fix
// it. IsAggregated() returns true so that such an action can detect the situation and say so.
//
// Per-step quantities are computed on the device, where the steps are: StepTally, or a class of
// your own from G4VUserDeviceSteppingAction.
#pragma once
#include "g4/G4Material.hh"
#include "g4/G4PVPlacement.hh"
#include "g4/G4Refusal.hh"
#include "g4/G4ThreeVector.hh"
#include "g4/G4Types.hh"

class G4ParticleDefinition;

/// What Geant4's touchable does for a stepping action: name the volume a step was in.
///
/// Geant4's touchable also carries the placement history that distinguishes two copies of the
/// same physical volume. There is no history here - the scene is flattened to absolute
/// transforms before it reaches the device - so a touchable does not know its mothers; and the
/// energy of all copies of a volume comes as one step, so which copy it was cannot be asked.
class G4VTouchable {
 public:
  explicit G4VTouchable(G4VPhysicalVolume* pv = nullptr, G4bool several = false) : pv_(pv), several_(several) {}

  G4VPhysicalVolume* GetVolume(G4int depth = 0) const {
    Here(depth, "G4VTouchable::GetVolume of a mother");
    return pv_;
  }
  G4int GetCopyNumber(G4int depth = 0) const {
    OneCopy(depth, "G4VTouchable::GetCopyNumber");
    return (pv_ != nullptr) ? pv_->GetCopyNo() : 0;
  }
  G4int GetReplicaNumber(G4int depth = 0) const { return GetCopyNumber(depth); }
  const G4ThreeVector& GetTranslation(G4int depth = 0) const {
    OneCopy(depth, "G4VTouchable::GetTranslation");
    static const G4ThreeVector zero;
    return (pv_ != nullptr) ? pv_->GetTranslation() : zero;
  }

 private:
  static void Here(G4int depth, const char* call) {
    if (depth != 0) { g4gpu::g4::Refuse(call, "The volumes are flat on the card: a touchable knows its own volume, depth 0, and not the mothers."); }
  }
  void OneCopy(G4int depth, const char* call) const {
    Here(depth, call);
    if (several_) {
      g4gpu::g4::Refuse(call, "The volume has several copies and the step is the sum over them all. Place each copy by itself, with a logical volume of its own.");
    }
  }
  G4VPhysicalVolume* pv_;
  G4bool several_;
};

/// For the programs that name it; the touchable of a step point is one.
class G4TouchableHistory : public G4VTouchable {};

/// Geant4's G4TouchableHandle is a reference-counted handle; the arrow operator is what
/// examples use it through, so a pointer serves the same code.
using G4TouchableHandle = const G4VTouchable*;

class G4StepPoint {
 public:
  const G4VTouchable* GetTouchableHandle() const { return &touchable_; }
  const G4VTouchable* GetTouchable() const { return &touchable_; }
  G4VPhysicalVolume* GetPhysicalVolume() const { return touchable_.GetVolume(); }
  G4Material* GetMaterial() const { return material_; }
  const G4ThreeVector& GetPosition() const { NotOneStep("G4StepPoint::GetPosition"); }
  G4double GetKineticEnergy() const { NotOneStep("G4StepPoint::GetKineticEnergy"); }
  G4double GetGlobalTime() const { NotOneStep("G4StepPoint::GetGlobalTime"); }

  void SetTouchable(const G4VTouchable& t) { touchable_ = t; }
  void SetMaterial(G4Material* m) { material_ = m; }

  [[noreturn]] static void NotOneStep(const char* call) {
    g4gpu::g4::Refuse(call, "The step of a G4UserSteppingAction is an event's sum in one volume. Single steps are on the card: "
                            "G4VUserDeviceSteppingAction, or StepTally (README, \"Step-level scoring\").");
  }

 private:
  G4VTouchable touchable_;
  G4Material* material_ = nullptr;
};

/// Geant4's track, for the hooks whose signature names one. No track reaches the host, so nothing hands one out.
class G4Track {
 public:
  G4int GetTrackID() const { return track_id_; }
  G4int GetParentID() const { return parent_id_; }
  const G4ParticleDefinition* GetDefinition() const { return definition_; }
  G4double GetKineticEnergy() const { return kinetic_energy_; }
  const G4ThreeVector& GetPosition() const { return position_; }
  const G4ThreeVector& GetMomentumDirection() const { return direction_; }
  G4VPhysicalVolume* GetVolume() const { return volume_; }

  void SetTrackID(G4int id) { track_id_ = id; }
  void SetParentID(G4int id) { parent_id_ = id; }
  void SetDefinition(const G4ParticleDefinition* d) { definition_ = d; }
  void SetKineticEnergy(G4double e) { kinetic_energy_ = e; }
  void SetPosition(const G4ThreeVector& p) { position_ = p; }
  void SetMomentumDirection(const G4ThreeVector& d) { direction_ = d; }
  void SetVolume(G4VPhysicalVolume* v) { volume_ = v; }

 private:
  G4int track_id_ = -1;
  G4int parent_id_ = 0;
  const G4ParticleDefinition* definition_ = nullptr;
  G4double kinetic_energy_ = 0;
  G4ThreeVector position_;
  G4ThreeVector direction_;
  G4VPhysicalVolume* volume_ = nullptr;
};

class G4Step {
 public:
  G4StepPoint* GetPreStepPoint() { return &pre_; }
  const G4StepPoint* GetPreStepPoint() const { return &pre_; }
  /// Where Geant4's code asks whether the step crossed a boundary.
  const G4StepPoint* GetPostStepPoint() const { G4StepPoint::NotOneStep("G4Step::GetPostStepPoint"); }
  /// All tracks of the event are in the sum, so its particle, its number and its energy have no answer.
  G4Track* GetTrack() const { G4StepPoint::NotOneStep("G4Step::GetTrack"); }

  G4double GetTotalEnergyDeposit() const { return edep_; }
  G4double GetStepLength() const { G4StepPoint::NotOneStep("G4Step::GetStepLength"); }
  G4double GetDeltaTime() const { G4StepPoint::NotOneStep("G4Step::GetDeltaTime"); }

  /// Always true here. A stepping action that needs individual steps should test this and
  /// say so rather than quietly producing a number that means something else.
  G4bool IsAggregated() const { return true; }

  void SetTotalEnergyDeposit(G4double e) { edep_ = e; }

 private:
  G4StepPoint pre_;
  G4double edep_ = 0;
};
