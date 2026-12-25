// G4StateManager: the state the program is in, which decides whether a command is available (G4UIcommand::AvailableForStates).
//
// G4RunManager sets it where Geant4's does: Init while the geometry is made, Idle after it, GeomClosed from BeginOfRunAction to EndOfRunAction, with GeneratePrimaries,
// and EventProc in the actions of an event. The events of a run are on the card together, so EventProc is the state while they are handed to those
// actions, not while they are tracked.
#pragma once
#include <vector>

#include "g4/G4ApplicationState.hh"
#include "g4/G4Types.hh"

class G4VExceptionHandler;

class G4VStateDependent {
 public:
  explicit inline G4VStateDependent(G4bool bottom = false);
  inline virtual ~G4VStateDependent();
  G4VStateDependent(const G4VStateDependent&) = delete;
  G4VStateDependent& operator=(const G4VStateDependent&) = delete;
  /// False forbids the change; those after it in the order of their making are not asked then, but the one at the bottom always is, and its word counts alone.
  virtual G4bool Notify(G4ApplicationState requested) = 0;
};

class G4StateManager {
 public:
  static G4StateManager* GetStateManager() {
    static auto* const m = new G4StateManager;  // not deleted: dependents that are static may outlive it
    return m;
  }
  G4ApplicationState GetCurrentState() const { return now_; }
  G4ApplicationState GetPreviousState() const { return before_; }
  /// False, and nothing done, for the end of the program that /control/suppressAbortion holds back: 1 during the actions of an event, 2 always.
  G4bool SetNewState(G4ApplicationState s) {
    if (s == G4State_Abort && (suppress_ == 2 || (suppress_ == 1 && now_ == G4State_EventProc))) { return false; }
    const G4ApplicationState was = before_;
    before_ = now_;
    G4bool ack = true;
    for (std::size_t i = 0; ack && i < dependents_.size(); ++i) { ack = dependents_[i]->Notify(s); }
    if (bottom_ != nullptr) { ack = bottom_->Notify(s); }
    if (ack) {
      now_ = s;
    } else {
      before_ = was;
    }
    return ack;
  }
  G4bool RegisterDependent(G4VStateDependent* d, G4bool bottom = false) {
    if (bottom && bottom_ != nullptr) { dependents_.push_back(bottom_); }
    if (bottom) { bottom_ = d; } else { dependents_.push_back(d); }
    return true;
  }
  /// The one at the bottom stays, as in Geant4 - but for the end of its own life, after which it could not be asked.
  G4bool DeregisterDependent(G4VStateDependent* d) {
    G4bool there = false;
    for (std::size_t i = 0; i < dependents_.size();) {
      if (dependents_[i] == d) {
        dependents_.erase(dependents_.begin() + static_cast<std::ptrdiff_t>(i));
        there = true;
      } else {
        ++i;
      }
    }
    return there;
  }
  void SetSuppressAbortion(G4int i) { suppress_ = i; }
  G4int GetSuppressAbortion() const { return suppress_; }
  void SetExceptionHandler(G4VExceptionHandler* h) { handler_ = h; }
  G4VExceptionHandler* GetExceptionHandler() const { return handler_; }
  G4String GetStateString(G4ApplicationState s) const {
    static const char* const kNames[] = {"PreInit", "Init", "Idle", "GeomClosed", "EventProc", "Quit", "Abort"};
    return kNames[s];
  }

 private:
  friend class G4VStateDependent;
  std::vector<G4VStateDependent*> dependents_;
  G4VStateDependent* bottom_ = nullptr;
  G4int suppress_ = 0;
  G4VExceptionHandler* handler_ = nullptr;
  G4ApplicationState now_ = G4State_PreInit, before_ = G4State_PreInit;
};

inline G4VStateDependent::G4VStateDependent(G4bool bottom) { G4StateManager::GetStateManager()->RegisterDependent(this, bottom); }
inline G4VStateDependent::~G4VStateDependent() {
  auto* const m = G4StateManager::GetStateManager();
  m->DeregisterDependent(this);
  if (m->bottom_ == this) { m->bottom_ = nullptr; }
}
