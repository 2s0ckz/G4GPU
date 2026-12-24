// G4StateManager: the state the program is in, which decides whether a command is available (G4UIcommand::AvailableForStates).
//
// G4RunManager sets it where Geant4's does: Init while the geometry is made, Idle after it, GeomClosed from BeginOfRunAction to EndOfRunAction, with GeneratePrimaries,
// and EventProc in the actions of an event. The events of a run are on the card together, so EventProc is the state while they are handed to those
// actions, not while they are tracked.
#pragma once
#include "g4/G4ApplicationState.hh"
#include "g4/G4Types.hh"

class G4VExceptionHandler;

class G4StateManager {
 public:
  static G4StateManager* GetStateManager() {
    static G4StateManager m;
    return &m;
  }
  G4ApplicationState GetCurrentState() const { return now_; }
  G4ApplicationState GetPreviousState() const { return before_; }
  /// False, and nothing done, for the end of the program that /control/suppressAbortion holds back: 1 during the actions of an event, 2 always.
  G4bool SetNewState(G4ApplicationState s) {
    if (s == G4State_Abort && (suppress_ == 2 || (suppress_ == 1 && now_ == G4State_EventProc))) { return false; }
    before_ = now_;
    now_ = s;
    return true;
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
  G4int suppress_ = 0;
  G4VExceptionHandler* handler_ = nullptr;
  G4ApplicationState now_ = G4State_PreInit, before_ = G4State_PreInit;
};
