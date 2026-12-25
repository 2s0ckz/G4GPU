// The states of a Geant4 program. G4StateManager.hh says when this one is in which.
#pragma once

enum G4ApplicationState {
  G4State_PreInit,
  G4State_Init,
  G4State_Idle,
  G4State_GeomClosed,
  G4State_EventProc,
  G4State_Quit,
  G4State_Abort
};
