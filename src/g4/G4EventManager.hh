// The event that is being processed, for a run action or a detector class that asks for it.
//
// The rest of Geant4's class (stacks, trajectories, tracks handed in) is about tracks, which are on the card.
#pragma once
#include "g4/G4Event.hh"

class G4EventManager {
 public:
  static G4EventManager* GetEventManager() { static G4EventManager m; return &m; }
  /// Null when no event is being processed; as in Geant4 also while GeneratePrimaries makes one and in G4Run::RecordEvent.
  const G4Event* GetConstCurrentEvent() const { return current_; }
  G4Event* GetNonconstCurrentEvent() const { return current_; }
  void AbortCurrentEvent() { g4gpu::g4::Refuse("G4EventManager::AbortCurrentEvent", "The events of a run have been on the card all at once: there is nothing left to abort."); }
  void KeepTheCurrentEvent() { g4gpu::g4::Refuse("G4EventManager::KeepTheCurrentEvent", "An event has no hits and no trajectories here that could be kept."); }
  G4int GetVerboseLevel() const { return verbose_; }
  void SetVerboseLevel(G4int v) { verbose_ = v; }
  /// Of the port: the run manager says which event it is.
  void SetCurrentEvent(G4Event* e) { current_ = e; }

 private:
  G4EventManager() = default;
  G4Event* current_ = nullptr;
  G4int verbose_ = 0;
};
