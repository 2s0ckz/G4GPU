// G4UIsession: counts the interactive sessions, which is how /control/ifBatch and /control/ifInteractive tell a batch run (docs/RISK.md V1137).
#pragma once
#include "g4/G4Types.hh"
#include "g4/globals.hh"

class G4UIsession {
 public:
  G4UIsession() { ++Count(); }
  explicit G4UIsession(G4int batch) : batch_(batch) {}
  virtual ~G4UIsession() { if (batch_ == 0) { --Count(); } }
  G4UIsession(const G4UIsession&) = delete;
  G4UIsession& operator=(const G4UIsession&) = delete;
  virtual G4UIsession* SessionStart() { return nullptr; }
  virtual void PauseSessionStart(const G4String&) {}
  static G4int InSession() { return Count(); }
  G4int GetLastReturnCode() const { return lastRC; }

 protected:
  G4int lastRC = 0;

 private:
  static G4int& Count() { static G4int n = 0; return n; }
  G4int batch_ = 0;
};
