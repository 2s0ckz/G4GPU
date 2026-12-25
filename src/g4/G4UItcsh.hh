// The shell with history of 11.1.1. Here it is a prompt as any other.
#pragma once
#include "g4/G4UIterminal.hh"
class G4UItcsh : public G4VUIshell {
 public:
  explicit G4UItcsh(const G4String& prompt = "%s> ", G4int = 100) : G4VUIshell(prompt) {}
};
