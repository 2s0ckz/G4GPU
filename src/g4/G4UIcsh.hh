#pragma once
#include "g4/G4UIterminal.hh"
class G4UIcsh : public G4VUIshell {
 public:
  explicit G4UIcsh(const G4String& prompt = "%s> ") : G4VUIshell(prompt) {}
};
