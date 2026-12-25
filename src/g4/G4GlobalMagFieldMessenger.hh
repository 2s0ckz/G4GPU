// G4GlobalMagFieldMessenger: the examples make one with a field of zero, which in Geant4 is no field at all. That works, with its two commands. A field that is not zero ends the
// program: tracks go straight on the card.
#pragma once
#include "g4/G4Refusal.hh"
#include "g4/G4ThreeVector.hh"
#include "g4/G4UIcmdWith3VectorAndUnit.hh"
#include "g4/G4UIcmdWithAnInteger.hh"
#include "g4/G4UIdirectory.hh"
#include "g4/G4UImessenger.hh"
#include "g4/globals.hh"

class G4GlobalMagFieldMessenger : public G4UImessenger {
 public:
  explicit G4GlobalMagFieldMessenger(const G4ThreeVector& value = G4ThreeVector()) : directory_("/globalField/"), set_("/globalField/setValue", this), verbose_("/globalField/verbose", this) {
    directory_.SetGuidance("Global uniform magnetic field UI commands");
    set_.SetGuidance("Set uniform magnetic field value.");
    set_.SetParameterName("Bx", "By", "By", false);
    set_.SetUnitCategory("Magnetic flux density");
    set_.AvailableForStates(G4State_PreInit, G4State_Idle);
    verbose_.SetGuidance("Set verbose level: ");
    verbose_.SetGuidance("  0: no output");
    verbose_.SetGuidance("  1: printing new field value");
    verbose_.SetParameterName("globalFieldVerbose", false);
    verbose_.SetRange("globalFieldVerbose>=0");
    verbose_.AvailableForStates(G4State_PreInit, G4State_Idle);
    SetFieldValue(value);
  }
  void SetNewValue(G4UIcommand* command, G4String value) override {
    if (command == &set_) { SetFieldValue(set_.GetNew3VectorValue(value)); }
    if (command == &verbose_) { level_ = verbose_.GetNewIntValue(value); }
  }
  void SetFieldValue(const G4ThreeVector& value) {
    if (!(value == G4ThreeVector())) {
      g4gpu::g4::Refuse("G4GlobalMagFieldMessenger with a field that is not zero", "There is no electric or magnetic field on the card, and tracks would go straight. A field of (0, 0, 0) is taken.");
    }
    if (level_ > 0) { G4cout << "Magnetic field is inactive, fieldValue = (0,0,0)." << G4endl; }
  }
  G4ThreeVector GetFieldValue() const { return G4ThreeVector(); }
  void SetVerboseLevel(G4int level) { level_ = level; }
  G4int GetVerboseLevel() const { return level_; }

 private:
  G4int level_ = 0;
  G4UIdirectory directory_;
  G4UIcmdWith3VectorAndUnit set_;
  G4UIcmdWithAnInteger verbose_;
};
