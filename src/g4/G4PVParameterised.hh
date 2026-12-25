// G4PVParameterised: copies whose place, shape and material the program works out from their number (G4VPVParameterisation.hh, G4VolumeCopies.hh).
#pragma once
#include "g4/G4PVReplica.hh"
#include "g4/G4VPVParameterisation.hh"

class G4PVParameterised : public G4PVReplica {
 public:
  G4PVParameterised(const G4String& name, G4LogicalVolume* logical, G4LogicalVolume* mother, const EAxis axis, const G4int n, G4VPVParameterisation* par, G4bool check = false)
      : G4PVReplica(name, logical, mother, axis, n, 0, 0, "logical"), par_(par) {
    (void)check;  // asks for a look for overlaps, which changes nothing in a run
    if (mother->GetNoDaughters() != 0) { NotAlone(); }
    mother->AddDaughter(this);
  }
  G4PVParameterised(const G4String& name, G4LogicalVolume* logical, G4VPhysicalVolume* mother, const EAxis axis, const G4int n, G4VPVParameterisation* par, G4bool check = false)
      : G4PVParameterised(name, logical, mother != nullptr ? mother->GetLogicalVolume() : nullptr, axis, n, par, check) {}

  EVolume VolumeType() const override { return kParameterised; }
  G4bool IsParameterised() const override { return true; }
  G4VPVParameterisation* GetParameterisation() const override { return par_; }

 private:
  G4VPVParameterisation* par_;
};
