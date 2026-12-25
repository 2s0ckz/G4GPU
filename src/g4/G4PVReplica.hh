// G4PVReplica: a mother cut into equal cells along one axis. What a cell is here, and which ones are refused: G4VolumeCopies.hh.
#pragma once
#include "g4/G4Exception.hh"
#include "g4/G4LogicalVolume.hh"
#include "g4/G4VPhysicalVolume.hh"

class G4PVReplica : public G4VPhysicalVolume {
 public:
  G4PVReplica(const G4String& name, G4LogicalVolume* logical, G4LogicalVolume* mother, const EAxis axis, const G4int n, const G4double width, const G4double offset = 0)
      : G4PVReplica(name, logical, mother, axis, n, width, offset, "logical") {
    mother->AddDaughter(this);
    if (mother->GetNoDaughters() != 1) { NotAlone(); }
  }
  G4PVReplica(const G4String& name, G4LogicalVolume* logical, G4VPhysicalVolume* mother, const EAxis axis, const G4int n, const G4double width, const G4double offset = 0)
      : G4PVReplica(name, logical, mother != nullptr ? mother->GetLogicalVolume() : nullptr, axis, n, width, offset, "physical") {
    GetMotherLogical()->AddDaughter(this);
    if (GetMotherLogical()->GetNoDaughters() != 1) { NotAlone(); }
  }

  EVolume VolumeType() const override { return kReplica; }
  G4bool IsMany() const override { return false; }
  G4int GetCopyNo() const override { return copy_; }
  void SetCopyNo(G4int n) override { copy_ = n; }
  G4bool IsReplicated() const override { return true; }
  G4bool IsParameterised() const override { return false; }
  G4VPVParameterisation* GetParameterisation() const override { return nullptr; }
  G4int GetMultiplicity() const override { return n_; }
  void GetReplicationData(EAxis& axis, G4int& n, G4double& width, G4double& offset, G4bool& consuming) const override {
    axis = axis_; n = n_; width = width_; offset = offset_; consuming = true;
  }

 protected:
  /// Does not tell the mother: a derived class does, when the volume is one of its kind.
  G4PVReplica(const G4String& name, G4LogicalVolume* logical, G4LogicalVolume* mother, EAxis axis, G4int n, G4double width, G4double offset, const char* mothers_kind)
      : G4VPhysicalVolume(axis == kPhi ? new G4RotationMatrix : nullptr, {}, name, logical, mother), axis_(axis), n_(n), width_(width), offset_(offset) {
    if (mother == nullptr) {
      Fatal(mothers_kind[0] == 'l' ? "NULL pointer specified as mother volume for " + name + "." : "NULL pointer specified as mother volume.");
    } else if (logical == mother) {
      Fatal("Cannot place a volume inside itself!");
    } else if (n < 1) {
      Fatal("Illegal number of replicas.", "G4PVReplica::CheckAndSetParameters()");
    } else if (width < 0) {
      Fatal("Width must be positive.", "G4PVReplica::CheckAndSetParameters()");
    } else if (axis < kXAxis || axis > kUndefined || axis == kRadial3D) {
      Fatal("Unknown axis of replication.", "G4PVReplica::CheckAndSetParameters()");
    }
  }
  [[noreturn]] void NotAlone() const {
    Fatal("Replica or parameterised volume must be the only daughter !\n     Mother logical volume: " + GetMotherLogical()->GetName() + "\n     Replicated volume: " + GetName());
  }

 private:
  [[noreturn]] static void Fatal(const G4String& text, const char* where = "G4PVReplica::G4PVReplica()") {
    G4Exception(where, "GeomVol0002", FatalException, text.c_str());
    std::exit(2);  // a handler of the program's own may come back; there is no volume to go on with
  }
  EAxis axis_;
  G4int n_, copy_ = -1;
  G4double width_, offset_;
};
