// G4VPhysicalVolume: a logical volume put somewhere, one time (G4PVPlacement) or many times (G4PVReplica, G4PVParameterised).
//
// The list of all of them, Registry(), is the scene: G4Flatten.hh makes the card's volumes from it, one for each copy.
#pragma once
#include <vector>
#include "g4/G4ThreeVector.hh"
#include "g4/G4Types.hh"
#include "g4/geomdefs.hh"

class G4LogicalVolume;
class G4VPVParameterisation;

class G4VPhysicalVolume {
 public:
  virtual ~G4VPhysicalVolume() = default;
  G4VPhysicalVolume(const G4VPhysicalVolume&) = delete;
  G4VPhysicalVolume& operator=(const G4VPhysicalVolume&) = delete;
  G4bool operator==(const G4VPhysicalVolume& p) const { return this == &p; }

  G4LogicalVolume* GetLogicalVolume() const { return logical_; }
  void SetLogicalVolume(G4LogicalVolume* lv) { logical_ = lv; }
  G4LogicalVolume* GetMotherLogical() const { return mother_; }
  void SetMotherLogical(G4LogicalVolume* lv) { mother_ = lv; }
  const G4String& GetName() const { return name_; }
  void SetName(const G4String& name) { name_ = name; }

  const G4ThreeVector& GetTranslation() const { return translation_; }
  void SetTranslation(const G4ThreeVector& v) { translation_ = v; }
  /// The program's own matrix and no copy, as in Geant4: turned by a command between two runs, it turns the volume. Copied until V1206.
  G4RotationMatrix* GetRotation() { return rot_; }
  const G4RotationMatrix* GetRotation() const { return rot_; }
  void SetRotation(G4RotationMatrix* r) { rot_ = r; }
  G4ThreeVector GetObjectTranslation() const { return translation_; }
  G4RotationMatrix GetObjectRotationValue() const { return rot_ != nullptr ? rot_->inverse() : G4RotationMatrix(); }
  G4RotationMatrix* GetObjectRotation() const { static G4RotationMatrix r; r = GetObjectRotationValue(); return &r; }
  G4ThreeVector GetFrameTranslation() const { return -translation_; }
  const G4RotationMatrix* GetFrameRotation() const { return rot_; }

  virtual G4int GetMultiplicity() const { return 1; }
  virtual EVolume VolumeType() const = 0;
  virtual G4bool IsMany() const = 0;
  virtual G4int GetCopyNo() const = 0;
  virtual void SetCopyNo(G4int n) = 0;
  virtual G4bool IsReplicated() const = 0;
  virtual G4bool IsParameterised() const = 0;
  virtual G4VPVParameterisation* GetParameterisation() const = 0;
  virtual void GetReplicationData(EAxis& axis, G4int& n, G4double& width, G4double& offset, G4bool& consuming) const = 0;

  /// -1 is "from the mother". See G4PVPlacement.hh.
  G4int ExplicitLayer() const { return explicit_layer_; }
  /// Anchors this placement to another, so that moving or rotating the anchor carries this
  /// one with it. Purely an authoring relationship: the scene is flattened to absolute world
  /// transforms before upload, so the navigator never sees an anchor.
  void AnchorTo(G4VPhysicalVolume* anchor) { anchor_ = anchor; }
  G4VPhysicalVolume* GetAnchor() const { return anchor_; }

  static std::vector<G4VPhysicalVolume*>& Registry() {
    static std::vector<G4VPhysicalVolume*> r;
    return r;
  }
  /// Index in the flattened device volume table, filled in by the flattener; of several copies the last one's. -1 until then.
  G4int device_index = -1;

 protected:
  G4VPhysicalVolume(G4RotationMatrix* rot, const G4ThreeVector& tlate, const G4String& name, G4LogicalVolume* logical, G4LogicalVolume* mother, G4int layer = -1)
      : logical_(logical), mother_(mother), name_(name), translation_(tlate), rot_(rot), explicit_layer_(layer) {
    Registry().push_back(this);
  }

 private:
  G4LogicalVolume* logical_;
  G4LogicalVolume* mother_;
  G4String name_;
  G4ThreeVector translation_;
  G4RotationMatrix* rot_;
  G4int explicit_layer_;
  G4VPhysicalVolume* anchor_ = nullptr;
};
