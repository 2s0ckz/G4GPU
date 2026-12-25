// G4PVPlacement: one placement of a logical volume.
//
// Geant4's constructor signature is kept exactly, mother logical volume and all. The mother is
// not decoration and it is not a layer under another name: it *derives* the layer, as
// mother.layer + 1, and the placement's transform composes with the mother's. An existing
// DetectorConstruction therefore compiles and produces the scene it always did, expressed in
// the layer model - see docs/ROADMAP.md and src/geometry/navigator.cuh.
//
// One extra constructor takes an explicit layer instead of a mother, for what the hierarchy
// cannot express: volumes that overlap on purpose, or a solid straddling what would have been
// a mother boundary. That is the only thing new here.
//
// The rotation argument follows Geant4's convention, which is the inverse of the intuitive
// one: the matrix is the mother-to-daughter map, so `rot->rotateY(35*deg)` tilts the *frame*
// by +35 degrees and therefore the object by -35. This is preserved deliberately; "fixing" it
// would make existing detector code place things differently here than in Geant4.
#pragma once
#include "g4/G4Exception.hh"
#include "g4/G4LogicalVolume.hh"
#include "g4/G4Transform3D.hh"
#include "g4/G4VPhysicalVolume.hh"

/// Layer assigned when a placement names no mother: the world.
inline constexpr G4int kWorldLayer = 0;

class G4PVPlacement : public G4VPhysicalVolume {
 public:
  /// Geant4's principal constructor, and the one with the transformation of the object instead of the matrix of its frame.
  G4PVPlacement(G4RotationMatrix* pRot, const G4ThreeVector& tlate, G4LogicalVolume* pLogical, const G4String& pName, G4LogicalVolume* pMotherLogical, G4bool pMany,
                G4int pCopyNo, G4bool pSurfChk = false)
      : G4VPhysicalVolume(pRot, tlate, pName, pLogical, pMotherLogical), copy_no_(pCopyNo), many_(pMany) {
    (void)pSurfChk;  // asks for a look for overlaps, which changes nothing in a run
    Enter();
  }
  G4PVPlacement(const G4Transform3D& t, G4LogicalVolume* pLogical, const G4String& pName, G4LogicalVolume* pMotherLogical, G4bool pMany, G4int pCopyNo, G4bool pSurfChk = false)
      : G4PVPlacement(Frame(t), t.getTranslation(), pLogical, pName, pMotherLogical, pMany, pCopyNo, pSurfChk) {}
  /// The same two with the mother's placement; the name and the logical volume are the other way round there.
  G4PVPlacement(G4RotationMatrix* pRot, const G4ThreeVector& tlate, const G4String& pName, G4LogicalVolume* pLogical, G4VPhysicalVolume* pMother, G4bool pMany, G4int pCopyNo,
                G4bool pSurfChk = false)
      : G4PVPlacement(pRot, tlate, pLogical, pName, pMother != nullptr ? pMother->GetLogicalVolume() : nullptr, pMany, pCopyNo, pSurfChk) {}
  G4PVPlacement(const G4Transform3D& t, const G4String& pName, G4LogicalVolume* pLogical, G4VPhysicalVolume* pMother, G4bool pMany, G4int pCopyNo, G4bool pSurfChk = false)
      : G4PVPlacement(Frame(t), t.getTranslation(), pLogical, pName, pMother != nullptr ? pMother->GetLogicalVolume() : nullptr, pMany, pCopyNo, pSurfChk) {}

  /// The layer-model constructor: no mother, an explicit layer instead.
  G4PVPlacement(G4RotationMatrix* pRot, const G4ThreeVector& tlate, G4LogicalVolume* pLogical, const G4String& pName, G4int layer)
      : G4VPhysicalVolume(pRot, tlate, pName, pLogical, nullptr, layer) {}

  EVolume VolumeType() const override { return kNormal; }
  G4bool IsMany() const override { return many_; }
  G4int GetCopyNo() const override { return copy_no_; }
  void SetCopyNo(G4int n) override { copy_no_ = n; }
  G4bool IsReplicated() const override { return false; }
  G4bool IsParameterised() const override { return false; }
  G4VPVParameterisation* GetParameterisation() const override { return nullptr; }
  void GetReplicationData(EAxis&, G4int&, G4double&, G4double&, G4bool&) const override {}

 private:
  void Enter() {
    if (GetMotherLogical() == nullptr) { return; }
    if (GetLogicalVolume() == GetMotherLogical()) { G4Exception("G4PVPlacement::G4PVPlacement()", "GeomVol0002", FatalException, "Cannot place a volume inside itself!"); }
    GetMotherLogical()->AddDaughter(this);
  }
  /// No matrix for the identity.
  static G4RotationMatrix* Frame(const G4Transform3D& t) {
    const G4RotationMatrix r = t.getRotation().inverse();
    return r.isIdentity() ? nullptr : new G4RotationMatrix(r);
  }
  G4int copy_no_ = 0;
  G4bool many_ = false;
};
