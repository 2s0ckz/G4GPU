// G4LogicalVolume and G4VisAttributes.
//
// A logical volume is a solid plus a material plus how it should look. It is defined once and
// may be placed any number of times, exactly as in Geant4 - the placements live in
// G4PVPlacement.hh.
#pragma once
#include <algorithm>
#include <vector>
#include "g4/G4Material.hh"
#include "g4/G4Refusal.hh"
#include "g4/G4Exception.hh"
#include "g4/G4VPhysicalVolume.hh"
#include "g4/G4VSolid.hh"

class G4FieldManager;
class G4UserLimits;
class G4VSensitiveDetector;

/// RGBA in 0..1, with Geant4's named constructors.
class G4Colour {
 public:
  G4Colour(G4double r = 1, G4double g = 1, G4double b = 1, G4double a = 1)
      : r_(r), g_(g), b_(b), a_(a) {}
  G4double GetRed() const { return r_; }
  G4double GetGreen() const { return g_; }
  G4double GetBlue() const { return b_; }
  G4double GetAlpha() const { return a_; }

  static G4Colour White() { return {1, 1, 1}; }
  static G4Colour Gray() { return {0.5, 0.5, 0.5}; }
  static G4Colour Grey() { return {0.5, 0.5, 0.5}; }
  static G4Colour Black() { return {0, 0, 0}; }
  static G4Colour Brown() { return {0.7, 0.4, 0.1}; }
  static G4Colour Red() { return {1, 0, 0}; }
  static G4Colour Green() { return {0, 1, 0}; }
  static G4Colour Blue() { return {0, 0, 1}; }
  static G4Colour Cyan() { return {0, 1, 1}; }
  static G4Colour Magenta() { return {1, 0, 1}; }
  static G4Colour Yellow() { return {1, 1, 0}; }

 private:
  G4double r_, g_, b_, a_;
};

class G4VisAttributes {
 public:
  G4VisAttributes() = default;
  explicit G4VisAttributes(G4bool visible) : visible_(visible) {}
  explicit G4VisAttributes(const G4Colour& c) : colour_(c) {}
  G4VisAttributes(G4bool visible, const G4Colour& c) : visible_(visible), colour_(c) {}

  void SetVisibility(G4bool v) { visible_ = v; }
  void SetColour(const G4Colour& c) { colour_ = c; }
  void SetColor(const G4Colour& c) { colour_ = c; }
  void SetForceWireframe(G4bool v) { wireframe_ = v; }
  void SetForceSolid(G4bool v) { wireframe_ = !v; }

  G4bool IsVisible() const { return visible_; }
  const G4Colour& GetColour() const { return colour_; }
  G4bool IsForceWireframe() const { return wireframe_; }

  /// Geant4's sentinel for "not set"; a null G4VisAttributes* means the same thing.
  static const G4VisAttributes* GetInvisible() {
    static const G4VisAttributes inv(false);
    return &inv;
  }

 private:
  G4bool visible_ = true;
  G4bool wireframe_ = false;
  G4Colour colour_{0.8, 0.8, 0.8, 1.0};
};

class G4LogicalVolume {
 public:
  /// Geant4's further arguments may be null; the detector is given by SetSensitiveDetector.
  G4LogicalVolume(G4VSolid* solid, G4Material* material, const G4String& name, G4FieldManager* field = nullptr, G4VSensitiveDetector* detector = nullptr,
                  G4UserLimits* limits = nullptr, G4bool optimise = true)
      : solid_(solid), material_(material), name_(name) {
    (void)optimise;  // of the search for a volume, not of what is found
    if (field != nullptr) { g4gpu::g4::Refuse("a field manager for a logical volume", "There is no field on the card."); }
    if (detector != nullptr) { g4gpu::g4::Refuse("a sensitive detector as an argument of G4LogicalVolume", "Give it to SetSensitiveDetector in ConstructSDandField."); }
    if (limits != nullptr) { g4gpu::g4::Refuse("G4UserLimits", "The card has no limits for a single volume."); }
    Registry().push_back(this);
  }

  G4VSolid* GetSolid() const { return solid_; }
  void SetSolid(G4VSolid* s) { solid_ = s; }
  G4Material* GetMaterial() const { return material_; }
  void SetMaterial(G4Material* m) { material_ = m; }
  const G4String& GetName() const { return name_; }
  void SetName(const G4String& name) { name_ = name; }

  void SetVisAttributes(const G4VisAttributes* v) { vis_ = v; }
  void SetVisAttributes(const G4VisAttributes& v) { vis_ = &v; }
  const G4VisAttributes* GetVisAttributes() const { return vis_; }

  /// Marks this volume as a scorer target. The dose reported at end of run is summed over
  /// every volume so marked, which is how example B1's fScoringVolume works.
  void SetSensitive(G4bool s) { sensitive_ = s; }
  G4bool IsSensitive() const { return sensitive_; }

  G4double GetCubicVolume() const { return solid_->GetCubicVolume(); }

  /// The mass of the volume with what is placed in it, in internal units, as Geant4 works it out: each copy of each daughter takes its volume of this
  /// material away and, with @p propagate, brings its own mass. Until V1135 the daughters were left out.
  ///
  /// The daughters are the placements that name this volume as their mother. Volumes that overlap by layers alone have none; there
  /// G4RunManager::ScoredMass integrates over the region that a volume wins. @p forced is not needed: nothing is kept.
  G4double GetMass(G4bool forced = false, G4bool propagate = true, G4Material* parMaterial = nullptr) const;

  /// Called by a volume that is placed in this one.
  void AddDaughter(G4VPhysicalVolume* d) {
    if (!daughters_.empty() && daughters_.front()->IsReplicated()) {
      G4Exception("G4LogicalVolume::AddDaughter()", "GeomMgt0002", FatalException,
                  ("ERROR - Attempt to place a volume in a mother volume\n        already containing a replicated volume.\n        A volume can either contain several placements\n"
                   "        or a unique replica or parameterised volume !\n           Mother logical volume: " + name_ + "\n           Placing volume: " + d->GetName() +
                   "\nReplica or parameterised volume must be the only daughter!").c_str());
    }
    daughters_.push_back(d);
  }
  std::size_t GetNoDaughters() const { return daughters_.size(); }
  G4VPhysicalVolume* GetDaughter(std::size_t i) const { return daughters_[i]; }
  G4bool IsDaughter(const G4VPhysicalVolume* p) const { return std::find(daughters_.begin(), daughters_.end(), p) != daughters_.end(); }
  G4bool IsAncestor(const G4VPhysicalVolume* p) const {
    return IsDaughter(p) || std::any_of(daughters_.begin(), daughters_.end(), [p](const G4VPhysicalVolume* d) { return d->GetLogicalVolume()->IsAncestor(p); });
  }

  static std::vector<G4LogicalVolume*>& Registry() {
    static std::vector<G4LogicalVolume*> r;
    return r;
  }

 private:
  G4VSolid* solid_;
  G4Material* material_;
  G4String name_;
  const G4VisAttributes* vis_ = nullptr;
  std::vector<G4VPhysicalVolume*> daughters_;
  G4bool sensitive_ = false;
};

#include "g4/G4VolumeCopies.hh"  // GetMass, which goes through the copies of the daughters
