// G4LogicalVolume and G4VisAttributes.
//
// A logical volume is a solid plus a material plus how it should look. It is defined once and
// may be placed any number of times, exactly as in Geant4 - the placements live in
// G4PVPlacement.hh.
#pragma once
#include <algorithm>
#include <cctype>
#include <memory>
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
  void SetRed(G4double r) { r_ = r; }
  void SetGreen(G4double g) { g_ = g; }
  void SetBlue(G4double b) { b_ = b; }
  void SetAlpha(G4double a) { a_ = a; }
  G4bool operator==(const G4Colour& c) const { return r_ == c.r_ && g_ == c.g_ && b_ == c.b_ && a_ == c.a_; }
  G4bool operator!=(const G4Colour& c) const { return !(*this == c); }

  static G4Colour White() { return {1, 1, 1}; }
  static G4Colour Gray() { return {0.5, 0.5, 0.5}; }
  static G4Colour Grey() { return {0.5, 0.5, 0.5}; }
  static G4Colour Black() { return {0, 0, 0}; }
  static G4Colour Brown() { return {0.45, 0.25, 0}; }
  static G4Colour Red() { return {1, 0, 0}; }
  static G4Colour Green() { return {0, 1, 0}; }
  static G4Colour Blue() { return {0, 0, 1}; }
  static G4Colour Cyan() { return {0, 1, 1}; }
  static G4Colour Magenta() { return {1, 0, 1}; }
  static G4Colour Yellow() { return {1, 1, 0}; }
  /// A colour by its name in capitals or not; @p result stays as it is if there is none.
  static G4bool GetColour(const G4String& key, G4Colour& result) {
    struct Of { const char* name; G4Colour colour; };
    const Of all[] = {{"white", White()}, {"gray", Gray()}, {"grey", Grey()}, {"black", Black()}, {"brown", Brown()}, {"red", Red()},
                      {"green", Green()}, {"blue", Blue()}, {"cyan", Cyan()}, {"magenta", Magenta()}, {"yellow", Yellow()}};
    G4String low = key;
    std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    for (const Of& o : all) { if (low == o.name) { result = o.colour; return true; } }
    return false;
  }

 private:
  G4double r_, g_, b_, a_;
};
using G4Color = G4Colour;

/// The viewer shows visibility, colour, opacity and wire frames. The others are kept for the program and change no picture.
class G4VisAttributes {
 public:
  enum LineStyle { unbroken, dashed, dotted };
  enum ForcedDrawingStyle { wireframe, solid, cloud };

  G4VisAttributes() = default;
  G4VisAttributes(G4bool visible) : visible_(visible) {}
  G4VisAttributes(const G4Colour& c) : colour_(c) {}
  G4VisAttributes(G4bool visible, const G4Colour& c) : visible_(visible), colour_(c) {}

  void SetVisibility(G4bool v = true) { visible_ = v; }
  void SetDaughtersInvisible(G4bool v = true) { daughters_invisible_ = v; }
  void SetColour(const G4Colour& c) { colour_ = c; }
  void SetColor(const G4Colour& c) { colour_ = c; }
  void SetColour(G4double r, G4double g, G4double b, G4double a = 1) { colour_ = G4Colour(r, g, b, a); }
  void SetColor(G4double r, G4double g, G4double b, G4double a = 1) { colour_ = G4Colour(r, g, b, a); }
  void SetLineStyle(LineStyle s) { line_ = s; }
  void SetLineWidth(G4double w) { width_ = w; }
  void SetForceWireframe(G4bool v = true) { Force(v, wireframe); }
  void SetForceSolid(G4bool v = true) { Force(v, solid); }
  void SetForceCloud(G4bool v = true) { Force(v, cloud); }
  void SetForceAuxEdgeVisible(G4bool v = true) { edges_ = v; }
  void SetForceLineSegmentsPerCircle(G4int n) { segments_ = n > 0 ? std::max(n, 3) : n; }

  G4bool IsVisible() const { return visible_; }
  G4bool IsDaughtersInvisible() const { return daughters_invisible_; }
  const G4Colour& GetColour() const { return colour_; }
  const G4Colour& GetColor() const { return colour_; }
  LineStyle GetLineStyle() const { return line_; }
  G4double GetLineWidth() const { return width_; }
  G4bool IsForceDrawingStyle() const { return forced_; }
  ForcedDrawingStyle GetForcedDrawingStyle() const { return forced_ ? style_ : wireframe; }
  G4bool IsForcedAuxEdgeVisible() const { return edges_; }
  G4int GetForcedLineSegmentsPerCircle() const { return segments_; }
  G4bool IsForceWireframe() const { return forced_ && style_ == wireframe; }

  static const G4VisAttributes& GetInvisible() {
    static const G4VisAttributes inv(false);
    return inv;
  }

 private:
  void Force(G4bool on, ForcedDrawingStyle s) { forced_ = on; style_ = s; }  // off takes back whatever was forced, as there

  G4bool visible_ = true, daughters_invisible_ = false, forced_ = false, edges_ = false;
  ForcedDrawingStyle style_ = wireframe;
  LineStyle line_ = unbroken;
  G4double width_ = 1;
  G4int segments_ = 0;
  G4Colour colour_;
};

class G4LogicalVolume {
 public:
  /// Geant4's further arguments. What the card has not is refused.
  G4LogicalVolume(G4VSolid* solid, G4Material* material, const G4String& name, G4FieldManager* field = nullptr, G4VSensitiveDetector* detector = nullptr,
                  G4UserLimits* limits = nullptr, G4bool optimise = true)
      : solid_(solid), material_(material), name_(name), optimise_(optimise) {
    if (field != nullptr) { g4gpu::g4::Refuse("a field manager for a logical volume", "There is no field on the card."); }
    if (detector != nullptr) { SetSensitiveDetector(detector); }
    if (limits != nullptr) { g4gpu::g4::Refuse("G4UserLimits", "The card has no limits for a single volume."); }
    Registry().push_back(this);
  }

  G4VSolid* GetSolid() const { return solid_; }
  void SetSolid(G4VSolid* s) { solid_ = s; }
  G4Material* GetMaterial() const { return material_; }
  void SetMaterial(G4Material* m) { material_ = m; }
  const G4String& GetName() const { return name_; }
  void SetName(const G4String& name) { name_ = name; }

  /// A pointer stays the program's and may change until the run; a reference is copied, because it is mostly a temporary: SetVisAttributes(G4VisAttributes(false)).
  void SetVisAttributes(const G4VisAttributes* v) { vis_ = std::shared_ptr<const G4VisAttributes>(v, [](const G4VisAttributes*) {}); }
  void SetVisAttributes(const G4VisAttributes& v) { vis_ = std::make_shared<const G4VisAttributes>(v); }
  const G4VisAttributes* GetVisAttributes() const { return vis_.get(); }

  /// The detector of this volume, in the place of the one it had; null: none. G4VUserDetectorConstruction::SetSensitiveDetector adds one instead. As in Geant4.
  void SetSensitiveDetector(G4VSensitiveDetector* sd);
  G4VSensitiveDetector* GetSensitiveDetector() const;

  /// Of the search for a volume, not of what is found: there is nothing it would change here.
  void SetOptimisation(G4bool optimise) { optimise_ = optimise; }
  G4bool IsToOptimise() const { return optimise_; }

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
  std::shared_ptr<const G4VisAttributes> vis_;
  std::vector<G4VPhysicalVolume*> daughters_;
  G4bool sensitive_ = false, optimise_ = true;
};

#include "g4/G4VolumeCopies.hh"  // GetMass, which goes through the copies of the daughters
#include "g4/G4SDManager.hh"  // SetSensitiveDetector
