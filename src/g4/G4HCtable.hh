// G4HCtable: the names of the scorers' collections, in the order in which G4SDManager heard of them. The place in the list is the collection's number.
#pragma once
#include <string>
#include <vector>
#include "g4/G4Types.hh"
#include "g4/G4ios.hh"

class G4VSensitiveDetector;

class G4HCtable {
 public:
  /// How many there are now, or -1 if the name is there already.
  G4int Registor(const G4String& detector, const G4String& collection) {
    for (const auto& n : names_) { if (n.first == detector && n.second == collection) { return -1; } }
    names_.push_back({detector, collection});
    return entries();
  }
  /// "detector/collection", or the collection alone. -1 if there is none, -2 if there are several.
  G4int GetCollectionID(const G4String& name) const {
    const G4bool alone = name.find("/") == std::string::npos;
    G4int found = -1;
    for (G4int i = 0; i < entries(); ++i) {
      const auto& n = names_[static_cast<std::size_t>(i)];
      if ((alone ? n.second : n.first + "/" + n.second) != name) { continue; }
      if (found >= 0) { return -2; }
      found = i;
    }
    return found;
  }
  G4int GetCollectionID(G4VSensitiveDetector* sd) const;
  G4int entries() const { return static_cast<G4int>(names_.size()); }
  G4String GetSDname(G4int i) const { return i < 0 || i >= entries() ? G4String("***Not Defined***") : names_[static_cast<std::size_t>(i)].first; }
  G4String GetHCname(G4int i) const { return i < 0 || i >= entries() ? G4String("***Not Defined***") : names_[static_cast<std::size_t>(i)].second; }

 private:
  std::vector<std::pair<G4String, G4String>> names_;
};
