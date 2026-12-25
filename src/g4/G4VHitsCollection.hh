// G4VHitsCollection and G4HitsCollection: the bases of G4THitsMap. A collection of hits of the program's own (G4THitsCollection, G4VHit) there is not.
#pragma once
#include <cstddef>
#include "g4/G4Types.hh"

class G4VHit;

class G4VHitsCollection {
 public:
  G4VHitsCollection() = default;
  G4VHitsCollection(const G4String& detector, const G4String& collection) : collectionName(collection), SDname(detector) {}
  virtual ~G4VHitsCollection() = default;
  G4bool operator==(const G4VHitsCollection& o) const { return collectionName == o.collectionName && SDname == o.SDname; }

  virtual void DrawAllHits() {}
  virtual void PrintAllHits() {}
  virtual G4VHit* GetHit(std::size_t) const { return nullptr; }
  virtual std::size_t GetSize() const { return 0; }

  const G4String& GetName() const { return collectionName; }
  const G4String& GetSDname() const { return SDname; }
  void SetColID(G4int i) { colID = i; }
  G4int GetColID() const { return colID; }

 protected:
  G4String collectionName = "Unknown", SDname = "Unknown";
  G4int colID = -1;
};

class G4HitsCollection : public G4VHitsCollection {
 public:
  using G4VHitsCollection::G4VHitsCollection;

 protected:
  void* theCollection = nullptr;
};
