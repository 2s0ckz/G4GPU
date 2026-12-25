// G4HCofThisEvent: what each scorer has of one event, by the number that G4SDManager::GetCollectionID gives.
#pragma once
#include <string>
#include <vector>
#include "g4/G4Refusal.hh"
#include "g4/G4VHitsCollection.hh"

class G4HCofThisEvent {
 public:
  explicit G4HCofThisEvent(G4int cap = 0) : hc_(static_cast<std::size_t>(cap)) {}
  ~G4HCofThisEvent() { for (const One& o : hc_) { delete o.collection; } }
  // Geant4's copy writes through null pointers.
  G4HCofThisEvent(const G4HCofThisEvent&) = delete;
  G4HCofThisEvent& operator=(const G4HCofThisEvent&) = delete;

  /// It owns the collection from here on. One with the number of another takes its place, as in Geant4 (which leaves that one in memory).
  void AddHitsCollection(G4int id, G4VHitsCollection* c) {
    if (id < 0 || id >= static_cast<G4int>(hc_.size())) { return; }
    c->SetColID(id);
    delete hc_[static_cast<std::size_t>(id)].collection;
    hc_[static_cast<std::size_t>(id)] = {c, {}};
  }
  /// Null where nothing was stored. Geant4 reads outside its list for a number that is none, the -1 of a name that is not found for one.
  G4VHitsCollection* GetHC(G4int i) const {
    if (i < 0 || i >= static_cast<G4int>(hc_.size())) {
      g4gpu::g4::Refuse(("G4HCofThisEvent::GetHC(" + std::to_string(i) + ")").c_str(), "There is no such collection. G4SDManager::GetCollectionID(\"detector/scorer\") gives the number, and -1 for a name that it does not know.");
    }
    const One& o = hc_[static_cast<std::size_t>(i)];
    if (!o.why_not.empty()) { g4gpu::g4::Refuse(o.why_not.c_str(), "The other collections of the event are there."); }
    return o.collection;
  }
  G4int GetNumberOfCollections() const {
    G4int n = 0;
    for (const One& o : hc_) { n += o.collection != nullptr || !o.why_not.empty(); }
    return n;
  }
  std::size_t GetCapacity() const { return hc_.size(); }

  /// Of the port: the program ends with this if it asks for the collection.
  void NotThisOne(G4int id, const std::string& why) {
    if (id >= 0 && id < static_cast<G4int>(hc_.size())) { delete hc_[static_cast<std::size_t>(id)].collection; hc_[static_cast<std::size_t>(id)] = {nullptr, why}; }
  }

 private:
  struct One { G4VHitsCollection* collection = nullptr; std::string why_not; };
  std::vector<One> hc_;
};

namespace g4gpu::g4 {
/// Who makes the collections of the event at hand, when they are asked for: the run manager.
struct EventCollections {
  virtual ~EventCollections() = default;
  virtual G4HCofThisEvent* Get() = 0;
};

/// Whether some source file of the program includes G4THitsMap.hh, without which a collection cannot be read. A program that does gets a row on the card for each copy of a
/// scored volume, and that has to be known when the scene is made: the program asks for its first map only at the end of the first event.
inline G4bool& MapsAreRead() { static G4bool read = false; return read; }
}  // namespace g4gpu::g4
