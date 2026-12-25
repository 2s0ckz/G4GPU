// G4Event.
#pragma once
#include "g4/G4HCofThisEvent.hh"
#include "g4/G4PrimaryVertex.hh"
#include "g4/G4Refusal.hh"

/// One event, with the vertices that G4VUserPrimaryGeneratorAction::GeneratePrimaries makes for it. The run manager collects them and hands them to the card.
///
/// One object serves all events of a run: Reset() is called between them.
class G4Event {
 public:
  explicit G4Event(G4int id = 0) : id_(id) {}
  G4int GetEventID() const { return id_; }
  void SetEventID(G4int id) { id_ = id; }
  /// Never: one that would be, by AbortEvent or an exception, ends the program.
  G4bool IsAborted() const { return false; }

  /// The event owns the vertex from here on, and the program may go on filling it, as in Geant4. (Until V1203 it was copied and deleted.)
  void AddPrimaryVertex(G4PrimaryVertex* v) {
    if (v != nullptr) { vertices_.Take(v); }
  }
  void AddPrimaryVertex(const G4PrimaryVertex& v) { vertices_.Next() = v; }
  /// Of the port: an empty vertex at @p position, to be filled in, from storage that is kept from event to event. The guns use it.
  G4PrimaryVertex& NewPrimaryVertex(const G4ThreeVector& position, G4double t0) {
    G4PrimaryVertex& v = vertices_.Next();
    v.ResetForReuse(position, t0);
    return v;
  }

  G4int GetNumberOfPrimaryVertex() const {
    if (id_only_) { NoVertices("G4Event::GetNumberOfPrimaryVertex"); }
    return vertices_.Size();
  }
  /// Null where there is none, as in Geant4.
  G4PrimaryVertex* GetPrimaryVertex(G4int i = 0) const {
    if (id_only_) { NoVertices("G4Event::GetPrimaryVertex"); }
    return vertices_.At(i);
  }

  /// The map of each energy and dose scorer: empty in BeginOfEventAction, full in EndOfEventAction and in G4Run::RecordEvent, gone after that. Null for the event of
  /// GeneratePrimaries, as in Geant4. The hits of a detector class of the program's own there are not; such a class is refused.
  G4HCofThisEvent* GetHCofThisEvent() const {
    if (!id_only_) { return nullptr; }
    if (collections_ == nullptr) {
      g4gpu::g4::Refuse("G4Event::GetHCofThisEvent in a program without G4THitsMap.hh", "The energy of each copy is kept only for a program that can read it: include G4THitsMap.hh in one of its files.");
    }
    return collections_->Get();
  }

  /// Empty again, with another number.
  void Reset(G4int id) {
    id_ = id;
    vertices_.Clear();
  }
  /// The event that the user's event action is given: its primaries went to the card and were not kept.
  static G4Event IdOnly(G4int id, g4gpu::g4::EventCollections* c = nullptr) { G4Event e(id); e.id_only_ = true; e.collections_ = c; return e; }

 private:
  [[noreturn]] static void NoVertices(const char* call) {
    g4gpu::g4::Refuse(call, "An event has its vertices while GeneratePrimaries makes them; the event of BeginOfEventAction and EndOfEventAction has its number only.");
  }
  G4int id_;
  G4bool id_only_ = false;
  g4gpu::g4::EventCollections* collections_ = nullptr;
  g4gpu::g4::Given<G4PrimaryVertex> vertices_;
};
