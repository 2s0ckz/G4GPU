// What a program's own Draw functions ask for. Geant4 gives null while no vis manager is there, and its programs look at that before they draw. Here it is
// always null: trajectories and the geometry are drawn by the viewer after a run (/vis commands), and nothing that a program would draw itself.
#pragma once
#include "g4/G4Types.hh"

class G4VVisManager {
 public:
  static G4VVisManager* GetConcreteInstance() { return nullptr; }
  /// Never called. They are there for what stands behind the question.
  template <typename... Any> void Draw(const Any&...) {}
  template <typename... Any> void Draw2D(const Any&...) {}
  template <typename... Any> void BeginDraw(const Any&...) {}
  template <typename... Any> void BeginDraw2D(const Any&...) {}
  void EndDraw() {}
  void EndDraw2D() {}
};
