// G4GeometryManager, for programs that open the geometry before they change it. There is no voxel structure to take apart: the scene is flattened and uploaded
// before a run whenever it has changed (G4RunManager::Initialize).
#pragma once
#include "g4/G4PVPlacement.hh"
class G4GeometryManager {
 public:
  static G4GeometryManager* GetInstance() { static G4GeometryManager m; return &m; }
  static G4GeometryManager* GetInstanceIfExist() { return GetInstance(); }
  G4bool CloseGeometry(G4bool = true, G4bool = false, G4VPhysicalVolume* = nullptr) { return true; }
  void OpenGeometry(G4VPhysicalVolume* = nullptr) {}
};
