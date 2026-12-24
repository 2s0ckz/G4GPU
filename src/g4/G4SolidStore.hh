// G4SolidStore, for the Clean() that a Construct() begins with when it builds the detector anew. A solid is reached through its logical volume here and there is no
// list of them, so there is nothing to empty.
#pragma once
class G4SolidStore {
 public:
  static G4SolidStore* GetInstance() { static G4SolidStore s; return &s; }
  static void Clean() {}
};
