// The primitive scorers live in G4SDManager.hh.
//
// TWO UNITS. `total` and `total_sq` of a scorer are this port's own members, after a run, in Gy as plain numbers. The maps of an event are Geant4's and hold its inner unit, where 1 Gy is
// 1e-12: print *value / gray, or / scorer->GetUnitValue(), as there. (The sentence stands here because every unit of the engine reads G4SDManager.hh.)
#pragma once
#include "g4/G4SDManager.hh"
