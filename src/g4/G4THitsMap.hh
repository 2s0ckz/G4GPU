// G4THitsMap: numbers of the program by a key. A scorer's map of one event (G4Event::GetHCofThisEvent) has the copy number as the key.
#pragma once
#include "g4/G4VTHitsMap.hh"

namespace g4gpu::g4 {
/// One in each file and not one of all: that one is certainly made before main().
static const G4bool kThisFileReadsMaps = (MapsAreRead() = true);
}  // namespace g4gpu::g4
