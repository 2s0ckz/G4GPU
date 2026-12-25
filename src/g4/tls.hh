// One thread on the host here, so what Geant4 keeps for each thread is kept once.
#pragma once
#define G4ThreadLocal thread_local
#define G4ThreadLocalStatic static thread_local
