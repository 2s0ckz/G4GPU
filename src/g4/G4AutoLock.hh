// G4AutoLock: a lock that is held as long as the object lives.
#pragma once
#include "g4/G4Threading.hh"

template <typename M>
class G4TemplateAutoLock : public std::unique_lock<M> {
 public:
  using std::unique_lock<M>::unique_lock;
  explicit G4TemplateAutoLock(M* mutex) : std::unique_lock<M>(*mutex) {}  // Geant4's examples give the address
};
using G4AutoLock = G4TemplateAutoLock<G4Mutex>;
using G4RecursiveAutoLock = G4TemplateAutoLock<G4RecursiveMutex>;
