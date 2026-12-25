// G4Threading, G4Mutex. The program runs in one thread, and the answers are those of Geant4 with its serial run manager: the master, number -1.
#pragma once
#include <mutex>
#include <thread>

#include "g4/G4Types.hh"
#include "g4/tls.hh"

using G4Mutex = std::mutex;
using G4RecursiveMutex = std::recursive_mutex;
#define G4MUTEX_INITIALIZER {}
#define G4MUTEXINIT(mutex) ;
#define G4MUTEXDESTROY(mutex) ;
#define G4MUTEXLOCK(mutex) (mutex)->lock()
#define G4MUTEXUNLOCK(mutex) (mutex)->unlock()

namespace G4Threading {
enum { SEQUENTIAL_ID = -2, MASTER_ID = -1, WORKER_ID = 0, GENERICTHREAD_ID = -1000 };
inline G4int G4GetNumberOfCores() { return static_cast<G4int>(std::thread::hardware_concurrency()); }
inline G4int G4GetThreadId() { return MASTER_ID; }
inline G4bool IsWorkerThread() { return false; }
inline G4bool IsMasterThread() { return true; }
inline G4bool IsMultithreadedApplication() { return false; }
inline G4int GetNumberOfRunningWorkerThreads() { return 0; }
}  // namespace G4Threading
