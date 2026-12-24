// Which Geant4's physics the engine is built to do: a BUILD-time choice.
//
//   G4GPU_G4_PHYSICS   1110  Geant4 11.1.1, the default: the standalone engine and every oracle file
//                      1150  Geant4 11.5.0: the hybrid's engine, a library of its own that steps beside
//                            an unmodified Geant4 11.5.0
//
// It is not a run-time value because the kernels that need it are the hadronic interaction units, which
// already take 20 to 27 GB and 45 minutes to assemble. With both forms in them they would take more.
// With 1110 the code the compiler sees is what it was before there was a choice.
//
// The number is Geant4's own G4VERSION_NUMBER with the patch dropped to 0 (1110 for 11.1.1, whose number
// is 1111). A build for anything else is refused here, by name. A program that joins the engine to a
// running Geant4 must compare `g4_physics()` with that Geant4 and refuse a mismatch.
//
// Every place where the two differ is under `#if G4GPU_G4_PHYSICS`, and docs/G4_1150_DIFF.md lists the
// differences that are NOT yet in the 1150 form.
#ifndef G4GPU_CORE_G4_PHYSICS_HH
#define G4GPU_CORE_G4_PHYSICS_HH

#ifndef G4GPU_G4_PHYSICS
#define G4GPU_G4_PHYSICS 1110
#endif

#if G4GPU_G4_PHYSICS != 1110 && G4GPU_G4_PHYSICS != 1150
#error "G4GPU_G4_PHYSICS must be 1110 (Geant4 11.1.1) or 1150 (Geant4 11.5.0)"
#endif

namespace g4gpu {
/// The version this library was built for.
constexpr int g4_physics() { return G4GPU_G4_PHYSICS; }
}  // namespace g4gpu

#endif
