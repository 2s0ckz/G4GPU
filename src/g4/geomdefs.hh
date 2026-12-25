// The names of geomdefs.hh of 11.1.1: axes, kinds of volumes, inside and outside.
#pragma once
#include "g4/G4Types.hh"

inline constexpr G4double kInfinity = 9.0E99;

enum EAxis { kXAxis, kYAxis, kZAxis, kRho, kRadial3D, kPhi, kUndefined };
enum EInside { kOutside, kSurface, kInside };
enum EVolume { kNormal, kReplica, kParameterised, kExternal };
