// A direction uniform over the sphere, or over the cone whose cosine is given, with Geant4's draws.
#pragma once
#include <cmath>
#include "g4/G4PhysicalConstants.hh"
#include "g4/G4ThreeVector.hh"
#include "g4/Randomize.hh"

inline G4ThreeVector G4RandomDirection() {
  G4double u, v, b;
  do {
    u = 2. * G4UniformRand() - 1.;
    v = 2. * G4UniformRand() - 1.;
    b = u * u + v * v;
  } while (b > 1.);
  const G4double a = 2. * std::sqrt(1. - b);
  return G4ThreeVector(a * u, a * v, 2. * b - 1.);
}

inline G4ThreeVector G4RandomDirection(G4double cos_theta) {
  const G4double z = (1. - cos_theta) * G4UniformRand() + cos_theta;
  const G4double rho = std::sqrt((1. + z) * (1. - z));
  const G4double phi = twopi * G4UniformRand();
  return G4ThreeVector(rho * std::cos(phi), rho * std::sin(phi), z);
}
