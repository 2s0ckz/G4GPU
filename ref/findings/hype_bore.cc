// G4Hype::DistanceToIn(p, v) misses the inner wall for a ray in the bore.
//
// SOURCE: G4Hype.cc:583 in 11.1.1, :673 in 11.4.2. 11.5.0 has the inner angle there and passes.
// "Check normal" of the hit on the INNER surface:
// `if (xi*v.x() + yi*v.y() - zi*tanOuterStereo2*vz < 0) { continue; }`. The normal there is the inner
// surface's, whose stereo angle is another one. A ray that goes outwards along the axis has the wrong sign
// with the steeper outer angle, the hit is thrown away, and the track passes through the solid's wall.
//
// CORRECTION: tanInnerStereo2, as in 11.5.0.
//
// Rays from points in the bore. The truth is the quadratic of the inner surface; only hits well inside the
// length of the tube are asked for.
#include <cmath>
#include <cstdio>
#include <random>

#include "G4Hype.hh"
#include "G4SystemOfUnits.hh"
#include "G4Version.hh"

int main() {
  std::printf("Geant4 %s\n", G4Version.c_str());
  std::mt19937_64 g(1);
  std::uniform_real_distribution<double> u(-1, 1);
  const double r = 10, half = 40;
  long total = 0;
  for (const double outer : {5., 7., 10., 20.}) {  // degrees; the inner one has 5
    const G4Hype s("hype", r, 50, 5 * deg, outer * deg, half);
    const double t2 = std::tan(5 * deg) * std::tan(5 * deg);
    long hits = 0, missed = 0;
    while (hits < 1000000) {
      const G4ThreeVector p(9 * u(g), 9 * u(g), 39 * u(g));
      if (p.x() * p.x() + p.y() * p.y() > 80) { continue; }
      const double c = u(g), f = CLHEP::pi * u(g), q = std::sqrt(1 - c * c);
      const G4ThreeVector v(q * std::cos(f), q * std::sin(f), c);
      const double A = q * q - c * c * t2, B = p.x() * v.x() + p.y() * v.y() - p.z() * c * t2, C = p.x() * p.x() + p.y() * p.y() - r * r - p.z() * p.z() * t2;
      if (A <= 0) { continue; }
      const double way = (-B + std::sqrt(B * B - A * C)) / A;
      if (std::fabs(p.z() + way * c) > half - 0.1) { continue; }
      ++hits;
      if (s.DistanceToIn(p, v) > way + 1e-6 && missed++ == 0) {
        std::printf("  the wall is %.6g mm away, Geant4 says %.6g: p %.17g %.17g %.17g  v %.17g %.17g %.17g\n", way, s.DistanceToIn(p, v), p.x(), p.y(), p.z(), v.x(), v.y(), v.z());
      }
    }
    std::printf("  outer stereo angle %g degrees, inner 5: %ld of %ld rays miss the wall\n", outer, missed, hits);
    total += missed;
  }
  return total > 0 ? 1 : 0;
}
