// Randomize.hh: the host random number generator, and what it does and does not reach.
//
// Geant4 examples include this for G4UniformRand() in a PrimaryGeneratorAction, and some set a
// different engine or a seed in main(). Both work, and both matter. (The engines of Geant4's names
// are one generator here, a Mersenne twister: another engine is another object, not other numbers.)
//
// **This engine generates the primaries.** GeneratePrimaries runs on the host, once per event,
// and every random number it draws - a beam spot, a Gaussian, a source chosen by weight - comes
// from here. Reseeding it changes which primaries a run fires, and therefore the run's result.
// A run is not reproducible from G4RunManager::SetRandomSeed alone.
//
// **It does not generate the shower.** Once a primary is on the device, every random number the
// transport consumes is drawn by a counter-based Philox generator keyed on the track's own
// (rng_key, step) - see src/core/rng.cuh - which is what makes the transport of a given set of
// primaries bit-reproducible regardless of batch size or thread count. The generator's own key
// is G4RunManager::SetRandomSeed's.
//
// So a fully reproducible run needs both: this engine seeded for the primaries, and the run's
// seed for the showers. /random/setSeeds sets both from its numbers - see G4UImanager, including
// what it cannot do.
//
// **Both streams carry on across runs within a process**, which is why two successive
// /run/beamOn calls give different answers and a freshly started program replays them. This
// engine does it by being a static constructed once per process; the device does it through
// G4RunManager::stream_pos_, a position in the seed's stream that advances by one per primary.
//
// The second half was missing for a while and the first half hid it. Every track's shower was
// keyed on (seed, index-within-run), so a second run fired different primaries into IDENTICAL
// showers - two runs that differed, were not independent, and whose difference came entirely
// from the beam spot. A generator drawing no random numbers repeated its run bit for bit. B1
// has a random beam spot, so nothing in the suite could see it. See docs/RISK.md V12.
//
// The viewer's "accumulate across runs" is the feature that depends on this, and it is where an
// earlier version of the same mistake was found: when the primaries came from a device stream
// keyed only on the run's seed, two runs of the same size were *identical*, and accumulating
// them multiplied one run's result instead of reducing its variance.
#pragma once
#include <cstdio>
#include <random>
#include "g4/G4Types.hh"

namespace CLHEP {

class HepRandomEngine {
 public:
  virtual ~HepRandomEngine() = default;
  virtual G4double flat() = 0;
  virtual const char* name() const = 0;
  virtual void setSeed(long s, int = 0) = 0;
  /// CLHEP's list of seeds, which ends at a zero.
  virtual void setSeeds(const long* seeds, int = -1) = 0;
};

/// The default: a 64-bit Mersenne twister. Host side only.
class MixMaxRng : public HepRandomEngine {
 public:
  G4double flat() override { return dist_(gen_); }
  const char* name() const override { return "MixMaxRng"; }
  void setSeed(long s, int = 0) override { gen_.seed(static_cast<unsigned long long>(s)); }
  void setSeeds(const long* seeds, int = -1) override { setSeeds(seeds[0], (seeds[0] != 0) ? seeds[1] : 0); }
  /// Two numbers in one 64-bit seed; with a second of 0 it is `setSeed` of the first.
  void setSeeds(long long s1, long long s2) {
    gen_.seed(s2 == 0 ? static_cast<unsigned long long>(s1)
                      : (static_cast<unsigned long long>(static_cast<unsigned int>(s2)) << 32)
                            | static_cast<unsigned int>(s1));
  }

 private:
  std::mt19937_64 gen_{5489ULL};
  std::uniform_real_distribution<G4double> dist_{0.0, 1.0};
};

class MTwistEngine : public MixMaxRng {
 public:
  const char* name() const override { return "MTwistEngine"; }
};
class RanecuEngine : public MixMaxRng {
 public:
  const char* name() const override { return "RanecuEngine"; }
};

class HepRandom {
 public:
  static HepRandomEngine* getTheEngine() { return Current(); }

  static void setTheEngine(HepRandomEngine* e) {
    Current() = (e != nullptr) ? e : &Default();
    std::printf(
        "note: G4Random::setTheEngine(%s) applies to host-side code only. The transport\n"
        "      draws from a device Philox stream keyed on each track; see g4/Randomize.hh.\n",
        Current()->name());
  }

  /// The seed goes to the engine in use. It went to the default one until V1133: a program that set an engine and then a seed, as
  /// Geant4's examples do, seeded an engine that nobody asked, and fired the same primaries in every job.
  static void setTheSeed(long s, int lux = 0) { Current()->setSeed(s, lux); }

  /// CLHEP's `setTheSeeds(const long*, int)`, whose list ends at a zero. The first two count.
  static void setTheSeeds(const long* seeds, int aux = -1) { Current()->setSeeds(seeds, aux); }
  /// The run manager's: two numbers, either of which may be zero.
  static void setBothSeeds(long long s1, long long s2) {
    if (auto* ours = dynamic_cast<MixMaxRng*>(Current())) {
      ours->setSeeds(s1, s2);
    } else {
      const long list[3] = {static_cast<long>(s1), static_cast<long>(s2), 0};
      Current()->setSeeds(list);
    }
  }

  static G4double flat() { return Current()->flat(); }

 private:
  static MixMaxRng& Default() {
    static MixMaxRng e;
    return e;
  }
  static HepRandomEngine*& Current() {
    static HepRandomEngine* c = &Default();
    return c;
  }
};

}  // namespace CLHEP

using G4Random = CLHEP::HepRandom;

inline G4double G4UniformRand() { return CLHEP::HepRandom::flat(); }
