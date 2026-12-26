// Randomize.hh: the host random number generator, and what it does and does not reach.
//
// Geant4 examples include this for G4UniformRand() in a PrimaryGeneratorAction, and some set a
// different engine or a seed in main(). Both work, and both matter. (The engines of Geant4's names
// are one generator here, a Mersenne twister: another engine is another object, not other numbers.)
//
// **This engine generates the primaries.** GeneratePrimaries runs on the host, once per event,
// and every random number it draws - a beam spot, a Gaussian, a source chosen by weight - comes
// from here. Reseeding it changes which primaries a run fires, and therefore the run's result.
//
// **It does not generate the shower.** Once a primary is on the device, every random number the
// transport consumes is drawn by a counter-based Philox generator keyed on the track's own
// (rng_key, step) - see src/core/rng.cuh - which is what makes the transport of a given set of
// primaries bit-reproducible regardless of batch size or thread count. The generator's own key
// is G4RunManager::SetRandomSeed's.
//
// **One seed for both.** G4Random::setTheSeed, setTheSeeds, SetRandomSeed and /random/setSeeds
// each seed this engine and the card's generator. Until V1208 the first two reached this engine
// alone, and not even that if they stood before the run manager's constructor.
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
#include <cmath>
#include <cstdio>
#include <random>
#include "core/rand_gauss_q.cuh"
#include "g4/G4Refusal.hh"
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
  virtual void showStatus() const { std::printf("random engine %s of the host: it does not say where it stands\n", name()); }
  /// The number that the last seed was given.
  long getSeed() const { return seed_; }

  /// The card's streams get the same seeds (G4RunManager::TakeSeeds). A later stamp is a later seeding, of whichever engine; 0 is never.
  long long SecondSeed() const { return second_; }
  unsigned long long SeedStamp() const { return stamp_; }
  void NoteSeeds(long s1, long long s2) {
    static unsigned long long last = 0;
    seed_ = s1; second_ = s2; stamp_ = ++last;
  }

 protected:
  long seed_ = 0;

 private:
  long long second_ = 0;
  unsigned long long stamp_ = 0;
};

/// The default: a 64-bit Mersenne twister. Host side only.
class MixMaxRng : public HepRandomEngine {
 public:
  G4double flat() override { return OfWord(gen_()); }
  /// The number that a word of the twister stands for: u / 2^64, rounded to a double. This is what std::uniform_real_distribution of Visual Studio 2019 gives, digit
  /// for digit, at half the time (it works out a logarithm at every call). That of Visual Studio 2022 cuts the word to 53 bits instead: with it two thirds of all
  /// numbers had another last digit, so a program's primaries hung on the compiler.
  ///
  /// The interval is (0, 1], that of 11.1.1's own MixMaxRng. The 1,024 words from 2^64 - 1024 on are rounded up to 1, there as here. The word 0 gave the number 0,
  /// which Geant4 never gives and whose logarithm RandExponential takes.
  static G4double OfWord(unsigned long long u) { return u != 0 ? static_cast<G4double>(u) * 0x1p-64 : 0x1p-64; }
  const char* name() const override { return "MixMaxRng"; }
  void setSeed(long s, int = 0) override { NoteSeeds(s, 0); gen_.seed(static_cast<unsigned long long>(s)); }
  void setSeeds(const long* seeds, int = -1) override { setSeeds(seeds[0], (seeds[0] != 0) ? seeds[1] : 0); }
  /// Two numbers in one 64-bit seed; with a second of 0 it is `setSeed` of the first.
  void setSeeds(long long s1, long long s2) {
    NoteSeeds(static_cast<long>(s1), s2);
    gen_.seed(s2 == 0 ? static_cast<unsigned long long>(s1)
                      : (static_cast<unsigned long long>(static_cast<unsigned int>(s2)) << 32)
                            | static_cast<unsigned int>(s1));
  }

  /// Two engines that say the same go on alike. The state itself is 312 numbers.
  void showStatus() const override {
    MixMaxRng copy = *this;
    const G4double next = copy.flat();
    std::printf("------- %s engine status -------\n the host's generator is a 64-bit Mersenne twister under this name; seed %ld, its next number is %.17g\n"
                " the card's streams are counted by the run manager (GetRandomStreamPosition)\n---------------------------------------\n", name(), getSeed(), next);
  }

 private:
  std::mt19937_64 gen_{5489ULL};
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
        "note: G4Random::setTheEngine(%s) is for the primaries. The card draws the showers from\n"
        "      its own generator, with the seed that this engine is given; see g4/Randomize.hh.\n",
        Current()->name());
  }

  /// The seed goes to the engine in use. It went to the default one until V1133: a program that set an engine and then a seed, as
  /// Geant4's examples do, seeded an engine that nobody asked, and fired the same primaries in every job.
  /// It is the card's seed too, before and after the run manager is made (V1208).
  static void setTheSeed(long s, int lux = 0) {
    const unsigned long long before = Current()->SeedStamp();
    Current()->setSeed(s, lux);
    if (Current()->SeedStamp() == before) { Current()->NoteSeeds(s, 0); }  // an engine of the program's own
  }

  /// CLHEP's `setTheSeeds(const long*, int)`, whose list ends at a zero. The first two count.
  static void setTheSeeds(const long* seeds, int aux = -1) {
    const unsigned long long before = Current()->SeedStamp();
    Current()->setSeeds(seeds, aux);
    if (Current()->SeedStamp() == before) { Current()->NoteSeeds(seeds[0], seeds[0] != 0 ? seeds[1] : 0); }
  }
  /// The run manager's: two numbers, either of which may be zero.
  static void setBothSeeds(long long s1, long long s2) {
    if (auto* ours = dynamic_cast<MixMaxRng*>(Current())) {
      ours->setSeeds(s1, s2);
    } else {
      const long list[3] = {static_cast<long>(s1), static_cast<long>(s2), 0};
      Current()->setSeeds(list);
    }
  }

  static long getTheSeed() { return Current()->getSeed(); }
  static void showEngineStatus() { Current()->showStatus(); }
  /// Writes nothing, as /random/saveThisRun, and says so once.
  static void saveEngineStatus(const char filename[] = "Config.conf") {
    static bool said = false;
    if (!said) { std::printf("saveEngineStatus(\"%s\"): no engine file is written here; a run is repeated by its seeds\n", filename); }
    said = true;
  }
  static void restoreEngineStatus(const char filename[] = "Config.conf") {
    g4gpu::g4::Refuse(("HepRandom::restoreEngineStatus(\"" + std::string(filename) + "\")").c_str(), "There is no engine file here, and the run would not be the one that the file belongs to. Give the seeds of the run: G4Random::setTheSeeds.");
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

/// CLHEP's distributions, number for number: each takes from the engine as many numbers as there and makes the same of them.
class RandFlat {
 public:
  static double shoot() { return HepRandom::flat(); }
  static double shoot(double width) { return width * shoot(); }
  static double shoot(double a, double b) { return (b - a) * shoot() + a; }
  static long shootInt(long n) { return static_cast<long>(shoot() * static_cast<double>(n)); }
  static long shootInt(long a, long n) { return static_cast<long>(shoot() * static_cast<double>(n - a)) + a; }
};
class RandExponential {
 public:
  static double shoot() { return -std::log(HepRandom::flat()); }
  static double shoot(double mean) { return -std::log(HepRandom::flat()) * mean; }
};
/// G4RandGauss: one number each, and the answer has the precision of a float.
class RandGaussQ {
 public:
  static double shoot() { return g4gpu::rand_gauss_q_transform(HepRandom::flat()); }
  static double shoot(double mean, double std_dev) { return shoot() * std_dev + mean; }
};
/// The polar method. It keeps every second value for the next call, also over a new seed.
class RandGauss {
 public:
  static double shoot() {
    static double kept = 0;
    static bool have = false;
    if (have) {
      have = false;
      return kept;
    }
    double v1, v2, r;
    do {
      v1 = 2.0 * HepRandom::flat() - 1.0;
      v2 = 2.0 * HepRandom::flat() - 1.0;
      r = v1 * v1 + v2 * v2;
    } while (r > 1.0);
    const double fac = std::sqrt(-2.0 * std::log(r) / r);
    kept = v1 * fac;
    have = true;
    return v2 * fac;
  }
  static double shoot(double mean, double std_dev) { return shoot() * std_dev + mean; }
};

}  // namespace CLHEP

using G4RandFlat = CLHEP::RandFlat;
using G4RandExponential = CLHEP::RandExponential;
using G4RandGauss = CLHEP::RandGaussQ;
using G4Random = CLHEP::HepRandom;

inline G4double G4UniformRand() { return CLHEP::HepRandom::flat(); }
