// G4ParticleGun and the particle table.
//
// The setters are Geant4's. The additions are the distribution setters - a beam cross-section,
// an angular spread, a shell radius, an imported spectrum - which exist because a
// PrimaryGeneratorAction cannot randomise per event on the CPU at GPU rates. See
// src/physics/source.cuh for why, and for what each distribution means.
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "core/particle.cuh"
#include "Randomize.hh"
#include "g4/G4Event.hh"
#include "g4/G4Exception.hh"
#include "g4/G4IonTable.hh"
#include "g4/G4ParticleDefinition.hh"
#include "g4/G4ParticleMomentum.hh"
#include "g4/G4Refusal.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4ThreeVector.hh"
#include "g4/G4Types.hh"
#include "g4/G4VPrimaryGenerator.hh"
#include "physics/source.cuh"

class G4ParticleGun : public G4VPrimaryGenerator {
 public:
  /// Geant4's gun starts along +x with 1 GeV (its messenger's constructor sets both), and with a geantino, which nothing here transports: a gun that is
  /// given no particle is refused in the run.
  explicit G4ParticleGun(G4int n_particle = 1) : n_particle_(n_particle) {
    src_.dir = g4gpu::Vec3<G4double>{1, 0, 0};
    src_.energy = 1 * GeV / MeV;
    SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle("geantino"));
  }
  explicit G4ParticleGun(G4ParticleDefinition* d, G4int n_particle = 1) : G4ParticleGun(n_particle) { SetParticleDefinition(d); }

  // ------------------------------------------------------------ Geant4's setters
  void SetParticleDefinition(G4ParticleDefinition* d) {
    if (d == nullptr) { G4Exception("G4ParticleGun::SetParticleDefinition()", "Event0101", FatalException, "Null pointer is given."); }  // as in Geant4
    src_.particle = d->GetType();
    particle_name_ = d->GetParticleName();
    definition_ = d;
    // G4ParticleGun::SetParticleDefinition: `particle_charge = GetPDGCharge()`, so a gun moved
    // off an ion forgets the ion's charge state as Geant4's does.
    charge_ = d->GetPDGCharge();
    if (momentum_ > 0) { SetEnergyOfMomentum(); }
  }
  /// G4ParticleGun::SetParticleCharge - the primary's DYNAMIC charge, e+ units. `/gun/ion Z A Q`
  /// sets it after the definition (G4ParticleGunMessenger::IonCommand).
  ///
  /// HELD, NOT TRANSPORTED, AND THAT IS EXACT FOR WHAT THIS PORT RUNS (P30, docs/RISK.md V274).
  /// Geant4 copies it onto the G4PrimaryParticle and G4PrimaryTransformer onto the track's
  /// G4DynamicParticle, and in 11.1.1 the processes QBBC gives a nucleus never read it back:
  /// G4ionIonisation's charge is `G4EmCorrections::EffectiveChargeSquareRatio`, recomputed from
  /// the definition, the material and the energy on every step (`em::hadron_charge_sq_ratio` is
  /// that), msc and the hadronic processes read the definition's PDG charge, and the one reader
  /// of the dynamic charge on this path is G4Transportation's field propagation - and this port
  /// has no magnetic field. A track here carries no dynamic-charge field, so there is nothing to
  /// seed it into; a Q other than Z changes nothing Geant4 would compute for a B1 geometry.
  void SetParticleCharge(G4double q) { charge_ = q; }
  G4double GetParticleCharge() const { return charge_; }

  /// G4ParticleGunMessenger::fShootIon - `/gun/particle ion` sets it and `/gun/ion` requires
  /// it. Geant4 keeps it on the messenger, one per gun; this port's one macro interpreter
  /// (G4UImanager) serves whichever gun is registered, so the flag lives with the gun it
  /// describes rather than with the interpreter.
  void SetShootIon(G4bool on) { shoot_ion_ = on; }
  G4bool GetShootIon() const { return shoot_ion_; }
  void SetParticleEnergy(G4double e) {
    src_.energy_shape = g4gpu::EnergyShape::kMonoenergetic;
    src_.energy = e / MeV;
    momentum_ = 0;
  }
  /// The gun keeps the momentum, not the energy: another particle afterwards has the same momentum.
  void SetParticleMomentum(G4double p) {
    momentum_ = p;
    SetEnergyOfMomentum();
  }
  void SetParticleMomentum(const G4ThreeVector& p) {
    SetParticleMomentumDirection(p);
    SetParticleMomentum(p.mag());
  }
  /// 0 while the gun is set by an energy, as in Geant4.
  G4double GetParticleMomentum() const { return momentum_; }
  /// The primary's polarisation. No process here reads it and no track carries it, so one that is not zero ends the program.
  void SetParticlePolarization(const G4ThreeVector& p) {
    if (p.mag2() != 0) { g4gpu::g4::Refuse("G4ParticleGun::SetParticlePolarization", "No process here reads a polarisation."); }
  }
  G4ThreeVector GetParticlePolarization() const { return G4ThreeVector(); }
  /// The vertex's time, from which the tracks' global time goes on.
  void SetParticleTime(G4double t) { time_ = t; }
  G4double GetParticleTime() const { return time_; }
  /// Where the primary starts. Exactly there.
  ///
  /// In Geant4 this *is* the position: G4ParticleGun has no spatial distribution, so setting it
  /// leaves nothing to sample. The same is true here, and it has to be, or code written the
  /// Geant4 way is silently wrong. This gun does carry optional distributions -
  /// SetBeamCrossSectionRectangular and friends, which have no Geant4 equivalent - so setting a
  /// position clears them: the primary starts at the point you named.
  ///
  /// What that guards against, found by running example B1 interactively. Its vis.mac applied
  /// `/gun/beamRectangular 8 8 cm` so that pressing Run fired what the example fires. Its
  /// generator then drew its own spot in +-8 cm and called this. With the cross-section left in
  /// place the position was randomised *twice*, over +-16 cm against a 20 cm envelope, and a
  /// third of the beam missed the detector entirely: 287 pGy where the batch run - no macro, no
  /// cross-section - gave 429. The batch and interactive answers for one example disagreed by
  /// a third, and nothing in either looked wrong.
  ///
  /// To get a beam spot, set the position first and the cross-section second. That is the order
  /// every caller here already used, and it is the order that reads correctly.
  void SetParticlePosition(const G4ThreeVector& p) {
    src_.pos = g4gpu::Vec3<G4double>{p.x() / mm, p.y() / mm, p.z() / mm};
    src_.shape = g4gpu::SourceShape::kPoint;
  }
  /// The direction the primary travels. Exactly that direction.
  ///
  /// Clears any angular distribution, for the reason SetParticlePosition clears the spatial
  /// one: in Geant4 this is the direction, and code that says so must mean it.
  /// A zero direction falls back to +z rather than being stored.
  ///
  /// G4ThreeVector::unit() returns (0,0,0) for a zero vector - it guards the division, so
  /// there is no NaN - and a track with a zero direction is its own kind of broken: it has a
  /// position and an energy and goes nowhere, so it is transported, deposits nothing, and
  /// makes a run quietly report less dose than it should.
  ///
  /// The guard is here rather than in the builder's form because a direction
  /// also arrives from a loaded project file and from user code calling this directly, and
  /// only one of those three paths has a dialog to complain in.
  void SetParticleMomentumDirection(const G4ThreeVector& d) {
    const G4ThreeVector u = d.unit();
    src_.dir = (u.mag2() > 0) ? g4gpu::Vec3<G4double>{u.x(), u.y(), u.z()}
                              : g4gpu::Vec3<G4double>{0, 0, 1};
    src_.angular = g4gpu::AngularShape::kUnidirectional;
  }
  void SetNumberOfParticles(G4int n) { n_particle_ = n; }
  G4int GetNumberOfParticles() const { return n_particle_; }
  const G4String& GetParticleName() const { return particle_name_; }
  /// The getters a RunAction uses to print the run conditions.
  G4ParticleDefinition* GetParticleDefinition() const { return definition_; }
  G4double GetParticleEnergy() const { return src_.energy * MeV; }
  G4ThreeVector GetParticlePosition() const {
    return G4ThreeVector(src_.pos.x * mm, src_.pos.y * mm, src_.pos.z * mm);
  }
  G4ThreeVector GetParticleMomentumDirection() const {
    return G4ThreeVector(src_.dir.x, src_.dir.y, src_.dir.z);
  }

  // ------------------------------------------------------------ distributions
  /// A rectangular beam of the given half-widths, normal to the momentum direction.
  void SetBeamCrossSectionRectangular(G4double half_x, G4double half_y) {
    src_.shape = g4gpu::SourceShape::kBeamRectangle;
    src_.hx = half_x / mm;
    src_.hy = half_y / mm;
  }
  /// An elliptical beam with the given semi-axes, normal to the momentum direction.
  void SetBeamCrossSectionElliptical(G4double semi_x, G4double semi_y) {
    src_.shape = g4gpu::SourceShape::kBeamEllipse;
    src_.hx = semi_x / mm;
    src_.hy = semi_y / mm;
  }
  /// A point source with an angular spread: uniform in solid angle within the half-angle.
  void SetAngularSpread(G4double half_angle) {
    src_.angular = g4gpu::AngularShape::kCone;
    src_.cone_half_angle = half_angle / rad;
  }
  void SetIsotropic() { src_.angular = g4gpu::AngularShape::kIsotropic; }
  /// Primaries uniformly over a sphere of this radius, emitted inward.
  void SetIsotropicShell(G4double radius) {
    src_.shape = g4gpu::SourceShape::kIsotropicShell;
    src_.radius = radius / mm;
    src_.angular = g4gpu::AngularShape::kInward;
  }
  /// Primaries uniformly inside a box, for a distributed source.
  void SetSourceVolumeBox(G4double hx, G4double hy, G4double hz) {
    src_.shape = g4gpu::SourceShape::kVolumeBox;
    src_.hx = hx / mm;
    src_.hy = hy / mm;
    src_.hz = hz / mm;
  }

  /// Reads a two-column CSV of energy (MeV) and relative intensity, and builds the cumulative
  /// distribution the device samples. Rows may be in any order; a header line is skipped.
  ///
  /// The intensities are treated as a probability per bin, not a spectral density: that is
  /// what a measured or Monte-Carlo-generated spectrum file normally holds, and interpreting
  /// it as a density would silently reweight every bin by its width.
  G4bool SetEnergySpectrumFromCSV(const G4String& path);

  struct Spectrum { std::vector<G4double> energy, cdf; };
  /// The files read in this run. The builder and the projects that it writes set up the gun for every event, the file's name included;
  /// without this a run of a million events read the file a million times and printed its line as often. Only during a run
  /// (G4RunManager::RunEvents), so that a file changed between two runs is read again.
  struct SpectraOfRun {
    std::map<G4String, std::shared_ptr<const Spectrum>> read;
    bool running = false;
  };
  static SpectraOfRun& Spectra() {
    static SpectraOfRun s;
    return s;
  }

  // ---------------------------------------------------------------- per-event generation

  /// Adds one primary vertex to @p event, sampling whatever the gun is currently configured
  /// for. The Geant4 idiom, and the only way a primary reaches the transport.
  ///
  /// Everything the gun has been told - position, direction, energy, a beam cross-section, an
  /// angular spread, a spectrum - is sampled here, on the host, once per call. Which means
  /// anything you set before calling wins, and anything the gun cannot express you can write
  /// yourself:
  ///
  ///     fParticleGun->SetParticlePosition(G4ThreeVector(G4RandGauss::shoot(0, 3*mm),
  ///                                                     G4RandGauss::shoot(0, 3*mm),
  ///                                                     -20*cm));
  ///     fParticleGun->GeneratePrimaryVertex(anEvent);
  ///
  /// The sampling itself is `g4gpu::sample_primary`, the same function the device used to run
  /// for this - it is __host__ __device__ - so the distributions are identical to what they
  /// were, down to the order the random numbers are drawn in.
  ///
  /// Defined out of line, below G4Event.
  void GeneratePrimaryVertex(G4Event* event) override;

  /// The description a source is sampled from. Kept for the sampling above and for callers
  /// that want to register several sources on one gun.
  const g4gpu::Source<G4double>& GetSource() const { return src_; }
  g4gpu::Source<G4double>& GetSource() { return src_; }


 private:
  g4gpu::Source<G4double> src_{};
  G4int n_particle_ = 1;
  G4String particle_name_;
  G4ParticleDefinition* definition_ = nullptr;
  void SetEnergyOfMomentum() {
    const G4double m = definition_ != nullptr ? definition_->GetPDGMass() : 0;
    src_.energy_shape = g4gpu::EnergyShape::kMonoenergetic;
    src_.energy = (std::sqrt(momentum_ * momentum_ + m * m) - m) / MeV;
  }

  G4double charge_ = 0, time_ = 0, momentum_ = 0;
  G4bool shoot_ion_ = false;
  std::shared_ptr<const Spectrum> spectrum_;  ///< shared by the guns copied from this one, and never changed
};

inline G4bool G4ParticleGun::SetEnergySpectrumFromCSV(const G4String& path) {
  const auto use = [this](std::shared_ptr<const Spectrum> s) {
    spectrum_ = std::move(s);
    src_.energy_shape = g4gpu::EnergyShape::kSpectrum;
  };
  if (Spectra().running) {
    const auto known = Spectra().read.find(path);
    if (known != Spectra().read.end()) {
      use(known->second);
      return true;
    }
  }
  // In a run nobody looks at the answer: the events would go on with whatever energy the gun had before.
  const auto refuse = [] {
    if (Spectra().running) {
      std::printf("FATAL: the run's primaries would not have the energies asked for\n");
      std::fflush(stdout);
      std::exit(2);
    }
    return false;
  };
  FILE* f = std::fopen(path.c_str(), "r");
  if (f == nullptr) {
    std::printf("cannot read energy spectrum %s\n", path.c_str());
    return refuse();
  }
  std::vector<G4double> e, w;
  char line[512];
  while (std::fgets(line, sizeof line, f) != nullptr) {
    G4double a = 0, b = 0;
    if (std::sscanf(line, "%lf,%lf", &a, &b) != 2
        && std::sscanf(line, "%lf %lf", &a, &b) != 2) {
      continue;  // header or blank
    }
    if (b < 0) { continue; }
    e.push_back(a);
    w.push_back(b);
  }
  std::fclose(f);
  if (e.size() < 2) {
    std::printf("energy spectrum %s has %d usable rows; need at least 2\n", path.c_str(),
                static_cast<int>(e.size()));
    return refuse();
  }

  // Sort by energy, then integrate. A file out of order is common enough to be worth handling.
  for (std::size_t i = 1; i < e.size(); ++i) {
    for (std::size_t j = i; j > 0 && e[j - 1] > e[j]; --j) {
      std::swap(e[j - 1], e[j]);
      std::swap(w[j - 1], w[j]);
    }
  }
  G4double total = 0;
  for (G4double v : w) { total += v; }
  if (total <= 0) {
    std::printf("energy spectrum %s has zero total intensity\n", path.c_str());
    return refuse();
  }
  auto s = std::make_shared<Spectrum>();
  s->energy = e;
  s->cdf.assign(e.size(), 0.0);
  G4double acc = 0;
  for (std::size_t i = 0; i < w.size(); ++i) {
    acc += w[i];
    s->cdf[i] = acc / total;
  }
  s->cdf.front() = 0.0;
  s->cdf.back() = 1.0;
  std::printf("energy spectrum: %d points, %.4g to %.4g MeV\n", static_cast<int>(e.size()),
              e.front(), e.back());
  if (Spectra().running) { Spectra().read[path] = s; }
  use(s);
  return true;
}

/// Samples the gun's configuration and adds the vertex. See the declaration.
///
/// The RNG is Geant4's - G4UniformRand, so a run is reproducible through /random/setSeeds and
/// a user's own G4RandGauss draws interleave with these in one stream, which is what "the same
/// stream" means to somebody debugging a generator.
///
/// `sample_primary` is the same __host__ __device__ function the seeding kernel used to call,
/// so the distribution for a given configuration is unchanged; only where it is evaluated has
/// moved.
inline void G4ParticleGun::GeneratePrimaryVertex(G4Event* event) {
  if (event == nullptr) { return; }

  // An adapter with the interface sample_primary expects. It draws from Geant4's engine, so
  // the numbers come from wherever /random/setSeeds put them.
  //
  // `uniform()` is marked __host__ __device__ so that instantiating the __host__ __device__
  // sample_primary with it does not warn (nvcc 20014, "calling a __host__ function from a
  // __host__ __device__ function"). The device branch is unreachable and says so: nothing
  // instantiates this on the device, because primaries are generated on the host - that is the
  // whole point of the architecture. Suppressing the warning at the call site instead would
  // silence it for every other call too, including one that really was on the device.
  struct HostRng {
    __host__ __device__ G4double uniform() {
#ifdef __CUDA_ARCH__
      // Unreachable: see above. Returning a constant rather than calling the host engine keeps
      // the device path compilable without pretending to be a generator.
      return G4double(0.5);
#else
      return G4UniformRand();
#endif
    }
  } rng;

  g4gpu::Vec3<G4double> pos, dir;
  G4double ekin = 0;
  if (spectrum_ != nullptr) { src_.spectrum = {spectrum_->energy.data(), spectrum_->cdf.data(), static_cast<int>(spectrum_->energy.size())}; }
  g4gpu::sample_primary(src_, rng, pos, dir, ekin);

  // Built in place in the event rather than on the stack and copied: see
  // G4Event::NewPrimaryVertex for what that is worth and why it is measured in the README.
  G4PrimaryVertex& vertex = event->NewPrimaryVertex(G4ThreeVector(pos.x, pos.y, pos.z), time_);
  if (n_particle_ < 1) { return; }  // Geant4's loop makes none either
  vertex.SetPrimary(G4PrimaryParticle(definition_, G4ThreeVector(dir.x, dir.y, dir.z), ekin));

  // G4ParticleGun(n), SetNumberOfParticles(n), /gun/number n: Geant4's loop puts n particles on the one vertex. Its gun has one direction and
  // one energy; where this gun has a distribution, each particle draws its own, as those of G4SingleParticleSource do (/gps/number).
  for (G4int i = 1; i < n_particle_; ++i) {
    g4gpu::Vec3<G4double> at;
    g4gpu::sample_primary(src_, rng, at, dir, ekin);
    if (src_.angular == g4gpu::AngularShape::kInward) {
      // The draw belongs to the inward normal of another point of the shell. The mirror that takes that point to the vertex takes the
      // direction with it: the angle to the normal stays, and the azimuth is uniform before and after.
      const g4gpu::Vec3<G4double> w = pos - at;
      const G4double ww = dot(w, w);
      if (ww > 0) { dir = dir - (2 * dot(w, dir) / ww) * w; }
    }
    vertex.SetPrimary(G4PrimaryParticle(definition_, G4ThreeVector(dir.x, dir.y, dir.z), ekin));
  }
}
