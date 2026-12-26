// A source of primaries by description - shape, directions, energies, particle - and one primary drawn from it.
//
// G4ParticleGun and the generators of examples hold such a description, and draw from it on the HOST, once for each event, inside the user's own GeneratePrimaries. The
// card gets the finished primaries (Primary below). It drew them itself once, which left a program no way to make a primary that no description has.
#pragma once
#include <cmath>
#include "core/particle.cuh"
#include "core/rng.cuh"
#include "core/units.cuh"
#include "core/vec3.cuh"

namespace g4gpu {

/// Where primaries start.
enum class SourceShape : int {
  kPoint = 0,           ///< all primaries from one position
  kBeamRectangle = 1,   ///< uniform over a rectangle normal to `dir`, half-widths hx, hy
  kBeamEllipse = 2,     ///< uniform over an ellipse normal to `dir`, semi-axes hx, hy
  kIsotropicShell = 3,  ///< uniform over a sphere of radius `radius`, centred on `pos`
  kVolumeBox = 4,       ///< uniform inside a box of half-widths hx, hy, hz about `pos`
};

/// How the initial direction is distributed.
enum class AngularShape : int {
  kUnidirectional = 0,  ///< exactly `dir`
  kCone = 1,            ///< within `cone_half_angle` of `dir`, uniform in solid angle
  kIsotropic = 2,       ///< 4pi
  kInward = 3,          ///< toward the centre, for a shell source; cosine-weighted
};

/// How the initial energy is distributed.
enum class EnergyShape : int {
  kMonoenergetic = 0,
  kSpectrum = 1,  ///< sampled from a tabulated cumulative distribution
};

/// A tabulated energy spectrum, as a cumulative distribution. Held separately from Source so
/// that a Source stays trivially copyable into a kernel argument.
template <typename real_t>
struct EnergySpectrum {
  const real_t* energy;  ///< MeV, ascending
  const real_t* cdf;     ///< 0 at the first point, 1 at the last
  int n;
};

/// One primary, as the device receives it.
///
/// Generated on the host - G4VUserPrimaryGeneratorAction::GeneratePrimaries runs once per
/// event and builds vertices - then uploaded a batch at a time and read by
/// `seed_from_primaries`. The device no longer samples a Source record of its own, because
/// sampling on the device made the set of possible primaries closed: whatever distributions
/// the gun happened to offer, and nothing else. A Gaussian beam spot, a phase-space file, a
/// different species on alternate events - none of them could be written.
///
/// Twenty-four bytes of position, twenty-four of direction, one energy, one species and its
/// nuclide, a time and a weight: 80 bytes at double precision. Two million events is 160 MB uploaded
/// over a run, in batch-sized pieces, against about a second of transport. That is the price of the generality and it is worth it.
template <typename real_t>
struct Primary {
  Vec3<real_t> pos;
  Vec3<real_t> dir;
  real_t ekin;
  ParticleType particle;
  /// The nuclide of a `kGenericIon` primary, `ion_za_of(Z, A)`; zero for every other species.
  ///
  /// P30. Geant4's primary carries its nuclide in its DEFINITION - `/gun/ion 6 12` makes
  /// `G4IonTable::GetIon(6, 12, 0)`'s C12, a particle of its own - and this record carries the
  /// species, which for every real nucleus is the one `kGenericIon`. So the nuclide travels
  /// beside it, as it does on a track (`TrackState::ion_za`), and `seed_from_primaries` copies it
  /// into the slot: the track then has the mass, the charge and the tables a secondary C12 has,
  /// because every one of them is derived from this field (`em::stepped_ion`).
  ///
  /// It costs the record nothing: `particle` is a 4-byte int at offset 56 and `t0` an 8-byte
  /// real at 64, so in the double build these two bytes sit in padding that was already there
  /// (tests/test_ion_gun.cu asserts the offsets).
  unsigned short ion_za = 0;
  /// G4PrimaryVertex::GetT0 - the time the vertex occurs at, ns. It becomes the track's global
  /// time, so a stepping action reading GetGlobalTime() sees the gun's clock rather than always
  /// zero. Defaulted, so a generator that does not set it still compiles and still behaves.
  real_t t0 = 0;
  /// The weight of the vertex times that of the particle. Every track of the primary has it to its end (docs/RISK.md V1209).
  real_t weight = 1;
};

template <typename real_t>
struct Source {
  SourceShape shape = SourceShape::kPoint;
  Vec3<real_t> pos{0, 0, 0};
  real_t hx = 0, hy = 0, hz = 0;
  real_t radius = 0;

  Vec3<real_t> dir{0, 0, 1};
  AngularShape angular = AngularShape::kUnidirectional;
  real_t cone_half_angle = 0;

  EnergyShape energy_shape = EnergyShape::kMonoenergetic;
  real_t energy = 1;
  EnergySpectrum<real_t> spectrum{nullptr, nullptr, 0};

  ParticleType particle = ParticleType::kGamma;

  /// The counter-based RNG key for the run. Every track's stream is Philox(seed, event) and
  /// its step counter, so this is the only thing that changes a run's random numbers - the
  /// host engine in g4/Randomize.hh does not. G4RunManager::SetRandomSeed sets it.
  unsigned int seed = 0xF00Du;
};

/// Two unit vectors orthogonal to @p n and to each other.
template <typename real_t>
__host__ __device__ inline void basis_from(const Vec3<real_t>& n, Vec3<real_t>& u,
                                           Vec3<real_t>& v) {
  // Pick the axis least aligned with n, so the cross product never degenerates.
  const Vec3<real_t> a = (fabs(n.z) < real_t(0.9)) ? Vec3<real_t>{0, 0, real_t(1)}
                                                   : Vec3<real_t>{real_t(1), 0, 0};
  u = normalize(cross(a, n));
  v = cross(n, u);
}

/// Inverts a tabulated cumulative distribution by binary search plus linear interpolation.
template <typename real_t>
__host__ __device__ inline real_t sample_spectrum(const EnergySpectrum<real_t>& s, real_t r) {
  if (s.n <= 1 || s.cdf == nullptr) { return real_t(0); }
  int lo = 0, hi = s.n - 1;
  while (hi - lo > 1) {
    const int mid = (lo + hi) / 2;
    if (s.cdf[mid] <= r) { lo = mid; } else { hi = mid; }
  }
  const real_t c0 = s.cdf[lo], c1 = s.cdf[hi];
  const real_t f = (c1 > c0) ? (r - c0) / (c1 - c0) : real_t(0);
  return s.energy[lo] + f * (s.energy[hi] - s.energy[lo]);
}

/// Whether a source is laid out along the two axes across its beam. They cost a root and divisions for each primary.
template <typename real_t>
__host__ __device__ inline bool needs_axes(const Source<real_t>& src) {
  return src.shape == SourceShape::kBeamRectangle || src.shape == SourceShape::kBeamEllipse || src.angular == AngularShape::kCone;
}

/// One primary. The gun gives the program's own random engine for @p rng.
/// @param axes  test_gun_position asks for them always, and must get the same primaries
template <typename real_t, typename Rng>
__host__ __device__ inline void sample_primary(const Source<real_t>& src, Rng& rng,
                                               Vec3<real_t>& pos, Vec3<real_t>& dir,
                                               real_t& ekin, bool axes) {
  const real_t twopi = units::twopi<real_t>();
  Vec3<real_t> u{0, 0, 0}, v{0, 0, 0};
  if (axes) { basis_from(src.dir, u, v); }

  switch (src.shape) {
    case SourceShape::kPoint:
      pos = src.pos;
      break;
    case SourceShape::kBeamRectangle: {
      const real_t a = src.hx * (real_t(2) * rng.uniform() - real_t(1));
      const real_t b = src.hy * (real_t(2) * rng.uniform() - real_t(1));
      pos = src.pos + a * u + b * v;
      break;
    }
    case SourceShape::kBeamEllipse: {
      // sqrt of a uniform gives a uniform areal density; sampling the radius directly would
      // pile primaries up on the axis.
      const real_t r = sqrt(rng.uniform());
      const real_t ph = twopi * rng.uniform();
      pos = src.pos + (src.hx * r * cos(ph)) * u + (src.hy * r * sin(ph)) * v;
      break;
    }
    case SourceShape::kIsotropicShell: {
      const real_t ct = real_t(2) * rng.uniform() - real_t(1);
      const real_t st = sqrt(fmax(real_t(0), real_t(1) - ct * ct));
      const real_t ph = twopi * rng.uniform();
      pos = src.pos
            + src.radius * Vec3<real_t>{st * cos(ph), st * sin(ph), ct};
      break;
    }
    case SourceShape::kVolumeBox: {
      pos = src.pos
            + Vec3<real_t>{src.hx * (real_t(2) * rng.uniform() - real_t(1)),
                           src.hy * (real_t(2) * rng.uniform() - real_t(1)),
                           src.hz * (real_t(2) * rng.uniform() - real_t(1))};
      break;
    }
  }

  switch (src.angular) {
    case AngularShape::kUnidirectional:
      dir = src.dir;
      break;
    case AngularShape::kCone: {
      // Uniform in solid angle within the cone: cos(theta) uniform in [cos(a), 1].
      const real_t ca = cos(src.cone_half_angle);
      const real_t ct = ca + (real_t(1) - ca) * rng.uniform();
      const real_t st = sqrt(fmax(real_t(0), real_t(1) - ct * ct));
      const real_t ph = twopi * rng.uniform();
      dir = normalize(ct * src.dir + (st * cos(ph)) * u + (st * sin(ph)) * v);
      break;
    }
    case AngularShape::kIsotropic: {
      const real_t ct = real_t(2) * rng.uniform() - real_t(1);
      const real_t st = sqrt(fmax(real_t(0), real_t(1) - ct * ct));
      const real_t ph = twopi * rng.uniform();
      dir = Vec3<real_t>{st * cos(ph), st * sin(ph), ct};
      break;
    }
    case AngularShape::kInward: {
      // A shell that irradiates its interior uniformly needs a cosine-weighted inward
      // distribution, not an isotropic one: isotropic emission from a surface over-weights
      // grazing directions and leaves the centre cold.
      Vec3<real_t> n = pos - src.pos;
      const real_t len = sqrt(dot(n, n));
      n = (len > real_t(0)) ? (real_t(1) / len) * n : Vec3<real_t>{0, 0, real_t(1)};
      Vec3<real_t> su, sv;
      basis_from(n, su, sv);
      const real_t r = sqrt(rng.uniform());
      const real_t ph = twopi * rng.uniform();
      const real_t ct = sqrt(fmax(real_t(0), real_t(1) - r * r));
      dir = normalize(-ct * n + (r * cos(ph)) * su + (r * sin(ph)) * sv);
      break;
    }
  }

  ekin = (src.energy_shape == EnergyShape::kMonoenergetic)
             ? src.energy
             : sample_spectrum(src.spectrum, rng.uniform());
}
template <typename real_t, typename Rng>
__host__ __device__ inline void sample_primary(const Source<real_t>& src, Rng& rng, Vec3<real_t>& pos, Vec3<real_t>& dir, real_t& ekin) {
  sample_primary(src, rng, pos, dir, ekin, needs_axes(src));
}

}  // namespace g4gpu
