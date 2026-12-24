// The angle at which a 14 MeV e+ or e- leaves 1.1 mm of lead, against Geant4 11.1.1 (docs/RISK.md V922).
//
// tests/test_msc.cu holds the Urban transport length to Geant4's. This holds what the length is for: a whole
// passage of the real step function, in the one place where the length's old table was 25% wrong. No
// dose row can see it (V922 has the numbers).
//
// In a header, because the stepping is plain enough to run on the processor too: a unit without a kernel
// (nvcc -x c++) can then compare two versions of the physics headers in half a minute, with no card.
// tests/test_lepton_transport.cu runs it on the device.
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "core/rng.cuh"
#include "core/track_buffer.cuh"
#include "data/brems_data.cuh"
#include "data/materials.cuh"
#include "physics/em/electron_processes.cuh"
#include "physics/em/lepton_lambda.cuh"
#include "physics/em/urban_msc.cuh"
#include "physics/em/wentzel_msc.cuh"
#include "physics/scene.cuh"
#include "physics/stepper.cuh"
#include "render/trajectory.cuh"

namespace lepton_exit {

using real_t = double;
using namespace g4gpu;

constexpr int kBins = 40;
constexpr double kThickness = 1.1;  ///< mm

struct Sums {
  long long n = 0, through = 0, back = 0, hist[kBins] = {};
  double cosine = 0, cosine2 = 0, energy = 0, energy2 = 0;
};

/// The secondaries are dropped: the primary does the same with or without them.
struct DropEmitter {
  EmitterBooks books{};
  Vec3<real_t> pos{};
  int volume = 0;
  int event = 0;
  unsigned int child_count = 0u;
  __device__ int push(ParticleType, const Vec3<real_t>&, real_t, int, unsigned short = 0) {
    ++child_count;
    return 0;
  }
  __device__ int push_nucleus(int, int, const Vec3<real_t>&, real_t, int) {
    ++child_count;
    return 0;
  }
};

struct Exit {
  double cosine = 0, energy = 0;
  int side = 0;  ///< +1 the far face, -1 the near one, 0 it stopped or annihilated inside
};

/// One primary from 1 mm before the slab to the first step that ends on a face of it, or to its end.
__device__ inline Exit follow(const Scene<real_t>& scene, bool is_positron, unsigned int key,
                              const EmitterBooks& books) {
  TrackState<real_t> p{};
  p.species = is_positron ? ParticleType::kPositron : ParticleType::kElectron;
  p.volume = 0;
  p.event = 0;
  p.pos = Vec3<real_t>{0, 0, -1};
  p.dir = Vec3<real_t>{0, 0, 1};
  p.ekin = real_t(14);
  p.rng_key = key;
  p.step = 0u;
  p.begin(p.pos, p.dir, p.ekin, 0, key, ProcessId::fNotDefined, real_t(0), real_t(1));
  DropEmitter em;
  em.books = books;
  Exit out;
  for (int i = 0; i < kMaxStepsPerTrack; ++i) {
    StepReport<real_t> rep{};
    Philox<real_t> rng(p.rng_key, p.step, 0xB19Du);
    em.pos = p.pos;
    em.volume = p.volume;
    em.event = p.event;
    real_t edep = 0;
    const int before = p.volume;
    const bool alive = step_lepton(scene, p, is_positron, rng, em, edep, rep, vis::no_capture());
    ++p.step;
    if (before == 1 && p.volume != 1) {
      out.side = p.pos.z > real_t(0.5 * kThickness) ? 1 : -1;
      out.cosine = p.dir.z;
      out.energy = p.ekin;
      break;
    }
    if (!alive || p.volume == geom::kOutsideWorld) { break; }
  }
  return out;
}

/// The tables and the slab, on the host: [0] G4_Galactic, [1] G4_Pb, as the reference has them.
struct Set {
  data::Material<real_t>* mats = nullptr;
  std::unique_ptr<data::MaterialTable<real_t>> table = std::make_unique<data::MaterialTable<real_t>>();
  std::unique_ptr<data::SBTableSet<real_t>> sb = std::make_unique<data::SBTableSet<real_t>>();
  std::unique_ptr<data::BremsTable<real_t>> bt = std::make_unique<data::BremsTable<real_t>>();
  std::unique_ptr<em::RangeTable<real_t>> rt = std::make_unique<em::RangeTable<real_t>>();
  std::unique_ptr<em::UrbanTable<real_t>> urban = std::make_unique<em::UrbanTable<real_t>>();
  std::unique_ptr<em::WentzelLeptonTable<real_t>> wv =
      std::make_unique<em::WentzelLeptonTable<real_t>>();
  std::unique_ptr<em::LeptonLambdaTables<real_t>> lambda =
      std::make_unique<em::LeptonLambdaTables<real_t>>();
  geom::Volume<real_t> vols[2] = {
      {{geom::SolidType::kBox, {1000, 1000, 1000}}, geom::make_translation<real_t>({0, 0, 0}), 0, 0, -1},
      {{geom::SolidType::kBox, {500, 500, real_t(0.5 * kThickness)}},
       geom::make_translation<real_t>({0, 0, real_t(0.5 * kThickness)}), 1, 1, 0}};

  bool build(const std::string& sb_dir) {
    const int z_h[1] = {1}, z_pb[1] = {82}, zs[2] = {1, 82};
    const real_t one[1] = {1};
    table->count = 0;
    data::add_material<real_t>(*table, real_t(1e-25), 1, z_h, one, real_t(21.8), real_t(0.7),
                               data::MaterialState::kGas);
    data::add_material<real_t>(*table, real_t(11.35), 1, z_pb, one, real_t(823));
    // G4DensityEffectData's element 82, which add_material leaves to its caller (it has fitted values otherwise, and
    // they are 2.7% off in the collision loss at 10 MeV: the exit energy below was 11 standard deviations low).
    data::set_sternheimer<real_t>(table->m[1], real_t(6.2018), real_t(0.3776), real_t(3.8073),
                                  real_t(0.09359), real_t(3.1608), real_t(0.14));
    mats = table->m;
    if (table->count != 2 || !data::load_sb_tables<real_t>(sb_dir, zs, 2, *sb)) { return false; }
    data::build_brems_tables<real_t>(mats, *sb, *bt, 2);
    em::build_range_table<real_t>(mats, *rt, sb.get(), 2);
    em::build_urban_table<real_t>(mats, 2, *urban);
    em::build_wentzel_lepton_table<real_t>(mats, 2, *wv);
    return em::build_lepton_lambda_tables<real_t>(mats, 2, *sb, real_t(0.7), *lambda);
  }
};

inline void add(Sums& s, const Exit& x) {
  ++s.n;
  if (x.side < 0) { ++s.back; }
  if (x.side <= 0) { return; }
  ++s.through;
  s.cosine += x.cosine;
  s.cosine2 += x.cosine * x.cosine;
  s.energy += x.energy;
  s.energy2 += x.energy * x.energy;
  const int b = static_cast<int>(x.cosine * kBins);
  ++s.hist[b < 0 ? 0 : b >= kBins ? kBins - 1 : b];
}

/// ref/oracle/exit_angle.csv: [0] e-, [1] e+.
inline bool read_reference(const std::string& path, Sums (&ref)[2]) {
  std::FILE* f = std::fopen(path.c_str(), "r");
  if (f == nullptr) { return false; }
  static char line[4096];
  int got = 0;
  while (std::fgets(line, sizeof line, f) != nullptr) {
    char particle[8];
    int at = 0;
    Sums s;
    if (std::sscanf(line, "row,%7[^,],%lld,%lld,%lld,%lf,%lf,%lf,%lf%n", particle, &s.n, &s.through, &s.back,
                    &s.cosine, &s.cosine2, &s.energy, &s.energy2, &at) != 8) {
      continue;
    }
    long long sum = 0;
    for (long long& h : s.hist) {
      int more = 0;
      if (std::sscanf(line + at, ",%lld%n", &h, &more) != 1) { break; }
      at += more;
      sum += h;
    }
    if (sum == s.through && s.n > 0) {
      ref[particle[1] == '+' ? 1 : 0] = s;
      ++got;
    }
  }
  std::fclose(f);
  return got == 2;
}

/// The six numbers of V922's criterion and, since V1125, the mean energy at the exit: it was 7 standard deviations off with
/// 400,000 tracks while the six agreed, because the photons were 1.7% too many. Returns how many of a particle's four are
/// more than 3.5 standard deviations off.
inline int compare(const char* name, const Sums& port, const Sums& ref) {
  const auto mean = [](const Sums& s, double sum) { return sum / static_cast<double>(s.through); };
  const auto var = [&](const Sums& s, double sum, double sum2) {  // of the mean
    const double m = mean(s, sum);
    return (mean(s, sum2) - m * m) / static_cast<double>(s.through);
  };
  const double fp = double(port.through) / double(port.n), fr = double(ref.through) / double(ref.n);
  const double zf = (fp - fr) / std::sqrt(fp * (1 - fp) / double(port.n) + fr * (1 - fr) / double(ref.n));
  const double cp = mean(port, port.cosine), cr = mean(ref, ref.cosine);
  const double ec = std::sqrt(var(port, port.cosine, port.cosine2) + var(ref, ref.cosine, ref.cosine2));
  const double ep = mean(port, port.energy), er = mean(ref, ref.energy);
  const double ee = std::sqrt(var(port, port.energy, port.energy2) + var(ref, ref.energy, ref.energy2));
  // Two histograms of different size: the usual homogeneity chi-square, one degree of freedom for the size.
  double chi2 = 0;
  int ndf = -1;
  const double a = std::sqrt(double(ref.through) / double(port.through));
  for (int i = 0; i < kBins; ++i) {
    const double p = double(port.hist[i]), r = double(ref.hist[i]);
    if (p + r == 0) { continue; }
    chi2 += (a * p - r / a) * (a * p - r / a) / (p + r);
    ++ndf;
  }
  // Wilson and Hilferty: the cube root of a chi-square is close to normal.
  const double k = 2.0 / (9.0 * ndf), zx = (std::cbrt(chi2 / ndf) - (1 - k)) / std::sqrt(k);
  std::printf("  %s through %.5f / %.5f (%+.1f)  mean cosine %.5f / %.5f +- %.5f (%+.1f)  chi2 %.1f of %d (%+.1f)"
              "   energy %.4f / %.4f MeV (%+.1f)\n",
              name, fp, fr, zf, cp, cr, ec, (cp - cr) / ec, chi2, ndf, zx, ep, er, (ep - er) / ee);
  int bad = 0;
  for (const double z : {zf, (cp - cr) / ec, zx, (ep - er) / ee}) {
    if (!(std::fabs(z) <= 3.5)) { ++bad; }
  }
  return bad;
}

}  // namespace lepton_exit
