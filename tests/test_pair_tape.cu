// P52: sample_pair_production against G4PairProductionRelModel::SampleSecondaries, event for event.
//
// ref/dump/dump_pair_rel.cc drove Geant4's model with the uniforms of `Tape` below, photons of 1.5 MeV
// to 90 TeV, and two far above for the LPM functions, in the dump's seven materials, 400 a point. The first uniform chose the element, which the row
// names; the port gets the rest and must return the same two energies and directions, having drawn the
// same number of uniforms. Above 100 GeV the split is LPM-suppressed: until P52 nothing compared that
// branch with Geant4, and it had read the bremsstrahlung model's G(s) and phi(s) (docs/RISK.md V1044).
//
// The tolerances are rounding's: the energies relative to the photon's, 1e-11; the directions 1e-9 in
// absolute, because a lepton of 1 TeV leaves within 1e-6 of the photon and 1 - cos is what is sampled.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "core/vec3.cuh"
#include "physics/em/gamma_processes.cuh"  // pair_production.cuh names its pair_xs_per_atom
#include "physics/em/pair_production.cuh"

using namespace g4gpu;
using real_t = double;

namespace {

/// The dump's engine.
struct Tape {
  explicit Tape(std::uint64_t event) : x(event * 0x9E3779B97F4A7C15ull ^ 0x5252525252525252ull) {}
  __host__ __device__ double uniform() {
    ++n;
    x += 0x9E3779B97F4A7C15ull;
    std::uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (static_cast<double>(z >> 11) + 0.5) / 9007199254740992.0;
  }
  std::uint64_t x;
  int n = 0;
};

struct Row {
  long n = 0, wrong = 0, other = 0;
  double worst_e = 0, worst_dir = 0;
};

}  // namespace

int main() {
  const char* env = std::getenv("G4GPU_ORACLE");
  const std::string path = std::string(env != nullptr ? env : "ref/oracle") + "/pair_rel_tape.csv";
  FILE* f = std::fopen(path.c_str(), "r");
  if (f == nullptr) {
    std::printf("FAIL: no %s\n", path.c_str());
    return 1;
  }
  std::map<double, Row> by_energy;
  char line[1024];
  while (std::fgets(line, sizeof line, f) != nullptr) {
    char mat[64];
    double x0, e, ek, pk, a[3], b[3];
    unsigned long long event;
    int z, draws;
    if (std::sscanf(line, "%63[^,],%lf,%lf,%llu,%d,%d,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf", mat, &x0, &e,
                    &event, &z, &draws, &ek, &pk, &a[0], &a[1], &a[2], &b[0], &b[1], &b[2]) != 14) {
      continue;
    }
    Row& r = by_energy[e];
    ++r.n;
    Tape t(event);
    (void)t.uniform();  // SelectTargetAtom's
    const auto p = em::sample_pair_production<real_t>(e, Vec3<real_t>{0.6, 0, 0.8}, z, t, x0);
    const double de = std::max(std::fabs(p.electron_ekin - ek), std::fabs(p.positron_ekin - pk)) / e;
    const double dd = std::max({std::fabs(p.electron_dir.x - a[0]), std::fabs(p.electron_dir.y - a[1]),
                                std::fabs(p.electron_dir.z - a[2]), std::fabs(p.positron_dir.x - b[0]),
                                std::fabs(p.positron_dir.y - b[1]), std::fabs(p.positron_dir.z - b[2])});
    if (!p.ok || t.n != draws) {
      // Another number of draws is another event: one rejection came out differently.
      ++r.other;
      continue;
    }
    r.worst_e = std::max(r.worst_e, de);
    r.worst_dir = std::max(r.worst_dir, dd);
    if (!(de < 1e-11) || !(dd < 1e-9)) { ++r.wrong; }
  }
  std::fclose(f);
  std::printf("== the pair Geant4 makes from the same uniforms ==\n");
  std::printf("  %12s %7s %7s %15s %12s %12s\n", "photon, MeV", "events", "wrong", "other draws",
              "energy", "direction");
  long fails = 0, n = 0;
  int lpm = 0;
  for (const auto& kv : by_energy) {
    const Row& r = kv.second;
    std::printf("  %12.6g %7ld %7ld %15ld %12.2g %12.2g\n", kv.first, r.n, r.wrong, r.other, r.worst_e,
                r.worst_dir);
    fails += r.wrong + r.other;
    n += r.n;
    lpm += (kv.first > 1e5) ? 1 : 0;
  }
  if (n < 1000 || lpm < 3) { ++fails; }
  std::printf("%s: %ld events, %ld not Geant4's\n", fails == 0 ? "PASS" : "FAIL", n, fails);
  return fails == 0 ? 0 : 1;
}
