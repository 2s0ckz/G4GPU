// What air_tiles.cc (Geant4) and tools/air_tiles.cu (the port) have in common: the geometry and what is counted (P52, docs/RISK.md V1078).
#pragma once
#include <cmath>
#include <cstdio>
namespace air {
constexpr double kWorld = 3000, kHalf = 100, kThick = 10, kZ = 310, kEnergy = 0.3;
constexpr int kTiles = 5;
inline double x_of(int i) { return (i - 2) * 2 * kHalf; }
/// The true distance from a point in the air to the nearest face of a tile or of the world.
inline double way(double x, double y, double z) {
  double best = kWorld - std::fmax(std::fabs(x), std::fmax(std::fabs(y), std::fabs(z)));
  for (int i = 0; i < kTiles; ++i) {
    const double a = std::fmax(0., std::fabs(x - x_of(i)) - kHalf), b = std::fmax(0., std::fabs(y) - kHalf), c = std::fmax(0., std::fabs(z - kZ) - kThick);
    best = std::fmin(best, std::sqrt(a * a + b * b + c * c));
  }
  return best;
}
struct Mean { double n = 0, s = 0, q = 0; void add(double v) { ++n; s += v; q += v * v; } double m() const { return s / n; } double e() const { return std::sqrt((q / n - m() * m()) / n); } };
struct Tally {
  double ev[kTiles + 1] = {}, enter[kTiles + 1] = {};
  Mean dep[kTiles + 1], in[kTiles + 1], x2, y2, steps_ev;
  long long steps = 0, air_steps = 0, asked = 0, too_long = 0, too_short = 0; double st = 0; bool crossed = false;
  void step(int from, int to, double edep, double, double x, double y, bool primary) {
    ++steps; ++st; air_steps += from == 0;
    ev[from] += edep;
    if (from == 0 && to > 0) { enter[to] += 1; if (primary && !crossed) { crossed = true; x2.add(x * x); y2.add(y * y); } }
  }
  /// @p g4 and @p truth: is the track too far from every face for its displacement to matter?
  void decided(bool g4, bool truth) { ++asked; too_long += g4 && !truth; too_short += !g4 && truth; }
  void end() { for (int i = 0; i <= kTiles; ++i) { dep[i].add(ev[i]); in[i].add(enter[i]); ev[i] = enter[i] = 0; } steps_ev.add(st); st = 0; crossed = false; }
  void print(const char* who) const {
    std::printf("%s events %.0f steps %lld in air %lld, asked in air away from a face %lld, safety too long %lld, too short %lld\n", who, dep[0].n, steps, air_steps, asked, too_long, too_short);
    for (int i = 0; i <= kTiles; ++i) { std::printf("RES dep%d %.8g %.3g\n", i, dep[i].m(), dep[i].e()); }
    for (int i = 1; i <= kTiles; ++i) { std::printf("RES in%d %.8g %.3g\n", i, in[i].m(), in[i].e()); }
    std::printf("RES x2 %.8g %.3g\nRES y2 %.8g %.3g\nRES steps %.8g %.3g\n", x2.m(), x2.e(), y2.m(), y2.e(), steps_ev.m(), steps_ev.e());
  }
};
}  // namespace air
