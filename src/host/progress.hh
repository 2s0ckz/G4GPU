// When the two-copy loop may give a window up, and what is lost with it (docs/RISK.md V1033).
//
// Rounds alone say nothing. Fe56 of 10 GeV/n in aluminium had a full pool, 19 of 20 steps were put off for want of room, and after 20,000 rounds
// 4,845,801 tracks that nothing was wrong with were left behind: 135 pGy for 298, printed with an error of 0.2% (V1094). So the bound is only the
// round from which the tracks are LOOKED AT, on the host and for nothing before it, and the window goes on for as long as one of them gets anywhere.
// A track gets nowhere by the seats' rule (V1032): the same energy to the last bit, and no farther off than two of the navigator's pushes a step.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "core/particle.cuh"

namespace g4gpu::host {

/// Where a live track is, for the comparison of two looks.
struct Place {
  int event = 0;
  std::uint32_t key = 0, step = 0;
  double ekin = 0, x = 0, y = 0, z = 0;
};

class Progress {
 public:
  explicit Progress(int bound = 20000) : bound_(std::max(bound, 2)) {}

  /// Is this one of the rounds to look in? `since` is the round of the window's last seeding: whatever is seeded has its rounds before it.
  bool due(int round, int since) {
    if (since != since_) {
      since_ = since;
      gap_ = std::max(1, bound_ / 20);
      next_ = since + bound_ - gap_;
      before_.clear();
    }
    return round >= next_;
  }

  /// `now` is every live track; the reactions that wait and the events that are not seeded yet are not in it. True: no track that is left gets
  /// anywhere, the window is over. Tracks that were put off, or took so few steps that standing still may be a passage through faces, decide nothing
  /// by themselves; but when for a whole bound of rounds nothing but such tracks is there, those that stand hold up the others for ever.
  bool over(int round, std::vector<Place>&& now) {
    const auto less = [](const Place& a, const Place& b) { return a.event != b.event ? a.event < b.event : a.key < b.key; };
    std::sort(now.begin(), now.end(), less);
    bool moved = before_.empty();
    std::size_t open = 0;
    for (std::size_t i = 0; i < now.size() && !moved; ++i) {
      const auto [from, to] = std::equal_range(before_.begin(), before_.end(), now[i], less);
      if (from == to) { moved = true; }  // made since the last look
      for (auto b = from; b != to && !moved; ++b) {
        if (now[i].step <= b->step) { ++open; continue; }
        moved = got_somewhere(*b, now[i]);
        if (now[i].step <= b->step + 100) { ++open; }
      }
    }
    if (!moved && (open == 0 || round - looked_ >= bound_)) { return true; }
    // A look that finds a track on its way keeps the newer places, and the next one comes later: a run of a million rounds has some fifty.
    if (moved) {
      before_.swap(now);
      looked_ = round;
    }
    next_ = round + gap_;
    gap_ = std::min(2 * gap_, bound_);
    return false;
  }

  static bool got_somewhere(const Place& from, const Place& to) {
    if (from.ekin != to.ekin) { return true; }
    const double x = to.x - from.x, y = to.y - from.y, z = to.z - from.z;
    return std::sqrt(x * x + y * y + z * z) > 2e-7 * static_cast<double>(to.step - from.step);
  }

  const std::vector<Place>& before() const { return before_; }

  /// Whether to tell the user that the window is still on its way: when the bound is passed, and then after 1, 2, 4 minutes and so on, at least every
  /// half hour. Without a word a run of hours looks like one that hangs.
  bool speak(int round, int since) {
    if (round - since < bound_) { return false; }
    const auto now = std::chrono::steady_clock::now();
    if (spoke_since_ == since && now < speak_at_) { return false; }
    wait_ = spoke_since_ == since ? std::min(2 * wait_, 30) : 1;
    spoke_since_ = since;
    speak_at_ = now + std::chrono::minutes(wait_);
    return true;
  }

 private:
  int bound_, since_ = -1, gap_ = 1, next_ = 0, looked_ = 0;
  std::vector<Place> before_;
  int spoke_since_ = -1, wait_ = 1;  // minutes
  std::chrono::steady_clock::time_point speak_at_;
};

/// What a track of this kind can still give to a dose: its kinetic energy, twice the mass of an antiparticle, which it sets free with its partner, and
/// the mass of a meson or a muon, which decays or is captured, and a hyperon's above a nucleon's. An upper bound: a lost track is weighed with it, so it must not be too small.
inline double available_energy(ParticleType p, double ekin) {
  const double m = particle_def<double>(p).mass;
  switch (p) {
    case ParticleType::kPositron: case ParticleType::kAntiProton: case ParticleType::kAntiNeutron: case ParticleType::kAntiDeuteron: case ParticleType::kAntiTriton:
    case ParticleType::kAntiHe3: case ParticleType::kAntiAlpha: case ParticleType::kAntiLambda: case ParticleType::kAntiSigmaPlus: case ParticleType::kAntiSigmaZero:
    case ParticleType::kAntiSigmaMinus: case ParticleType::kAntiXiZero: case ParticleType::kAntiXiMinus: case ParticleType::kAntiOmegaMinus:
      return ekin + 2 * m;
    case ParticleType::kMuonMinus: case ParticleType::kMuonPlus: case ParticleType::kPionPlus: case ParticleType::kPionMinus: case ParticleType::kPiZero:
    case ParticleType::kKaonPlus: case ParticleType::kKaonMinus: case ParticleType::kKaonZeroLong: case ParticleType::kKaonZeroShort: case ParticleType::kEta:
    case ParticleType::kEtaPrime:
      return ekin + m;
    // Of a hyperon only what it has above a nucleon: that is what its decays set free.
    case ParticleType::kLambda: case ParticleType::kSigmaPlus: case ParticleType::kSigmaZero: case ParticleType::kSigmaMinus: case ParticleType::kXiZero:
    case ParticleType::kXiMinus: case ParticleType::kOmegaMinus:
      return ekin + m - particle_def<double>(ParticleType::kProton).mass;
    default:
      return ekin;
  }
}

/// More than this share of the beam's energy given up, and the run has no dose. The error bar cannot warn: it is the scatter of what was scored.
inline constexpr double kMostGivenUp = 1e-5;

/// A test's: the bound, and the round in which a window is given up whatever its tracks do.
inline int test_rounds(const char* name, int otherwise) {
  const char* v = std::getenv(name);
  return (v != nullptr && v[0] != '\0') ? std::atoi(v) : otherwise;
}

}  // namespace g4gpu::host
