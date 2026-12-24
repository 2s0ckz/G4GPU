// How a step ends for a stepping action, in the port and in the recordings of the running Geant4 (docs/RISK.md V1075): the status of the step,
// the status of the track, and the step at rest after a stop. Shared by the replays of whole steps.
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "core/step_hook.cuh"
#include "core/step_report.cuh"
#include "geometry/navigator.cuh"

namespace step_ends {
using namespace g4gpu;

/// Whether a step that ended with `mine` in `volume` ended as Geant4's with `g4`, a G4StepStatus: 0 the world's face, 1 a face, 2 at
/// rest, 3 the loss or scattering, 4 an interaction.
inline bool same_status(StepStatus mine, int volume, int g4) {
  if (g4 == 0) { return mine == StepStatus::fGeomBoundary && volume == geom::kOutsideWorld; }  // the kernel makes it fWorldBoundary
  if (volume == geom::kOutsideWorld) { return false; }
  return mine == (g4 == 1 ? StepStatus::fGeomBoundary : g4 == 2 ? StepStatus::fAtRestDoItProc
                  : g4 == 3 ? StepStatus::fAlongStepDoItProc : StepStatus::fPostStepDoItProc);
}

/// Geant4's G4TrackStatus 0, 1 and 2 are fAlive, fStopButAlive and fStopAndKill, and so are the port's.
template <typename real_t>
bool same_track_status(bool alive, real_t ekin, int g4) { return static_cast<int>(status_after_step(alive, ekin)) == g4; }

/// Of one species, the step at rest that Geant4 took after every stop: ref/oracle/stops.csv, by ref/settings/stops.cc.
struct Rest {
  std::string process = "none";
  bool made = false, wait = false;
};
inline std::map<std::string, Rest> read_rests(const char* path = "ref/oracle/stops.csv") {
  std::map<std::string, Rest> all;
  std::ifstream in(path);
  std::string line;
  std::getline(in, line);
  while (std::getline(in, line)) {
    std::vector<std::string> f;
    std::stringstream ss(line);
    for (std::string c; std::getline(ss, c, ',');) { f.push_back(c); }
    if (f.size() < 19 || f[0] != "0") { continue; }
    Rest& r = all[f[1]];
    // Whatever stopped it, fStopButAlive is followed by a step at rest and nothing else is; that step is always the same one.
    const bool stopped = f[4] == "1", rested = f[7] != "none";
    if (stopped != rested || (rested && (f[8] != "2" || f[9] != "2" || f[10] != "1" || f[11] != "1" || f[13] != "0" || f[15] != "1"))) {
      std::printf("FAIL: %s has a row that is not understood: %s\n", path, line.c_str());
      std::exit(1);
    }
    if (rested) { r = Rest{f[7], f[12] == "1", f[14] == "1"}; }
  }
  if (all.empty()) { std::printf("FAIL: no %s\n", path); std::exit(1); }
  return all;
}

/// What the pool asks of a track that waits there without energy: +0 and not -0, for the captain of an event is chosen by the bits of the
/// energy, and every number finite, or the check of V1121 ends the run.
template <typename real_t>
const char* unfit_to_wait(const TrackState<real_t>& p) {
  if (p.ekin != real_t(0) || std::signbit(p.ekin)) { return "stopped: the energy is not +0"; }
  const real_t all[] = {p.pos.x, p.pos.y, p.pos.z, p.dir.x, p.dir.y, p.dir.z, p.global_time, p.local_time, p.proper_time, p.track_length};
  for (const real_t x : all) {
    if (!std::isfinite(x)) { return "stopped: a number is not finite"; }
  }
  return nullptr;
}

/// The port's step at rest against that one: status, length, deposit, process, whether it made or queued something, whether the clock
/// moved, and that the track ends.
template <typename real_t>
const char* rest_differs(const Rest& want, const StepReport<real_t>& r, bool alive, bool queued, unsigned int made, real_t deposit) {
  const bool capture = want.process.find("CaptureAtRest") != std::string::npos;
  if (alive) { return "at rest: lives on"; }
  if (r.status != StepStatus::fAtRestDoItProc) { return "at rest: status"; }
  if (r.true_length != real_t(0) || deposit != real_t(0)) { return "at rest: length or deposit"; }
  if (r.process != (capture ? ProcessId::fHadronAtRest : want.process == "annihil" ? ProcessId::fAnnihilation : ProcessId::fDecay)) { return "at rest: process"; }
  if (queued != capture) { return "at rest: handed over"; }
  if (!capture && (made > 0u) != want.made) { return "at rest: products"; }
  if ((r.rest_time > real_t(0)) != want.wait) { return "at rest: wait"; }
  return nullptr;
}
}  // namespace step_ends
