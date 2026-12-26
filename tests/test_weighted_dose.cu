// The dose of a source with weights and its error, on the card, against a running Geant4 11.1.1 (docs/RISK.md V1202).
//
// The set-up is ref/weights/weights.inc, which both programs compile: photons of E^-2.7 on a box of water, drawn from the spectrum and drawn evenly in log(E) with
// weights. The two must give the same dose, here as there; the error of the second is another one; and the energy that a stepping action adds up has no weight in it.
//
// test_weighted_dose [events] [seed]
#include <cuda_runtime.h>

#include <fstream>
#include <map>
#include <sstream>
#include <vector>

#include "g4/G4Event.hh"
#include "g4/G4GeneralParticleSource.hh"
#include "g4/G4MultiFunctionalDetector.hh"
#include "g4/G4NistManager.hh"
#include "g4/G4PSDoseDeposit.hh"
#include "g4/G4RunManager.hh"
#include "g4/G4SDManager.hh"
#include "g4/G4Solids.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4UImanager.hh"
#include "g4/G4UserActions.hh"
#include "g4/QBBC.hh"
#include "../ref/weights/weights.inc"

namespace {
class Event : public G4UserEventAction {
 public:
  void BeginOfEventAction(const G4Event*) override { weighted::sums().event = 0; }
  void EndOfEventAction(const G4Event*) override {
    auto& s = weighted::sums();
    s.plain += s.event;
    s.plain_sq += s.event * s.event;
  }
};
struct Value {
  double mean = 0, error = 0, n = 0;
};
/// The runs of the reference put together: one seed after the other.
std::map<std::string, Value> reference(const char* path) {
  std::map<std::string, std::vector<Value>> all;
  std::ifstream in(path);
  std::string line, run;
  double n = 0;
  while (std::getline(in, line)) {
    if (const auto at = line.find(" events"); at != std::string::npos) {
      run = line.substr(0, line.find(','));
      n = std::atof(line.c_str() + line.find(',') + 1);
      continue;
    }
    const auto open = line.find(") ");
    if (run.empty() || open == std::string::npos) { continue; }
    Value v;
    std::istringstream(line.substr(open + 2)) >> v.mean >> v.error;
    v.n = n;
    all[run + ", " + line.substr(0, open + 1)].push_back(v);
  }
  std::map<std::string, Value> out;
  for (const auto& [name, runs] : all) {
    Value& t = out[name];
    double var = 0;
    for (const Value& v : runs) {
      t.n += v.n;
      t.mean += v.mean * v.n;
      var += v.error * v.error * v.n * v.n;
    }
    t.mean /= t.n;
    t.error = std::sqrt(var) / t.n;
  }
  return out;
}
int g_fails = 0;
void compare(const std::map<std::string, Value>& ref, const std::string& name, double n, double sum, double sq) {
  const auto it = ref.find(name);
  if (it == ref.end()) {
    std::printf("  FAIL no reference for %s\n", name.c_str());
    ++g_fails;
    return;
  }
  const Value& g = it->second;
  const double mean = sum / n, error = std::sqrt((sq / n - mean * mean) / (n - 1));
  const double sigma = (mean - g.mean) / std::sqrt(error * error + g.error * g.error);
  const double spread = error * std::sqrt(n) / (g.error * std::sqrt(g.n));  // of single events
  const bool ok = std::fabs(sigma) < 4 && std::fabs(spread - 1) < 0.02;
  std::printf("  %-62s %.6g +- %.2g, Geant4 %.6g +- %.2g: %+.2f sigma, %+.2f %%; spread of the events %.4f of Geant4's%s\n", name.c_str(), mean, error, g.mean, g.error, sigma, 100 * (mean / g.mean - 1), spread,
              ok ? "" : "  FAIL");
  g_fails += !ok;
}
}  // namespace

int main(int argc, char** argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : 4000000;
  _putenv_s("G4GPU_LOSS_TABLES", "11.1.1");  // Geant4 as released is the other side (V1057)
  _putenv_s("G4GPU_STEP_RANGE", "11.1.1");  // and its steps (V1245)
  const auto ref = reference("ref/weights/g4_weights.txt");
  G4Random::setTheSeed(argc > 2 ? std::atol(argv[2]) : 1);
  G4RunManager rm;
  auto* const detector = new weighted::Detector;
  rm.SetUserInitialization(detector);
  rm.SetUserInitialization(new QBBC(0));
  rm.SetUserAction(new weighted::Source);
  rm.SetUserAction(new weighted::Step);
  rm.SetUserAction(new Event);
  rm.Initialize();
  for (const bool biased : {false, true}) {
    for (const char* const* c = weighted::commands(biased); *c != nullptr; ++c) {
      if (G4UImanager::GetUIpointer()->ApplyCommand(*c) != 0) {
        std::printf("FAIL %s refused\n", *c);
        return 2;
      }
    }
    weighted::sums() = {};
    rm.BeamOn(n);
    const std::string run = biased ? "with weights" : "drawn from the spectrum";
    compare(ref, run + ", dose (Gy)", n, detector->scorer->total, detector->scorer->total_sq);
    compare(ref, run + ", energy without weights (MeV)", n, weighted::sums().plain, weighted::sums().plain_sq);
  }
  std::printf(g_fails == 0 ? "test_weighted_dose: OK\n" : "test_weighted_dose: %d FAILED\n", g_fails);
  return g_fails == 0 ? 0 : 1;
}
