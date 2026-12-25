// The analysis manager against Geant4 11.1.1: the programs of ref/analysis/analysis.inc are run here, each as a process of its own, and what they print and every file they
// leave behind is compared with that of the same programs there, line by line (docs/RISK.md V1204). Host only.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "g4/G4AnalysisManager.hh"
#include "g4/G4CsvAnalysisManager.hh"
#include "g4/G4StateManager.hh"
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4UImanager.hh"
namespace g4gpu::host {  // no run is made here, and no engine linked
template <typename R, typename H>
void TransportEngine<R, H>::Upload(const g4::FlatScene&, int, int) {}
template <typename R, typename H>
RunStats TransportEngine<R, H>::BeamOn(int, const Primary<R>*, unsigned long long, std::vector<double>&, std::vector<double>&, vis::TrajectoryBuffer, EventSink*, long long) { return {}; }
template <typename R, typename H>
void TransportEngine<R, H>::Free() {}
template class TransportEngine<double, G4StepHook>;
}  // namespace g4gpu::host

#include "../ref/analysis/analysis.inc"

namespace {
/// What is not here must end the program by name, before a run has computed anything.
const analysis_cases::Case kNotHere[] = {
    {"root_file", [] { G4AnalysisManager::Instance()->OpenFile("x.root"); }},
    {"root_type", [] { G4AnalysisManager::Instance()->SetDefaultFileType("root"); G4AnalysisManager::Instance()->OpenFile("x"); }},
    {"xml_object", [] {
       auto* a = G4AnalysisManager::Instance();
       a->CreateH1("a", "one", 2, 0., 1.);
       a->SetH1FileName(0, "x.xml");
     }},
    {"plotting", [] {
       auto* a = G4AnalysisManager::Instance();
       a->CreateH1("a", "one", 2, 0., 1.);
       a->SetH1Plotting(0, true);
     }},
    {"plot", [] { G4AnalysisManager::Instance()->Plot(); }}};
}  // namespace

int main(int argc, char** argv) {
  if (argc > 1) {
    for (const auto& c : kNotHere) {
      if (std::string(c.name) == argv[1]) {
        c.run();
        return 0;
      }
    }
    return analysis_cases::one(argv[1]);
  }
  namespace fs = std::filesystem;
  const std::string self = fs::absolute(argv[0]).string();
  const fs::path dir = fs::absolute(fs::path(argv[0])).parent_path() / "test_analysis_out";
  std::vector<std::string> mine, theirs;
  analysis_cases::all(self, dir, [&mine](const std::string& l) { 
    if (l.compare(0, 6, "***** ") != 0 && l.compare(0, 16, "unknown command:") != 0) { mine.push_back(l); }  // a refused command is explained here by whoever gives it, there only by a session
  });
  std::ifstream in("ref/analysis/g4_analysis.txt");
  for (std::string l; std::getline(in, l);) {
    if (!l.empty() && l.back() == '\r') { l.pop_back(); }
    theirs.push_back(l);
  }
  // Case by case, so that a line too many in one does not shift those of the next.
  int fails = theirs.empty();
  const auto split = [](const std::vector<std::string>& all) {
    std::vector<std::vector<std::string>> by;
    for (const std::string& l : all) {
      if (by.empty() || l.compare(0, 2, "@ ") == 0) { by.emplace_back(); }
      by.back().push_back(l);
    }
    return by;
  };
  const auto a = split(mine), b = split(theirs);
  if (a.size() != b.size()) {
    std::printf("  FAIL %zu cases, 11.1.1 has %zu\n", a.size(), b.size());
    ++fails;
  }
  for (std::size_t c = 0; c < (std::min)(a.size(), b.size()); ++c) {
    int shown = 0;
    for (std::size_t i = 0; i < (std::max)(a[c].size(), b[c].size()); ++i) {
      const std::string m = i < a[c].size() ? a[c][i] : "(nothing)", t = i < b[c].size() ? b[c][i] : "(nothing)";
      if (m == t) { continue; }
      if (++shown <= 5) { std::printf("  FAIL %s line %zu\n       here   %s\n       11.1.1 %s\n", a[c][0].c_str(), i, m.c_str(), t.c_str()); }
      ++fails;
    }
  }
  std::printf("%zu cases, %zu lines compared\n", a.size(), mine.size());

  for (const auto& c : kNotHere) {
    const fs::path out = dir / (std::string(c.name) + ".txt");
    const int code = std::system(("\"\"" + self + "\" " + c.name + " >\"" + out.string() + "\" 2>&1\"").c_str());
    std::ifstream f(out);
    const std::string said((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (code == 0 || said.find("csv") == std::string::npos) {
      std::printf("  FAIL %s was not refused, or without a way out: code %d, %s\n", c.name, code, said.c_str());
      ++fails;
    }
  }
  std::printf(fails == 0 ? "test_analysis: OK\n" : "test_analysis: %d FAILED\n", fails);
  return fails == 0 ? 0 : 1;
}
