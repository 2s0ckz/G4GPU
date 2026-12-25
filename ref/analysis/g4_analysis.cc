#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include "G4AnalysisManager.hh"
#include "G4CsvAnalysisManager.hh"
#include "G4StateManager.hh"
#include "G4SystemOfUnits.hh"
#include "G4UImanager.hh"
#include "G4VExceptionHandler.hh"
#include "analysis.inc"
int main(int argc, char** argv) {
  if (argc > 1) { return analysis_cases::one(argv[1]); }
  analysis_cases::all(std::filesystem::absolute(argv[0]).string(), "g4_analysis_out", [](const std::string& l) { std::printf("%s\n", l.c_str()); });
  return 0;
}
