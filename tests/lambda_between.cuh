// The cross sections of the discrete EM processes as the running QBBC reads them, GetLambda, between the nodes of their
// tables (P52, docs/RISK.md V1061): ref/settings/loss_tables.cc with "lambda", ref/oracle/lambda_between.csv. The files
// of g4tables hold the nodes, and a table right at every node still differs between them if it is not interpolated the way
// Geant4 does it.
#pragma once
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

/// `value(process, particle, material, energy)` in 1/mm, materials as build_b1_materials numbers them; negative: the
/// row is not the caller's. The number of failures; @p expected is how many tables must have been compared.
template <typename F>
int check_lambda_between(const std::string& path, int expected, F value, double limit = 3e-7) {
  std::ifstream f(path);
  std::string line, last;
  std::getline(f, line);
  int tables = 0, fails = 0;
  double worst = 0, at = 0;
  auto close = [&]() {
    if (last.empty()) { return; }
    // The cut of build_b1_materials has nine digits; just above a threshold that is 1.5e-7 of the cross section.
    const bool ok = worst < limit;
    fails += ok ? 0 : 1;
    ++tables;
    if (!ok) { std::printf("FAIL %s between the nodes: %.2e at %.4g MeV\n", last.c_str(), worst, at); }
  };
  while (std::getline(f, line)) {
    std::stringstream s(line);
    std::vector<std::string> c;
    for (std::string x; std::getline(s, x, ',');) { c.push_back(x); }
    if (c.size() != 5) { continue; }
    const int m = c[2] == "G4_AIR" ? 0 : c[2] == "G4_WATER" ? 1 : c[2] == "G4_BONE_COMPACT_ICRU" ? 3 : -1;
    const double e = std::stod(c[3]), g4 = std::stod(c[4]);
    const double v = m < 0 ? -1.0 : value(c[0], c[1], m, e);
    if (v < 0) { continue; }
    const std::string key = c[0] + " " + c[1] + " " + c[2];
    if (key != last) {
      close();
      last = key;
      worst = 0;
    }
    const double d = (g4 != 0) ? std::fabs(v / g4 - 1) : std::fabs(v);
    if (d > worst) {
      worst = d;
      at = e;
    }
  }
  close();
  if (tables != expected) { ++fails; }
  std::printf("%s %s: %d tables of %d read as Geant4 reads them between the nodes\n", fails == 0 ? "pass" : "FAIL",
              path.c_str(), tables - (tables == expected ? fails : fails - 1), expected);
  return fails;
}
