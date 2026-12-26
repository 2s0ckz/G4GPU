// What a run says about itself at its end (docs/RISK.md V1058): the loss tables it used, and the names of the particles it has no species for.
//
//   1. the loss tables' line comes for exactly the species whose tables or rates differ between the two choices
//   3. half spheres are named where the scene has one, and with the choice they were made with (docs/RISK.md V1274)
//   2. every particle of the running QBBC without a species here has a name of its own among the refusals
//      (ref/oracle/settings_11.1.1.txt, the PDG codes from decay_applicable.csv)
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "data/materials.cuh"
#include "host/run_notices.cuh"
#include "physics/em/hadron_lambda.cuh"
#include "physics/hadronic/wiring.cuh"

using namespace g4gpu;
using real_t = double;

namespace {
int g_fails = 0;
void check(bool ok, const std::string& what) {
  if (!ok) {
    ++g_fails;
    std::printf("FAIL %s\n", what.c_str());
  }
}

template <typename F>
std::string printed(F f) {
  std::FILE* t = std::tmpfile();
  f(t);
  std::rewind(t);
  std::string s;
  for (int c; (c = std::fgetc(t)) != EOF;) { s += static_cast<char>(c); }
  std::fclose(t);
  return s;
}
}  // namespace

int main() {
  static data::Material<real_t> mats[data::kNumMaterials];
  data::build_b1_materials<real_t>(mats);

  // 3
  {
    const auto sphere = [](double start, double delta, double released) {
      geom::Solid<real_t> s{};
      s.type = geom::SolidType::kSphere;
      s.p[1] = 30; s.p[3] = 6.283185307179586; s.p[4] = start; s.p[5] = delta; s.p[6] = released;
      return s;
    };
    const double right = 1.5707963267948966;
    const auto says = [&](const std::vector<geom::Solid<real_t>>& v) { return printed([&](std::FILE* t) { host::print_half_spheres(v, t); }); };
    check(says({sphere(0, 2 * right, 0), sphere(0.3, 1.0, 0)}).empty(), "a full sphere and one cut elsewhere are no half spheres");
    check(says({sphere(0, right, 0), sphere(right, right, 0), sphere(0, 1.0, 0)}).find("2 G4Sphere with a theta edge at 90 degrees, met by every particle") != std::string::npos, "two half spheres");
    check(says({sphere(0.2, right - 0.2, 1)}).find("a third of the particles through its flat face: Geant4's fault, not the same particles") != std::string::npos, "one as in 11.1.1");
  }

  // 1: against the tables themselves, not against the function's own rule
  data::HostTable<em::HadronRangeTable<real_t>> old_t(data::kNumMaterials), new_t(data::kNumMaterials);
  static em::ShellTables<real_t> shell;
  em::build_shell_tables(shell);
  std::vector<real_t> cuts;
  for (const auto& m : mats) { cuts.push_back(m.cut_electron); }
  em::loss_tables_choice() = em::LossTables::k11_1_1;
  em::build_hadron_range_table<real_t>(mats, cuts.data(), *old_t, &shell, data::kNumMaterials);
  em::loss_tables_choice() = em::LossTables::kRepaired;
  em::build_hadron_range_table<real_t>(mats, cuts.data(), *new_t, &shell, data::kNumMaterials);
  data::HostTable<em::HadronLambdaTables<real_t>> rates[2] = {data::HostTable<em::HadronLambdaTables<real_t>>(data::kNumMaterials),
                                                              data::HostTable<em::HadronLambdaTables<real_t>>(data::kNumMaterials)};
  for (int k = 0; k < 2; ++k) {
    em::loss_tables_choice() = k == 0 ? em::LossTables::k11_1_1 : em::LossTables::kRepaired;
    check(em::build_hadron_lambda_tables<real_t>(mats, data::kNumMaterials, rates[k]), "the tables of the rates");
  }
  const auto rates_differ = [&](ParticleType q) {
    const int r = em::radiative_row(q);
    bool differ = false;
    for (int m = 0; r >= 0 && m < data::kNumMaterials; ++m) {
      const auto &a = rates[0]->row(m).rad_pair[r], &b = rates[1]->row(m).rad_pair[r];
      differ = differ || std::memcmp(&a, &b, sizeof a) != 0;
    }
    return differ;
  };
  const auto ranges_differ = [&](int h) {
    bool differ = false;
    for (int m = 0; m < data::kNumMaterials; ++m) {
      const auto &a = old_t->row(m).range_d2[h], &b = new_t->row(m).range_d2[h];
      differ = differ || std::memcmp(a, b, sizeof a) != 0;
    }
    return differ;
  };
  std::string named;
  for (int i = 0; i < static_cast<int>(ParticleType::kNumTypes); ++i) {
    const ParticleType p = static_cast<ParticleType>(i);
    const int sp = species_index(p);
    if (sp < 0) { continue; }
    int live[kNumTrackSpecies] = {};
    live[sp] = 1;
    const std::string s = printed([&](std::FILE* f) { host::print_loss_tables<real_t>(live, f); });
    // The strange baryons are counted as one group, so the line comes for the group if one of them differs.
    bool differ = false;
    for (int j = 0; j < static_cast<int>(ParticleType::kNumTypes); ++j) {
      const ParticleType q = static_cast<ParticleType>(j);
      if (species_index(q) != sp || particle_def<real_t>(q).charge == 0 || q == ParticleType::kElectron || q == ParticleType::kPositron) { continue; }
      const int h = static_cast<int>(em::hadron_species_of<real_t>(q));
      differ = differ || rates_differ(q) || ranges_differ(h);
    }
    check(s.empty() == !differ, std::string("loss tables' line for ") + particle_name(p));
    if (!s.empty()) {
      check(s.find("as repaired in Geant4 11.1.2") != std::string::npos, "says repaired");
      named += std::string(particle_name(p)) + " ";
    }
  }
  std::printf("loss tables' line for: %s\n", named.c_str());
  em::loss_tables_choice() = em::LossTables::k11_1_1;
  int live[kNumTrackSpecies] = {};
  live[species_index(ParticleType::kMuonMinus)] = 7;
  const std::string old_line = printed([&](std::FILE* f) { host::print_loss_tables<real_t>(live, f); });
  std::printf("%s", old_line.c_str());
  check(old_line.find("of Geant4 11.1.1 as released") != std::string::npos, "says 11.1.1");

  // The line about the depth and the steps (V1245): for every charged particle but e- and e+, once.
  for (int i = 0; i < static_cast<int>(ParticleType::kNumTypes); ++i) {
    const ParticleType p = static_cast<ParticleType>(i);
    const int sp = species_index(p);
    if (sp < 0) { continue; }
    bool charged = false;
    for (int j = 0; j < static_cast<int>(ParticleType::kNumTypes); ++j) {
      const ParticleType q = static_cast<ParticleType>(j);
      charged = charged || (species_index(q) == sp && particle_def<real_t>(q).charge != 0 && q != ParticleType::kElectron && q != ParticleType::kPositron);
    }
    int one[kNumTrackSpecies] = {};
    one[sp] = 1;
    for (const auto which : {em::StepRange::kRepaired, em::StepRange::k11_1_1}) {
      em::step_range_choice() = which;
      const std::string s = printed([&](std::FILE* f) { host::print_step_range<real_t>(one, f); });
      check(s.empty() == !charged, std::string("the line about steps for ") + particle_name(p));
      check(s.empty() || (s.find(which == em::StepRange::kRepaired ? "50 points per decade" : "7 points per decade as in Geant4") != std::string::npos && s.find('\n') == s.size() - 1), "says which, once");
    }
  }

  // 2
  // the particles with a process beside Transportation and Decay, as test_settings counts them
  std::set<std::string> with_physics;
  std::ifstream settings("ref/oracle/settings_11.1.1.txt");
  for (std::string s; std::getline(settings, s);) {
    const size_t slash = s.find('/'), end = s.find_first_of(" \t", slash);
    if (slash == std::string::npos || end == std::string::npos || s.find("\tclass\t") == std::string::npos) { continue; }
    const std::string process = s.substr(slash + 1, end - slash - 1);
    if (process != "Transportation" && process != "Decay" && process.find('/') == std::string::npos) { with_physics.insert(s.substr(0, slash)); }
  }
  std::ifstream in("ref/oracle/decay_applicable.csv");
  std::string l;
  int seen = 0, tau = 0, hyper = 0;
  while (std::getline(in, l)) {
    std::vector<std::string> c;
    std::istringstream is(l);
    for (std::string x; std::getline(is, x, ',');) { c.push_back(x); }
    if (c.size() < 2 || c[1].empty() || (c[1][0] != '-' && !std::isdigit(static_cast<unsigned char>(c[1][0])))) { continue; }
    const int pdg = std::atoi(c[1].c_str());
    if (particle_type_of_pdg(pdg) != ParticleType::kNumTypes || pdg == 0 || with_physics.count(c[0]) == 0) { continue; }
    ++seen;
    const auto f = had::unrowed_secondary_refusal(pdg, had::HadronicRefusal::kDecayChannel);
    if (f == had::HadronicRefusal::kDecayChannel) { check(false, "no name of its own: " + c[0] + " " + c[1]); }
    tau += f == had::HadronicRefusal::kTauSecondary;
    hyper += f == had::HadronicRefusal::kHypernucleusSecondary;
    check((f == had::HadronicRefusal::kTauSecondary) == (c[0].rfind("tau", 0) == 0), "tau: " + c[0]);
    check((f == had::HadronicRefusal::kHypernucleusSecondary) == (c[0].find("hyper") != std::string::npos), "hypernucleus: " + c[0]);
  }
  std::printf("%d particles without a species: %d tau, %d hypernuclei\n", seen, tau, hyper);
  check(seen == 46 && tau == 2 && hyper == 6, "the reference lists them");

  std::printf("%s\n", g_fails == 0 ? "PASS" : "FAIL");
  return g_fails == 0 ? 0 : 1;
}
