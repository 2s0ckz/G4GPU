// What a run says about itself at its end (docs/RISK.md V1058): the tracks whose bremsstrahlung and pair production this
// port leaves out, the loss tables it used, and the names of the particles it has no species for.
//
//   1. note_missing_radiative counts a track once, on its first step, above the threshold, and keeps the highest energy
//   2. the thresholds are where the missing share of the energy loss is 0.1%, and the share rises from there on
//      and the share is Geant4's own (ref/oracle/hadron_losses.csv, `loss_tables.exe <file> share` of ref/settings)
//   3. the lines, read back
//   4. the loss tables' line comes for exactly the species whose tables or rates differ between the two choices
//   5. every particle of the running QBBC without a species here has a name of its own among the refusals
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

  // 1 and 3
  MissingRadiative r{};
  for (double& f : r.from) { f = 5000; }
  constexpr ParticleType pi = ParticleType::kPionMinus;
  note_missing_radiative<pi>(&r, 0u, 4999.0);
  note_missing_radiative<pi>(&r, 0u, 1e5);
  note_missing_radiative<pi>(&r, 1u, 2e5);  // a later step
  note_missing_radiative<pi>(&r, 0u, 6000.0);
  note_missing_radiative<ParticleType::kMuonMinus>(&r, 0u, 1e6);  // has both processes
  note_missing_radiative<ParticleType::kAlpha>(&r, 0u, 1e6);      // Geant4 gives it neither
  note_missing_radiative<pi>(nullptr, 0u, 1e6);
  check(r.count[1] == 2, "two pi- began above the threshold");
  check(r.count[0] + r.count[2] + r.count[3] + r.count[4] + r.count[5] == 0, "nothing else counted");
  const std::string line = printed([&](std::FILE* f) { host::print_missing_radiative<real_t>(r, mats, data::kNumMaterials, f); });
  std::printf("%s", line.c_str());
  check(line.rfind("missing energy loss: 2 pi- began above 5 GeV, the highest at 100 GeV: the energy loss of these tracks is up to ", 0) == 0
            && line.find('\n') == line.size() - 1, "one line with the species, the count and the energy");
  check(printed([&](std::FILE* f) { host::print_missing_radiative<real_t>(MissingRadiative{}, mats, data::kNumMaterials, f); }).empty(),
        "no line without such a track");

  // 2
  const MissingRadiative t = host::make_missing_radiative<real_t>(mats, data::kNumMaterials);
  for (int i = 0; i < kMissingRadiativeRows; ++i) {
    const ParticleType p = kMissingRadiativeType[i];
    check(missing_radiative_row(p) == i, "row of its own type");
    const double at = host::missing_radiative_share<real_t>(mats, data::kNumMaterials, p, t.from[i]);
    std::printf("%-7s above %7.3g GeV; share there %.5f%%, at 100 GeV %.3f%%, at 1 TeV %.2f%%\n", particle_name(p), t.from[i] / 1000,
                100 * at, 100 * host::missing_radiative_share<real_t>(mats, data::kNumMaterials, p, 1e5),
                100 * host::missing_radiative_share<real_t>(mats, data::kNumMaterials, p, 1e6));
    check(std::fabs(at - 1e-3) < 1e-5, std::string("0.1% at the threshold of ") + particle_name(p));
    double before = 0;
    for (double e = 100; e < 1.01e8; e *= std::pow(10.0, 0.25)) {
      const double s = host::missing_radiative_share<real_t>(mats, data::kNumMaterials, p, e);
      check(s >= before, std::string("the share falls with energy: ") + particle_name(p) + " " + std::to_string(e));
      before = s;
    }
  }

  {
    std::ifstream f("ref/oracle/hadron_losses.csv");
    int n = 0;
    double worst = 0;
    for (std::string s; std::getline(f, s);) {
      char pn[32], mn[64];
      double e, ion, brems, pair;
      if (std::sscanf(s.c_str(), "%31[^,],%63[^,],%lf,%lf,%lf,%lf", pn, mn, &e, &ion, &brems, &pair) != 6) { continue; }
      const int m = std::strcmp(mn, "G4_WATER") == 0 ? data::kWater : std::strcmp(mn, "G4_AIR") == 0 ? data::kAir : data::kBoneCompact;
      for (int i = 0; i < kMissingRadiativeRows; ++i) {
        if (std::strcmp(particle_name(kMissingRadiativeType[i]), pn) != 0) { continue; }
        const double ours = host::missing_radiative_share<real_t>(mats + m, 1, kMissingRadiativeType[i], e);
        worst = std::max(worst, std::fabs(ours / ((brems + pair) / (ion + brems + pair)) - 1));
        ++n;
      }
    }
    std::printf("the share against Geant4's in %d places: worst %.2g\n", n, worst);
    check(n == 108 && worst < 2e-3, "the share is Geant4's");
  }

  // 4: against the tables themselves, not against the function's own rule
  auto old_t = std::make_unique<em::HadronRangeTable<real_t>>();
  auto new_t = std::make_unique<em::HadronRangeTable<real_t>>();
  static em::ShellTables<real_t> shell;
  em::build_shell_tables(shell);
  std::vector<real_t> cuts;
  for (const auto& m : mats) { cuts.push_back(m.cut_electron); }
  em::loss_tables_choice() = em::LossTables::k11_1_1;
  em::build_hadron_range_table<real_t>(mats, cuts.data(), *old_t, &shell, data::kNumMaterials);
  em::loss_tables_choice() = em::LossTables::kRepaired;
  em::build_hadron_range_table<real_t>(mats, cuts.data(), *new_t, &shell, data::kNumMaterials);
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
      differ = differ || q == ParticleType::kMuonPlus
               || std::memcmp(old_t->range_d2[h], new_t->range_d2[h], sizeof old_t->range_d2[h]) != 0;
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

  // 5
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
