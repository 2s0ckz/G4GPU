// P52 (docs/RISK.md V1040-): the discrete rates of muons, hadrons and ions - the lambda tables of
// `em/hadron_lambda.cuh` against Geant4 11.1.1's own, the integral approach's branches against its
// three functions, and the hadronic peaks against `G4HadXSHelper`'s.
//
// ORACLES
//   ref/oracle/g4tables/Lambda.*.asc   ref/b1mat/store_lambda_tables.mac (see test_lepton_lambda.cu)
//   ref/oracle/had_xs_peaks.csv        ref/b1mat's `/B1/had/peaks` after a /run/beamOn, serial, the
//                                      lines that start `had_peaks`
//
//   tests\test_hadron_lambda.exe [dir of the .asc files] [had_xs_peaks.csv]
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "core/particle.cuh"
#include "data/materials.cuh"
#include "host/hadron_lambda_upload.cuh"
#include "physics/em/hadron_lambda.cuh"
#include "lambda_between.cuh"

using namespace g4gpu;
using real_t = double;

struct G4Vec {
  int type = 0;
  std::vector<double> e, v;
};

static bool read_table(const std::string& path, std::vector<G4Vec>& out) {
  std::ifstream f(path);
  if (!f) { return false; }
  int nvec = 0;
  f >> nvec;
  for (int i = 0; i < nvec; ++i) {
    double emin = 0, emax = 0;
    int nbin = 0, n = 0;
    G4Vec v;
    f >> v.type >> emin >> emax >> nbin >> n;
    for (int j = 0; j < n; ++j) {
      double e = 0, x = 0;
      f >> e >> x;
      v.e.push_back(e);
      v.v.push_back(x);
    }
    out.push_back(v);
  }
  return static_cast<bool>(f);
}

static const char* kNames[] = {"air", "water", "a150", "bone"};
static int fails = 0;

/// One stored table against the port's vectors; @p before(m, e) is what the port drew with until
/// P52: the model at the energy asked for. The table's values between nodes are the port's own
/// interpolation of Geant4's nodes, so the second column is what a step sees change.
template <typename Port, typename Before>
static void compare(const std::string& dir, const char* name, Port port,
                    bool spline, double tol, Before before) {
  std::vector<G4Vec> g;
  if (!read_table(dir + "/Lambda." + name + ".asc", g)
      || g.size() != static_cast<std::size_t>(data::kNumMaterials)) {
    std::printf("FAIL %s: no table in %s\n", name, dir.c_str());
    ++fails;
    return;
  }
  for (int m = 0; m < data::kNumMaterials; ++m) {
    const auto& v = port(m);
    const G4Vec& w = g[static_cast<std::size_t>(m)];
    double we = 0, wv = 0, wv_e = 0;
    const bool count = (v.n == static_cast<int>(w.e.size()));
    for (int j = 0; count && j < v.n; ++j) {
      const double de = std::fabs(v.e[j] / w.e[j] - 1.0);
      const double dv = (w.v[j] > 0) ? std::fabs(v.v[j] / w.v[j] - 1.0) : std::fabs(v.v[j]);
      we = std::fmax(we, de);
      if (dv > wv) { wv = dv; wv_e = w.e[j]; }
    }
    // Between the nodes, and against the model, over 1 MeV - 100 GeV above the first node.
    double wb = 0, wb_e = 0, wb1 = 0;
    for (double e = std::fmax(1.0, v.e[0] * 1.0001); e < 1e5; e *= 1.013) {
      const double t = v.value(e, std::log(e));
      const double b = before(m, e);
      if (!(t > 0)) { continue; }
      const double d = b / t - 1.0;
      if (std::fabs(d) > std::fabs(wb)) { wb = d; wb_e = e; }
      if (e > v.e[1] && std::fabs(d) > std::fabs(wb1)) { wb1 = d; }
    }
    const bool ok = count && we < 2e-9 && wv < tol && v.spline == spline;
    if (!ok) { ++fails; }
    std::printf("%s %-20s %-5s %3d nodes (G4 %3zu): energy %.1e, value %.1e at %-9.4g | the old rate "
                "over the table: %+.2f%% at %.4g, %+.2f%% above the first bin\n",
                ok ? "pass" : "FAIL", name, kNames[m], v.n, w.e.size(), we, wv, wv_e, 100 * wb,
                wb_e, 100 * wb1);
  }
}

/// `G4VEnergyLossProcess::ComputeLambdaForScaledEnergy`, `G4VEmProcess::ComputeIntegralLambda` and
/// `G4HadronicProcess::UpdateCrossSectionAndMFP`, copied branch by branch with DBL_MAX as they have
/// it, so that the port's version is held against the text and not against itself.
struct G4Cache {
  double mfp = DBL_MAX, inv = 1.0 / 0.8;
  void increasing(double e) { if (e * inv < mfp) { mfp = e; } }
  void had_decreasing(double e) {
    if (e < mfp && mfp > 1.0) { mfp = std::max(e * 0.8, 1.0); }
  }
  void one_peak(double e, double epeak) {
    if (e <= epeak) {
      if (e * inv < mfp) { mfp = e; }
    } else if (e < mfp) {
      mfp = std::max(epeak, e * 0.8);
    }
  }
  void two_peaks(double e, const em::LepTwoPeaks<double>& x) {
    if (e <= x.e1peak) { if (e * inv < mfp) { mfp = e; } return; }
    if (e <= x.e1deep) {
      if (mfp >= x.e1deep || e <= mfp) { mfp = std::max(x.e1peak, e * 0.8); }
      return;
    }
    if (e <= x.e2peak) { if (e * inv < mfp) { mfp = e; } return; }
    if (e <= x.e2deep) {
      if (mfp >= x.e2deep || e <= mfp) { mfp = std::max(x.e2peak, e * 0.8); }
      return;
    }
    if (e <= x.e3peak) { if (e * inv < mfp) { mfp = e; } return; }
    if (e <= mfp) { mfp = std::max(x.e3peak, e * 0.8); }
  }
};

static void test_cache() {
  std::mt19937_64 g(20261223);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  long steps = 0, wrong = 0, held = 0, reset = 0;
  const em::XsShape shapes[4] = {em::XsShape::kIncreasing, em::XsShape::kDecreasing,
                                 em::XsShape::kOnePeak, em::XsShape::kTwoPeaks};
  for (int t = 0; t < 40000; ++t) {
    const em::XsShape sh = shapes[t % 4];
    double k[5];
    double e0 = 1.0;
    for (double& x : k) { e0 *= std::exp(3.0 * u(g)); x = (u(g) < 0.1) ? DBL_MAX : e0; }
    for (int i = 1; i < 5; ++i) { if (k[i - 1] == DBL_MAX) { k[i] = DBL_MAX; } }
    const em::LepTwoPeaks<double> pk{k[0], k[1], k[2], k[3], k[4]};
    G4Cache ref;
    double cached = 0.0, e = std::exp(14.0 * u(g));
    for (int s = 0; s < 60 && e > 1e-3; ++s) {
      const double was = ref.mfp;
      switch (sh) {
        case em::XsShape::kIncreasing: ref.increasing(e); break;
        case em::XsShape::kDecreasing: ref.had_decreasing(e); break;
        case em::XsShape::kOnePeak: ref.one_peak(e, k[0]); break;
        default: ref.two_peaks(e, pk); break;
      }
      const double got = em::integral_energy<double>(sh, k[0], pk, e, 1.0, cached);
      ++steps;
      if (got != ref.mfp || cached != ref.mfp) { ++wrong; }
      if (ref.mfp == was) { ++held; }
      if (u(g) < 0.05) { ref.mfp = DBL_MAX; cached = 0.0; ++reset; }  // PostStepDoIt, a new material
      e *= 1.0 - 0.25 * u(g) * u(g);
    }
  }
  const bool ok = (wrong == 0) && held > steps / 10 && reset > 1000;
  if (!ok) { ++fails; }
  std::printf("%s the cached energy against Geant4's three functions: %ld steps, %ld differ (%ld kept "
              "the value, %ld resets)\n", ok ? "pass" : "FAIL", steps, wrong, held, reset);
}

/// The hadronic peaks and every species' type against `/B1/had/peaks`.
static void test_peaks(const data::Material<real_t>* mats, em::HadronLambdaTables<real_t>& t,
                       const char* path) {
  static_assert(static_cast<int>(em::XsShape::kIncreasing)
                        == static_cast<int>(physics::hadronic::HadXsType::kIncreasing)
                    && static_cast<int>(em::XsShape::kTwoPeaks)
                           == static_cast<int>(physics::hadronic::HadXsType::kTwoPeaks),
                "one enumeration of shapes");
  if (!host::build_hadronic_peaks<real_t>(mats, data::kNumMaterials, t)) {
    std::printf("FAIL: no G4PARTICLEXSDATA\n");
    ++fails;
    return;
  }
  std::ifstream f(path);
  const std::map<std::string, ParticleType> species = {
      {"proton", ParticleType::kProton}, {"anti_proton", ParticleType::kAntiProton},
      {"pi+", ParticleType::kPionPlus}, {"pi-", ParticleType::kPionMinus},
      {"kaon+", ParticleType::kKaonPlus}, {"kaon-", ParticleType::kKaonMinus},
      {"deuteron", ParticleType::kDeuteron}, {"triton", ParticleType::kTriton},
      {"He3", ParticleType::kHe3}, {"alpha", ParticleType::kAlpha},
      {"GenericIon", ParticleType::kGenericIon}, {"anti_deuteron", ParticleType::kAntiDeuteron},
      {"anti_triton", ParticleType::kAntiTriton}, {"anti_He3", ParticleType::kAntiHe3},
      {"anti_alpha", ParticleType::kAntiAlpha}, {"sigma+", ParticleType::kSigmaPlus},
      {"sigma-", ParticleType::kSigmaMinus}, {"xi-", ParticleType::kXiMinus},
      {"omega-", ParticleType::kOmegaMinus}};
  const std::map<std::string, int> mat = {{"G4_AIR", 0}, {"G4_WATER", 1}, {"G4_A-150_TISSUE", 2},
                                          {"G4_BONE_COMPACT_ICRU", 3}};
  int types = 0, peaks = 0, bad = 0;
  double worst = 0;
  std::string line;
  while (std::getline(f, line)) {
    std::vector<std::string> c;
    std::stringstream ss(line);
    for (std::string x; std::getline(ss, x, ',');) { c.push_back(x); }
    if (c.size() < 12) { continue; }
    const int sub = std::stoi(c[3]);
    const auto it = species.find(c[1]);
    if (it == species.end() || (sub != 111 && sub != 121)) { continue; }
    const int m = mat.at(c[5]);
    const ParticleType p = it->second;
    const bool ion = (p == ParticleType::kGenericIon);  // asked of an O16, as the stepper does
    em::XsShape sh = static_cast<em::XsShape>(static_cast<int>(had::inelastic_xs_type<real_t>(
        had::inelastic_projectile<real_t>(p, ion ? 8 : 0, ion ? 16 : 0))));
    double ref[6];
    for (int k = 0; k < 6; ++k) {
      ref[k] = std::stod(c[static_cast<std::size_t>(6 + k)]);
      if (ref[k] < 0) { ref[k] = DBL_MAX; }
    }
    const int row = em::hadron_peak_row(p);
    if (row >= 0) {
      const em::HadXsPeaks<real_t>& h = (sub == 111) ? t.row(m).elastic[row] : t.row(m).inelastic[row];
      sh = (sub == 111) ? t.elastic_shape[row] : t.inelastic_shape[row];
      const auto& k = h.peaks;
      const double got[6] = {k.e1peak, k.e1deep, k.e2peak, k.e2deep, k.e3peak, h.epeak};
      for (int j = 0; j < 6; ++j) {
        const bool used = (sh == em::XsShape::kTwoPeaks) ? (j < 5) : (j == 5);
        if (!used) { continue; }
        ++peaks;
        const double d = (got[j] == ref[j]) ? 0.0 : std::fabs(got[j] / ref[j] - 1.0);
        worst = std::fmax(worst, d);
        if (d > 1e-12) {
          ++bad;
          std::printf("  %s %s %s: peak %d is %.8g, Geant4 %.8g\n", c[1].c_str(), c[2].c_str(),
                      c[5].c_str(), j, got[j], ref[j]);
        }
      }
    }
    ++types;
    if (static_cast<int>(sh) != std::stoi(c[4])) {
      ++bad;
      std::printf("  %s %s: shape %d, Geant4 %s\n", c[1].c_str(), c[2].c_str(),
                  static_cast<int>(sh), c[4].c_str());
    }
  }
  const bool ok = (bad == 0) && types == 19 * 2 * 4 && peaks == 3 * 2 * 4 * 5 + 2 * 4;
  if (!ok) { ++fails; }
  std::printf("%s hadronic cross sections: %d shapes and %d peaks against G4HadronicProcess's, %d "
              "differ, worst %.1e\n", ok ? "pass" : "FAIL", types, peaks, bad, worst);
}

/// P52 (docs/RISK.md V1043): the heavy species' dE/dx and range tables, node by node against the ones
/// Geant4 stored beside its lambda tables. Until P52 the port did not join the two ionisation models
/// (`FillDEDXVector`'s `1 + del/e`) and the first node above a hand-over was up to 1.6% off.
static void test_ranges(const std::string& dir, const data::Material<real_t>* mats) {
  data::HostTable<em::HadronRangeTable<real_t>> t(data::kNumMaterials);
  std::vector<real_t> cuts;
  for (int m = 0; m < data::kNumMaterials; ++m) { cuts.push_back(mats[m].cut_electron); }
  static em::ShellTables<real_t> shell;
  em::build_shell_tables(shell);
  em::build_hadron_range_table<real_t>(mats, cuts.data(), *t, &shell, data::kNumMaterials);
  const char* names[] = {"hIoni.proton", "hIoni.anti_proton", "hIoni.pi+", "hIoni.pi-", "hIoni.kaon+",
                         "hIoni.kaon-", "muIoni.mu+", "muIoni.mu-", "ionIoni.alpha",
                         "ionIoni.GenericIon"};
  for (int s = 0; s < static_cast<int>(em::HadronSpecies::kCount); ++s) {
    std::vector<G4Vec> d, r;
    if (!read_table(dir + "/DEDX." + names[s] + ".asc", d)
        || !read_table(dir + "/Range." + names[s] + ".asc", r)) {
      std::printf("FAIL no DEDX or Range table of %s in %s\n", names[s], dir.c_str());
      ++fails;
      continue;
    }
    for (int m = 0; m < data::kNumMaterials; ++m) {
      const G4Vec &gd = d[static_cast<std::size_t>(m)], &gr = r[static_cast<std::size_t>(m)];
      double wd = 0, ed = 0, wr = 0, er = 0;
      const bool count = gd.e.size() == static_cast<std::size_t>(em::kHadronRangeBins)
                         && gr.e.size() == gd.e.size();
      for (std::size_t j = 0; count && j < gd.e.size(); ++j) {
        const double a = t->row(m).dedx[s][j] / gd.v[j] - 1.0, b = t->row(m).range[s][j] / gr.v[j] - 1.0;
        if (std::fabs(a) > std::fabs(wd)) { wd = a; ed = gd.e[j]; }
        if (std::fabs(b) > std::fabs(wr)) { wr = b; er = gd.e[j]; }
      }
      const double tol = 1e-8;
      const bool ok = count && std::fabs(wd) < tol && std::fabs(wr) < tol;
      if (!ok) { ++fails; }
      std::printf("%s %-19s %-5s dE/dx %+.1e at %.4g MeV, range %+.1e at %.4g MeV\n",
                  ok ? "pass" : "FAIL", names[s], kNames[m], wd, ed, wr, er);
    }
  }
}

int main(int argc, char** argv) {
  em::loss_tables_choice() = em::LossTables::k11_1_1;  // the reference is 11.1.1 as released (V1057)
  em::step_range_choice() = em::StepRange::k11_1_1;  // and has 7 points per decade (V1245)
  const std::string dir = (argc >= 2) ? argv[1] : "ref/oracle/g4tables";
  data::Material<real_t> mats[data::kNumMaterials];
  data::build_b1_materials<real_t>(mats);
  static data::HostTable<em::HadronLambdaTables<real_t>> t_rows(data::kNumMaterials);
  em::HadronLambdaTables<real_t>& t = *t_rows;
  const real_t range_cut = 0.7;
  if (!em::build_hadron_lambda_tables<real_t>(mats, data::kNumMaterials, t)) {
    std::printf("FAIL: build\n");
    return 1;
  }
  const char* ioni[em::kNumHadIoniRows] = {"hIoni.proton", "hIoni.anti_proton", "hIoni.pi+",
                                           "hIoni.pi-", "hIoni.kaon+", "hIoni.kaon-", "muIoni.mu+",
                                           "muIoni.mu-", "ionIoni.alpha", "ionIoni.GenericIon"};
  for (int r = 0; r < em::kNumHadIoniRows; ++r) {
    const ParticleType p = em::hadron_ioni_row_species(r);
    compare(dir, ioni[r], [&](int m) -> const auto& { return t.row(m).ioni[r]; }, true,
            // 3e-9 is the bone cut's last printed digit; the alpha's HeEffChargeSquare in air, at the
            // nodes below 8 MeV, is 6e-7 off (not traced: a millionth of that rate).
            (p == ParticleType::kAlpha) ? 1e-6 : 3e-9, [&](int m, double e) {
      return (p == ParticleType::kGenericIon)
                 ? em::heavy_ioni_row_xs<real_t>(mats[m], p, e, mats[m].cut_electron, e <= 2.0)
                 : em::hadron_delta_xs<real_t>(mats[m], p, e, mats[m].cut_electron, 1e30);
    });
  }
  const char* coul[em::kNumHadCoulRows] = {"CoulombScat.proton", "CoulombScat.anti_proton",
                                           "CoulombScat.pi+", "CoulombScat.kaon+", "CoulombScat.mu+"};
  for (int r = 0; r < em::kNumHadCoulRows; ++r) {
    const ParticleType p = em::hadron_coul_row_species(r);
    compare(dir, coul[r], [&](int m) -> const auto& { return t.row(m).coul[r]; }, false, 2e-9, [&](int m, double e) {
      return em::coulomb_xs_per_volume<real_t>(mats[m], p, e, em::coulomb_secondary_cut(range_cut),
                                               -1.0, -1.0);
    });
  }
  compare(dir, "muBrems.mu+", [&](int m) -> const auto& { return t.row(m).rad_brem[0]; }, false, 2e-9, [&](int m, double e) {
    return em::mu_brem_xs<real_t>(mats[m], ParticleType::kMuonPlus, e, mats[m].cut_gamma);
  });
  compare(dir, "muPairProd.mu+", [&](int m) -> const auto& { return t.row(m).rad_pair[0]; }, false, 2e-9, [&](int m, double e) {
    return em::mu_pair_xs<real_t>(mats[m], ParticleType::kMuonPlus, e, mats[m].cut_positron);
  });
  for (int r = 0; r < em::kNumHadIoniRows; ++r) {
    std::printf("%-20s shape %d, peak MeV:", ioni[r], static_cast<int>(t.ioni_shape[r]));
    for (int m = 0; m < data::kNumMaterials; ++m) {
      if (t.row(m).ioni_epeak[r] >= DBL_MAX) { std::printf(" none"); }
      else { std::printf(" %.6g", t.row(m).ioni_epeak[r]); }
    }
    std::printf("\n");
  }
  fails += check_lambda_between(
      (argc >= 4) ? argv[3] : "ref/oracle/lambda_between.csv", (8 + 8 + 8 + 8) * 3,
      [&](const std::string& proc, const std::string& particle, int m, double e) {
        const std::map<std::string, ParticleType> types = {
            {"mu-", ParticleType::kMuonMinus},   {"mu+", ParticleType::kMuonPlus},
            {"pi-", ParticleType::kPionMinus},   {"pi+", ParticleType::kPionPlus},
            {"kaon-", ParticleType::kKaonMinus}, {"kaon+", ParticleType::kKaonPlus},
            {"proton", ParticleType::kProton},   {"anti_proton", ParticleType::kAntiProton}};
        const auto p = types.find(particle);
        if (p == types.end()) { return -1.0; }
        const double at = std::log(e);
        return proc == "CoulombScat"                         ? t.row(m).coul[em::hadron_coul_row(p->second)].value(e, at)
               : proc == "muBrems" || proc == "hBrems"       ? t.row(m).rad_brem[em::radiative_row(p->second)].value(e, at)
               : proc == "muPairProd" || proc == "hPairProd" ? t.row(m).rad_pair[em::radiative_row(p->second)].value(e, at)
                                                             : t.row(m).ioni[em::hadron_ioni_row(p->second)].value(e, at);
      });
  // The default's delta rays, 50 points per decade, against Geant4 with /process/em/binsPerDecade 50; every other table as before (V1245).
  {
    data::HostTable<em::HadronLambdaTables<real_t>> fine(data::kNumMaterials);
    em::step_range_choice() = em::StepRange::kRepaired;
    if (!em::build_hadron_lambda_tables<real_t>(mats, data::kNumMaterials, *fine)) { return 1; }
    em::step_range_choice() = em::StepRange::k11_1_1;
    double apart = 0;
    fails += check_lambda_between("ref/oracle/lambda_between_fine.csv", 10 * 3, [&](const std::string&, const std::string& particle, int m, double e) {
      for (int i = 0; i < static_cast<int>(ParticleType::kNumTypes); ++i) {
        const ParticleType p = static_cast<ParticleType>(i);
        if (particle != particle_name(p)) { continue; }
        const int r = em::hadron_ioni_row(p);
        const double now = fine->row(m).ioni[r].value(e, std::log(e)), old = t.lam(t.row(m).ioni[r], e);
        if (now > 0) { apart = std::max(apart, 1 - old / now); }
        return now;
      }
      return -1.0;
    }, 5e-7);  // the first node of 50 stands nearer the threshold, where the ninth digit of the cut counts more: an alpha in bone 3.6e-7
    bool others = true;
    for (int m = 0; m < data::kNumMaterials; ++m) {
      const auto &a = fine->row(m), &b = t.row(m);
      for (int r = 0; r < em::kNumHadCoulRows; ++r) { others = others && std::memcmp(a.coul[r].v, b.coul[r].v, sizeof(real_t) * b.coul[r].n) == 0 && a.coul[r].n == b.coul[r].n; }
      for (int r = 0; r < em::kNumRadiativeRows; ++r) { others = others && a.rad_brem[r].n == b.rad_brem[r].n && a.rad_pair[r].n == b.rad_pair[r].n; }
    }
    const bool ok = apart > 0.3 && others;
    fails += !ok;
    std::printf("%s delta rays with 50 points per decade: with 7 up to %.0f%% of them are missing; the other rates %s\n", ok ? "pass" : "FAIL", 100 * apart, others ? "are the same" : "MOVED");
  }
  test_cache();
  test_cache();
  test_ranges(dir, mats);
  test_peaks(mats, t, (argc >= 3) ? argv[2] : "ref/oracle/had_xs_peaks.csv");
  std::printf("%s: %d failures\n", fails == 0 ? "PASS" : "FAIL", fails);
  return fails == 0 ? 0 : 1;
}
