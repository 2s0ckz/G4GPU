// The steps of hadrons and muons under G4WentzelVIModel against the running QBBC's own (P52, docs/RISK.md V1056).
//
// `ref/settings/msc_steps.cc` calls ComputeTruePathLengthLimit, ComputeGeomPathLength and ComputeTrueStepLength on the
// model objects of 11.1.1: mu+-, pi+-, K+-, p, pbar in water, bone and lead, 37 energies from 1 keV to 100 TeV, three
// lengths the other processes allow, three places of the next face. The port takes the same steps with its own
// tables and the functions `step_hadron` calls, and every number the scattering is sampled from must be the same.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "data/materials.cuh"
#include "data/nist_materials.hh"
#include "physics/em/hadron_range.cuh"
#include "physics/em/wentzel_msc.cuh"
#include "physics/stepper.cuh"

using namespace g4gpu;
using R = double;

namespace {
int g_fails = 0;

int add_lead(data::MaterialTable<R>& t) {
  for (int i = 0; i < g4::nist::kNumNistMaterials; ++i) {
    const g4::nist::NistMaterial& e = g4::nist::kNistMaterials[i];
    if (std::strcmp(e.name, "G4_Pb") != 0) { continue; }
    const int z[1] = {82};
    const R w[1] = {1};
    const int n = data::add_material<R>(t, e.density_g_cm3, 1, z, w, e.mean_excitation_eV, R(0.7), data::MaterialState::kSolid);
    if (n >= 0) {
      data::set_sternheimer<R>(t.m[n], e.cbar, e.x0, e.x1, e.a, e.m, e.delta0);
      data::set_nist_stopping<R>(t.m[n], e.name, nullptr);
    }
    return n;
  }
  return -1;
}

struct Column {
  const char* name;
  double tolerance;
  double worst = 0;
  long bad = 0;
  char at[96] = "";
  void compare(double port, double g4, const char* p, const char* m, double e) {
    const double d = (g4 == port) ? 0 : std::fabs(port - g4) / std::max(std::fabs(g4), 1e-300);
    if (!(d <= worst)) {
      worst = d;
      std::snprintf(at, sizeof at, "%s %s %g MeV", p, m, e);
    }
    if (!(d <= tolerance)) { ++bad; }
  }
};
}  // namespace

namespace {
/// The steps of one Geant4: 11.1.1 as released, or with the range tables of 11.1.2 (V1057).
int compare(em::LossTables choice, const char* path) {
  em::loss_tables_choice() = choice;
  em::step_range_choice() = em::StepRange::k11_1_1;  // both recordings have 7 points per decade (V1245)
  g_fails = 0;
  std::printf("== %s\n", path);
  data::MaterialTable<R> t{};
  data::build_b1_materials<R>(t.m);
  t.count = data::kNumMaterials;
  const int lead = add_lead(t);
  if (lead < 0) {
    std::printf("FAIL: no lead\n");
    return 1;
  }
  auto shell = std::make_unique<em::ShellTables<R>>();
  em::build_shell_tables<R>(*shell);
  std::vector<R> cuts;
  for (int i = 0; i < t.count; ++i) { cuts.push_back(t.m[i].cut_electron); }
  data::HostTable<em::HadronRangeTable<R>> ranges(t.count);
  em::build_hadron_range_table<R>(t.m, cuts.data(), *ranges, shell.get(), t.count);
  data::HostTable<em::WentzelLeptonTable<R>> wv(t.count);
  em::build_wentzel_lepton_table<R>(t.m, t.count, *wv);
  Scene<R> s{};
  s.materials = t.m;
  s.hadron_range = ranges.get();
  s.wv_lepton = wv.get();

  std::FILE* f = std::fopen(path, "r");
  if (f == nullptr) {
    std::printf("FAIL: %s is missing (ref/settings/msc_steps.cc makes it)\n", path);
    return 1;
  }
  // The step starts from Geant4's range. What is left, 2e-9, is the inverse range table, read for the mean energy.
  Column range{"range", 2e-5}, lambda{"mean free path", 1e-9}, limit{"step limit", 1e-9}, z{"geometric length", 1e-8},
      true_path{"true length", 1e-8}, lambda_eff{"mean free path at the end", 1e-7}, cos_min{"1 - cosThetaMin", 1e-7},
      cos_nuc{"1 - cosTetMaxNuc", 1e-7}, xtsec{"single scattering", 1e-7}, energy{"mean energy", 1e-7};
  long rows = 0, mean = 0, face = 0, modes = 0;
  char line[1024];
  if (std::fgets(line, sizeof line, f) == nullptr) { return 1; }
  while (std::fgets(line, sizeof line, f) != nullptr) {
    char pn[32], mn[64];
    double g[14];
    if (std::sscanf(line, "%31[^,],%63[^,],%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf", pn, mn, &g[0], &g[1],
                    &g[2], &g[3], &g[4], &g[5], &g[6], &g[7], &g[8], &g[9], &g[10], &g[11], &g[12], &g[13]) != 16) {
      std::printf("FAIL: cannot read %s", line);
      return 1;
    }
    ParticleType type = ParticleType::kNumTypes;
    for (ParticleType c : em::kWvHadronType) {
      if (std::strcmp(particle_name(c), pn) == 0) { type = c; }
    }
    if (type == ParticleType::kNumTypes) {
      std::printf("FAIL: no species %s\n", pn);
      return 1;
    }
    const int mat = std::strcmp(mn, "G4_WATER") == 0 ? data::kWater : std::strcmp(mn, "G4_Pb") == 0 ? lead : data::kBoneCompact;
    const data::Material<R>& mm = t.m[mat];
    const auto pd = particle_def<R>(type);
    const auto h = em::stepped_hadron<R>(type);
    const double e = g[0], r = g[1], cut = mm.cut_electron;
    range.compare(ranges->range_for(mm, h, mat, e), r, pn, mn, e);
    lambda.compare(wv->hadron_lambda_at(type, mat, e), g[2], pn, mn, e);

    em::WentzelMscState<R> st{};
    em::WentzelElementXs<R> els{};
    st.range = r;
    st.pre_kin_energy = st.eff_kin_energy = e;
    st.cos_tet_max_nuc = em::wentzel_cos_tet_max_nuc(pd, R(e), mm.inv_a23, R(-1));
    em::wv_transport_xs(mm, pd, type, e, cut, R(-1), R(1), st.cos_tet_max_nuc, els, st.xtsec);
    st.lambda_eff = wv->hadron_lambda_at(type, mat, e);
    const double allowed = std::min(g[3], r);
    const double t_msc = em::wv_step_limit(mm, pd, type, e, r, st.lambda_eff, st.cos_tet_max_nuc, R(-1), R(0), R(0.7), allowed,
                                           em::kHadronFacRange<R>());
    const double t_step = std::min(allowed, t_msc);
    auto at_mean = [&](em::WentzelMscState<R>& w, R len) {
      ++mean;
      wentzel_hadron_mean(s, mm, h, type, mat, R(r), len, w);
    };
    const double z_step = em::wv_geom_path(st, R(t_step), at_mean);
    // The face where Geant4's was: at a share of the length, 1 meaning none.
    const double geom = g[6] == g[5] ? z_step : g[6];
    face += g[6] != g[5];
    auto recompute = [&](R cos_min, R& xt) {
      return em::wv_transport_xs(mm, pd, type, st.eff_kin_energy, cut, R(-1), cos_min, st.cos_tet_max_nuc, els, xt);
    };
    const double len = em::wv_true_path(st, R(geom), at_mean, recompute);
    limit.compare(t_step, g[4], pn, mn, e);
    z.compare(z_step, g[5], pn, mn, e);
    true_path.compare(len, g[7], pn, mn, e);
    lambda_eff.compare(st.lambda_eff, g[8], pn, mn, e);
    cos_min.compare(1 - st.cos_theta_min, g[9], pn, mn, e);
    cos_nuc.compare(1 - st.cos_tet_max_nuc, g[10], pn, mn, e);
    xtsec.compare(st.xtsec, g[11], pn, mn, e);
    energy.compare(st.eff_kin_energy, g[13], pn, mn, e);
    modes += st.single_scattering_mode != (g[12] != 0);
    ++rows;
  }
  std::fclose(f);
  std::printf("%ld steps, %ld cut by a face, the mean energy asked for %ld times, %ld in the other mode\n", rows, face, mean, modes);
  for (const Column* c : {&range, &lambda, &limit, &z, &true_path, &lambda_eff, &cos_min, &cos_nuc, &xtsec, &energy}) {
    std::printf("%s %-26s worst %.2e (%s), %ld beyond %.0e\n", c->bad ? "FAIL" : "ok  ", c->name, c->worst, c->at, c->bad, c->tolerance);
    g_fails += c->bad != 0;
  }
  if (rows < 7000 || face < 5000 || mean < 500 || modes != 0) { ++g_fails; }
  return g_fails;
}
}  // namespace

int main() {
  const int fails = compare(em::LossTables::kRepaired, "ref/oracle/wentzel_steps_repaired.csv")
                    + compare(em::LossTables::k11_1_1, "ref/oracle/wentzel_steps.csv");
  std::printf("%s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
