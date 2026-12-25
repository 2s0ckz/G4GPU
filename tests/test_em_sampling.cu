// The port's electromagnetic samplers against the models of a running Geant4 11.1.1, event for event (P52, docs/RISK.md
// V1063). ref/settings/em_sampling.cc asked every model that QBBC made for itself with the uniforms of `Tape` below; the port
// gets the same ones and must choose the same element, draw as many, and return the same energies and directions.
//
//   test_em_sampling.exe [em_sampling_rad.csv [em_sampling_scaled.csv]]
//
// What the port does around a sampler (which element, which model at which energy) is repeated here as step_lepton,
// step_gamma and step_hadron do it, except that they draw a uniform for the element of a one-element material too.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/particle.cuh"
#include "data/materials.cuh"
#include "data/nist_materials.hh"
#include "data/photoelectric_data.cuh"
#include "data/rayleigh_data.cuh"
#include "host/element_selectors_upload.cuh"
#include "host/pe_upload.cuh"
#include "physics/em/annihilation.cuh"
#include "physics/em/electron_processes.cuh"
#include "physics/em/hadron_delta.cuh"
#include "physics/em/klein_nishina.cuh"
#include "physics/em/muon_radiative.cuh"
#include "physics/em/pair_production.cuh"

using namespace g4gpu;
using real_t = double;

namespace {

/// The dump's engine.
struct Tape {
  explicit Tape(std::uint64_t event) : x(event * 0x9E3779B97F4A7C15ull ^ 0x5252525252525252ull) {}
  __host__ __device__ double uniform() {
    ++n;
    x += 0x9E3779B97F4A7C15ull;
    std::uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (static_cast<double>(z >> 11) + 0.5) / 9007199254740992.0;
  }
  std::uint64_t x;
  int n = 0;
};

struct Particle {
  double e = 0;
  Vec3<real_t> d{0, 0, 0};
};
struct State {
  Particle primary, sec[2];
  double deposit = 0;
  int n = 0, z = 0;
};
/// sample_klein_nishina's pool.
struct Pool {
  State* s;
  int push(ParticleType, const Vec3<real_t>& d, real_t e, int, unsigned short = 0) {
    if (s->n < 2) { s->sec[s->n] = {e, d}; }
    return s->n++;
  }
};

struct Row {
  long n = 0, element = 0, draws = 0, wrong = 0;
  double worst_e = 0, worst_d = 0, sum_g4 = 0, sum = 0, sq = 0, tries_g4 = 0, tries = 0;
};

int add_lead(data::MaterialTable<real_t>& t) {
  for (int i = 0; i < g4::nist::kNumNistMaterials; ++i) {
    const g4::nist::NistMaterial& e = g4::nist::kNistMaterials[i];
    if (std::strcmp(e.name, "G4_Pb") != 0) { continue; }
    const int z[1] = {82};
    const real_t w[1] = {1};
    return data::add_material<real_t>(t, e.density_g_cm3, 1, z, w, e.mean_excitation_eV, real_t(0.7),
                                      data::MaterialState::kSolid);
  }
  return -1;
}

double distance(const Vec3<real_t>& a, const Vec3<real_t>& b) {
  return std::max({std::fabs(a.x - b.x), std::fabs(a.y - b.y), std::fabs(a.z - b.z)});
}

}  // namespace

int main(int argc, char** argv) {
  static data::MaterialTable<real_t> mt;
  data::build_b1_materials<real_t>(mt.m);
  mt.count = data::kNumMaterials;
  const int lead = add_lead(mt);
  data::HostTable<em::EmElementSelectors<real_t>> sel(mt.count);
  if (lead < 0 || !host::make_element_selectors<real_t>(mt.m, mt.count, *sel)) {
    std::printf("FAIL: lead or the element selectors\n");
    return 1;
  }
  int zs[100];
  for (int i = 0; i < 92; ++i) { zs[i] = i + 1; }
  auto sb = std::make_unique<data::SBTableSet<real_t>>();
  auto pe = std::make_unique<data::PhotoElectricTable<real_t>>();
  std::vector<real_t> te, tv;
  if (!data::load_sb_tables<real_t>(host::default_sb_dir(), zs, 92, *sb)
      || !data::load_photoelectric<real_t>(host::default_phot_dir(), zs, 92, *pe, te, tv)) {
    std::printf("FAIL: the data of G4EMLOW\n");
    return 1;
  }
  pe->table_e = te.data();
  pe->table_v = tv.data();
  pe->table_n = static_cast<int>(te.size());
  auto pairs = std::make_unique<em::MuPairSamplingTable<real_t>[]>(em::kNumRadiativeRows);
  for (int r = 0; r < em::kNumRadiativeRows; ++r) {
    em::build_mu_pair_sampling_table<real_t>(pairs[r], particle_def<real_t>(em::radiative_row_species(r)).mass);
  }

  const std::map<std::string, ParticleType> types = {
      {"mu-", ParticleType::kMuonMinus},   {"mu+", ParticleType::kMuonPlus},       {"pi-", ParticleType::kPionMinus},
      {"pi+", ParticleType::kPionPlus},    {"kaon-", ParticleType::kKaonMinus},    {"proton", ParticleType::kProton},
      {"alpha", ParticleType::kAlpha},     {"anti_proton", ParticleType::kAntiProton},
      {"sigma-", ParticleType::kSigmaMinus}, {"sigma+", ParticleType::kSigmaPlus},   {"xi-", ParticleType::kXiMinus},
      {"omega-", ParticleType::kOmegaMinus}, {"deuteron", ParticleType::kDeuteron},  {"anti_deuteron", ParticleType::kAntiDeuteron},
      {"anti_triton", ParticleType::kAntiTriton}, {"anti_He3", ParticleType::kAntiHe3}};
  const Vec3<real_t> dir{0.6, 0, 0.8};
  const auto sample = [&](const std::string& process, const std::string& particle, int mat, double e, double cut, Tape& t) {
    State s;
    s.primary = {e, dir};
    data::Material<real_t> m = mt.m[mat];
    m.cut_gamma = m.cut_electron = m.cut_positron = cut;
    const bool pos = particle == "e+";
    const auto element = [&]() { return m.n_elements > 1 ? t.uniform() : 0.0; };
    const auto charge = [&](int ie) { return static_cast<int>(m.z[ie] + 0.5); };
    const auto delta = [&](const em::DeltaRay<real_t>& d) {
      if (d.produced) {
        s.primary = {d.primary_ekin, d.primary_dir};
        s.sec[s.n++] = {d.delta_ekin, d.delta_dir};
      }
    };
    if (process == "eBrem") {
      s.z = charge(sel->brem_element(mat, pos, e, element()));
      const double total = e + units::electron_mass_c2<real_t>();
      const double dc = data::migdal_constant<real_t>() * m.electron_density * total * total;
      const double k = e > data::kSeltzerBergerLimit<real_t>()
                           ? em::sample_rel_brem_energy(m, s.z, e, cut, e, t)
                           : data::sample_brems_energy(sb->elements[sb->z_to_index[s.z]], e, cut, e, dc, pos, t);
      if (k > 0) {
        s.sec[s.n++] = {k, data::sample_brems_direction(e, dir, t)};
        s.primary.e = e - k;
        const double p = std::sqrt(e * (e + 2 * units::electron_mass_c2<real_t>()));
        s.primary.d = normalize(p * dir - k * s.sec[0].d);
      }
    } else if (process == "eIoni") {
      delta(em::sample_delta_ray(m, e, dir, pos, t));
    } else if (process == "annihil") {
      const auto a = e > 0 ? em::sample_annihilation_in_flight(e, dir, t) : em::sample_annihilation_at_rest<real_t>(t);
      s.primary.e = 0;
      s.sec[0] = {a.energy1, a.dir1};
      s.sec[1] = {a.energy2, a.dir2};
      s.n = 2;
      if (e > 0) { (void)t.uniform(); }  // the plane of polarisation, which the port does not follow
    } else if (process == "compt") {
      Pool pool{&s};
      const auto r = em::sample_klein_nishina<real_t>(e, dir, t, pool, 0, em::kElectronTrackingCut<real_t>(), 1e-6);
      s.primary = {r.gamma_survives ? r.gamma_energy : 0, r.gamma_dir};
      s.deposit = r.local_deposit;
    } else if (process == "conv") {
      s.z = charge(sel->row(mat).conv.select(e, std::log(e), element()));
      const auto p = em::sample_pair_production<real_t>(e, dir, s.z, t, m.radiation_length);
      s.primary.e = 0;
      s.sec[0] = {p.electron_ekin, p.electron_dir};
      s.sec[1] = {p.positron_ekin, p.positron_dir};
      s.n = 2;
    } else if (process == "phot") {
      double total = 0;
      for (int i = 0; i < m.n_elements; ++i) {
        total += m.n_atoms[i] * data::photoelectric_xs_per_atom(*pe, charge(i), e);
      }
      const double target = element() * total;
      double acc = 0;
      for (int i = 0; i < m.n_elements; ++i) {
        s.z = charge(i);
        acc += m.n_atoms[i] * data::photoelectric_xs_per_atom(*pe, s.z, e);
        if (acc >= target) { break; }
      }
      const auto r = data::sample_photoelectric(*pe, s.z, e, dir, t);
      s.primary.e = 0;
      s.deposit = r.local_deposit;
      if (r.electron_produced) { s.sec[s.n++] = {r.electron_ekin, r.electron_dir}; }
    } else if (process == "Rayl") {
      s.z = charge(sel->row(mat).rayl.select(e, std::log(e), element()));
      s.primary.d = data::sample_rayleigh_direction(s.z, e, dir, t);
    } else if (particle == "C12") {
      delta(em::sample_ion_delta<real_t>(em::stepped_ion<real_t>(6, 12), e, cut, dir, t));
    } else if (process == "muBrems" || process == "muPairProd" || process == "hBrems" || process == "hPairProd") {
      const bool pair = process == "muPairProd" || process == "hPairProd";
      const int row = em::radiative_row(types.at(particle));
      const auto pd = particle_def<real_t>(types.at(particle));
      const auto& el = pair ? sel->row(mat).rad_pair[row] : sel->row(mat).rad_brem[row];
      const auto r = em::mu_radiative_sample<real_t>(pairs[row], m, pair, e, pd.mass, cut, cut, dir, t, el, row > 0, pd.spin);
      s.primary = {r.primary_ekin, r.primary_dir};
      s.n = r.n;
      for (int i = 0; i < r.n && i < 2; ++i) { s.sec[i] = {r.sec_ekin[i], r.sec_dir[i]}; }
    } else {
      delta(em::sample_hadron_delta<real_t>(types.at(particle), e, cut, dir, t));
    }
    return s;
  };

  std::map<std::string, std::map<double, Row>> all;
  int printed = 0;
  const bool verbose = std::getenv("SAMPLING_ALL") != nullptr;
  for (const char* path : {argc > 1 ? argv[1] : "ref/oracle/em_sampling_rad.csv", argc > 2 ? argv[2] : "ref/oracle/em_sampling_scaled.csv"}) {
  std::ifstream f(path);
  std::string line;
  std::getline(f, line);
  while (std::getline(f, line)) {
    char process[32], particle[32], material[64];
    double e, cut;
    unsigned long long event;
    int z, draws, n = 0;
    State g;
    if (std::sscanf(line.c_str(), "%31[^,],%31[^,],%63[^,],%lf,%lf,%llu,%d,%d,%lf,%lf,%lf,%lf,%lf,%d,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf",
                    process, particle, material, &e, &cut, &event, &z, &draws, &g.primary.e, &g.primary.d.x, &g.primary.d.y,
                    &g.primary.d.z, &g.deposit, &n, &g.sec[0].e, &g.sec[0].d.x, &g.sec[0].d.y, &g.sec[0].d.z, &g.sec[1].e,
                    &g.sec[1].d.x, &g.sec[1].d.y, &g.sec[1].d.z) != 22) {
      continue;
    }
    const std::string m = material;
    const int mat = m == "G4_AIR" ? data::kAir : m == "G4_WATER" ? data::kWater : m == "G4_Pb" ? lead : data::kBoneCompact;
    Row& r = all[std::string(process) + " " + particle + " " + m][e];
    ++r.n;
    Tape t(event);
    const State s = sample(process, particle, mat, e, cut, t);
    if (std::strcmp(process, "compt") == 0 && n == 1 && g.sec[0].e < em::kElectronTrackingCut<real_t>()) {
      // Geant4 makes the electron from 100 eV up and its first step leaves everything (LowestElectronEnergy, 1 keV); the
      // port leaves it at once.
      g.deposit += g.sec[0].e;
      g.sec[0] = {};
      n = 0;
    }
    if (std::strcmp(process, "annihil") == 0 && e == 0) {
      // G4RandomDirection rejects in a square, the port draws cosine and azimuth: both isotropic, not the same uniforms.
      // Back to back and the energies are what can be compared.
      draws = t.n;
      const double back = std::max(distance(s.sec[0].d, -1.0 * s.sec[1].d), distance(g.sec[0].d, -1.0 * g.sec[1].d));
      if (back < 1e-15) {
        for (int i = 0; i < 2; ++i) { g.sec[i].d = s.sec[i].d; }
      }
    }
    // The mean of what goes away, and of the tries, of every event: what a wrong line is worth.
    r.sum_g4 += n > 0 ? g.sec[0].e : g.primary.d.z;
    r.sum += s.n > 0 ? s.sec[0].e : s.primary.d.z;
    r.tries_g4 += draws;
    r.tries += t.n;
    double de = std::fabs(s.primary.e - g.primary.e), dd = 0;
    if (g.primary.e > 0) { dd = distance(s.primary.d, g.primary.d); }
    de = std::max(de, std::fabs(s.deposit - g.deposit));
    for (int i = 0; i < 2 && i < n; ++i) {
      de = std::max(de, std::fabs(s.sec[i].e - g.sec[i].e));
      dd = std::max(dd, distance(s.sec[i].d, g.sec[i].d));
    }
    de /= std::max(e, 1e-3);
    if (z != 0 && s.z != 0 && z != s.z) {
      ++r.element;
    } else if (t.n != draws || s.n != n) {
      ++r.draws;
    } else if (!(de < 1e-10) || !(dd < 1e-8)) {
      ++r.wrong;
    } else {
      r.worst_e = std::max(r.worst_e, de);
      r.worst_d = std::max(r.worst_d, dd);
      continue;
    }
    if (verbose && ++printed < 200) {
      std::printf("%s %s %s %g event %llu: Z %d/%d draws %d/%d n %d/%d de %.2e dd %.2e  %g/%g\n", process, particle, material, e,
                  event, s.z, z, t.n, draws, s.n, n, de, dd, s.sec[0].e, g.sec[0].e);
    }
  }
  }
  long events = 0, differ = 0, none = 0;  // none: an ionisation of the second file without a delta ray
  int cases = 0;
  for (const auto& p : all) {
    Row a;
    for (const auto& q : p.second) {
      const Row& r = q.second;
      const long bad = r.element + r.draws + r.wrong;
      if (r.tries_g4 == 0) { none += r.n; }
      if (bad > 0) {
        std::printf("  %-34s %10.4g MeV: %3ld of %ld differ (element %ld, draws %ld, values %ld); mean %.6g, Geant4 %.6g; "
                    "uniforms %.2f, Geant4 %.2f\n", p.first.c_str(), q.first, bad, r.n, r.element, r.draws, r.wrong,
                    r.sum / r.n, r.sum_g4 / r.n, r.tries / r.n, r.tries_g4 / r.n);
      }
      a.n += r.n;
      a.wrong += bad;
      a.worst_e = std::max(a.worst_e, r.worst_e);
      a.worst_d = std::max(a.worst_d, r.worst_d);
    }
    std::printf("%s %-34s %6ld events, %5ld differ; the others within %.1e in energy, %.1e in direction\n",
                a.wrong == 0 ? "pass" : "FAIL", p.first.c_str(), a.n, a.wrong, a.worst_e, a.worst_d);
    events += a.n;
    differ += a.wrong;
    ++cases;
  }
  const bool ok = differ == 0 && cases == 32 * 3 + 8 && events > 100000 && none >= 2000;
  std::printf("%s: %d models and materials, %ld events, %ld of them without a delta ray, %ld not Geant4's\n", ok ? "PASS" : "FAIL", cases,
              events, none, differ);
  return ok ? 0 : 1;
}
