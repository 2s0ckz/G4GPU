// P52 (docs/RISK.md V1050, V1051): the element of a compound an electromagnetic interaction happens on,
// against Geant4's choice.
//
// ref/dump/dump_element_selector.cc gives, at 41 energies per model, the uniform at which SelectTargetAtom of
// QBBC's own model passes from one element to the next. The port's selector is asked the same question, by the
// same bisection on the function the stepper calls.
//
// Then the refusal (V1053): a table without one of its selectors is turned down by name, whichever it is, and an
// interaction in a scene without the table stops the program - in a process of its own, since it ends there.
//
// Then that the interactions READ the tables: with one that names a single element for every uniform, what
// `gamma_element`, `coulomb_apply` and `mu_radiative_sample` make must be that element's to the bit.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/rng.cuh"
#include "data/materials.cuh"
#include "host/element_selectors_upload.cuh"
#include "physics/em/element_selectors.cuh"
#include "physics/scene.cuh"
#include "physics/stepper.cuh"

using namespace g4gpu;
using real_t = double;

struct Out {  // an emitter that keeps the sum of what it is given
  Vec3<real_t> pos{};
  int volume = 0, event = 0, last_secondary = -1;
  unsigned int child_count = 0u;
  double sum = 0;
  __host__ __device__ int push(ParticleType, const Vec3<real_t>& d, real_t e, int, unsigned short = 0) {
    ++child_count;
    sum += double(e) * (1.0 + double(d.x));
    return 0;
  }
  __host__ __device__ int push_nucleus(int z, int a, const Vec3<real_t>& d, real_t e, int ev) {
    return push(particle_type_of_nucleus(z, a), d, e, ev, ion_za_of(z, a));
  }
};

/// Every uniform gives element @p i.
static void force(em::EmElementSelector<real_t>& s, int i) {
  for (int k = 0; k < s.n_elm_minus_one; ++k) {
    for (real_t& y : s.share[k]) { y = (k >= i) ? real_t(1) : real_t(-1); }
  }
}

/// The number of comparisons that fail.
static int wiring(const data::Material<real_t>* mats, real_t range_cut, em::EmElementSelectors<real_t>& t) {
  const int im = data::kBoneCompact;
  const data::Material<real_t>& m = mats[im];
  const Vec3<real_t> dir{0, 0, 1};
  auto pair_table = std::make_unique<em::MuPairSamplingTable<real_t>>();
  const real_t mu = particle_def<real_t>(ParticleType::kMuonMinus).mass;
  em::build_mu_pair_sampling_table<real_t>(*pair_table, mu);
  Scene<real_t> scene{};
  scene.materials = mats;
  scene.elements = &t;
  int bad[4] = {};
  const ParticleType ct[4] = {ParticleType::kElectron, ParticleType::kPositron, ParticleType::kMuonMinus,
                              ParticleType::kProton};
  for (int i = 0; i < m.n_elements; ++i) {
    const int z = static_cast<int>(m.z[i] + 0.5);
    t.row(im).each([&](const char*, em::EmElementSelector<real_t>& s) { force(s, i); });
    force(t.row(im).rayl, (i + 1) % m.n_elements);
    const em::EmElementSelector<real_t>& one = t.row(im).rad_pair[0];
    for (int k = 0; k < 200; ++k) {
      Philox<real_t> u(0x5E1u + 7919u * static_cast<unsigned int>(k), 0u, 0xB19Du);
      const real_t x = u.uniform();
      bad[0] += gamma_element(scene, im, real_t(20), true, x) != z;
      bad[1] += gamma_element(scene, im, real_t(0.03), false, x)
                != static_cast<int>(m.z[(i + 1) % m.n_elements] + 0.5);
      for (ParticleType type : ct) {
        Philox<real_t> a(0x5E2u + 7919u * static_cast<unsigned int>(k), 1u, 0xB19Du), b = a;
        TrackState<real_t> p{};
        p.ekin = 500;
        p.dir = dir;
        p.volume = -1;
        Out o;
        StepReport<real_t> r;
        real_t d = 0;
        coulomb_apply(scene, p, type, im, real_t(1), a, o, d, r, real_t(1));
        b.uniform();
        const auto w = em::coulomb_fire(m, type, real_t(500), dir, em::coulomb_secondary_cut(range_cut), b, one);
        bad[2] += !(p.dir.x == w.dir.x && p.dir.y == w.dir.y && p.ekin == w.final_t);
      }
      for (int pair = 0; pair < 2; ++pair) {
        Philox<real_t> a(0x5E3u + 7919u * static_cast<unsigned int>(k), 2u, 0xB19Du), b = a;
        const real_t e = 30000;
        const auto g = em::mu_radiative_sample<real_t>(*pair_table, m, pair == 1, e, mu, m.cut_gamma,
                                                       m.cut_positron, dir, a,
                                                       pair ? t.row(im).rad_pair[0] : t.row(im).rad_brem[0]);
        b.uniform();
        const auto w = pair ? em::sample_mu_pair<real_t>(*pair_table, z, e, mu, m.cut_positron, dir, b)
                            : em::sample_mu_brem<real_t>(z, e, mu, m.cut_gamma, dir, b);
        bad[3] += !(g.n == w.n && g.primary_ekin == w.primary_ekin && g.sec_ekin[0] == w.sec_ekin[0]
                    && g.sec_dir[0].x == w.sec_dir[0].x);
      }
    }
  }
  std::printf("  told one element: %d conversions, %d Rayleigh scatters, %d Coulomb scatters, %d muon "
              "radiations not on it\n", bad[0], bad[1], bad[2], bad[3]);
  return bad[0] + bad[1] + bad[2] + bad[3];
}

/// The number of tables with something missing that pass the check.
static int refusals(const data::Material<real_t>* mats, em::EmElementSelectors<real_t>& t) {
  int passed = 0, rows = 0;
  const int im = data::kWater;
  std::printf("  each table with a fault, and its refusal:\n");
  t.row(im).each([&](const char*, em::EmElementSelector<real_t>&) { ++rows; });
  for (int r = 0; r < rows + 3; ++r) {
    em::EmElementSelector<real_t>* s = nullptr;
    int k = 0;
    t.row(im).each([&](const char*, em::EmElementSelector<real_t>& one) {
      if (k++ == (r < rows ? r : 0)) { s = &one; }
    });
    const em::EmElementSelector<real_t> keep = *s;
    if (r < rows) { s->n = 0; }                               // never built
    if (r == rows) { s->n_elm_minus_one = 0; }                    // another material's
    if (r == rows + 1) { s->share[0][1] = real_t(1.5); }
    if (r == rows + 2) { t.n_materials = 0; }
    passed += em::check_element_selectors<real_t>(mats, data::kNumMaterials, t) ? 1 : 0;
    *s = keep;
    t.n_materials = data::kNumMaterials;
  }
  return passed + (em::check_element_selectors<real_t>(mats, data::kNumMaterials, t) ? 0 : 1);
}

/// What the test runs itself for: an interaction without a table. Never returns 0 unless nothing stopped it.
static int interact_without(const std::string& how, const data::Material<real_t>* mats) {
  static data::HostTable<em::EmElementSelectors<real_t>> empty(data::kNumMaterials);
  Scene<real_t> scene{};
  scene.materials = mats;
  scene.elements = (how == "null") ? nullptr : empty.get();
  return gamma_element(scene, data::kWater, real_t(20), true, real_t(0.5)) > 0 ? 0 : 1;
}

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "--without") {
    static data::Material<real_t> m[data::kNumMaterials];
    data::build_b1_materials<real_t>(m);
    return interact_without(argv[2], m);
  }
  const std::string path = (argc >= 2) ? argv[1] : "ref/oracle/element_selector.csv";
  FILE* f = std::fopen(path.c_str(), "r");
  if (f == nullptr) {
    std::printf("FAIL: no %s\n", path.c_str());
    return 1;
  }
  static data::Material<real_t> mats[data::kNumMaterials];
  data::build_b1_materials<real_t>(mats);
  const std::map<std::string, int> names = {
      {"G4_AIR", 0}, {"G4_WATER", 1}, {"G4_A-150_TISSUE", 2}, {"G4_BONE_COMPACT_ICRU", 3}};
  data::HostTable<em::EmElementSelectors<real_t>> t(data::kNumMaterials);
  const real_t range_cut = real_t(0.7);
  if (!host::make_element_selectors<real_t>(mats, data::kNumMaterials, *t)) {
    std::printf("FAIL: the tables could not be built\n");
    return 1;
  }
  // The first material's selector; those of the others are a row further each.
  using One = em::EmElementSelector<real_t>;
  const em::EmElementSelectorRow<real_t>& first = t->row(0);
  const auto coul = [&](ParticleType p) { return &first.coul_hadron[em::hadron_coul_row(p)]; };
  const auto in_material = [&](const One* of_first, int m) -> const One& {
    return *reinterpret_cast<const One*>(reinterpret_cast<const char*>(&t->row(m)) + (reinterpret_cast<const char*>(of_first) - reinterpret_cast<const char*>(&first)));
  };
  const std::map<std::string, const One*> ask = {
      {"e-,eBrem,0", &first.brem[0][0]},      {"e-,eBrem,1", &first.brem[0][1]},
      {"e+,eBrem,0", &first.brem[1][0]},      {"e+,eBrem,1", &first.brem[1][1]},
      {"gamma,conv,0", &first.conv},          {"gamma,Rayl,0", &first.rayl},
      {"e-,CoulombScat,0", &first.coul_lepton[0]},   {"mu-,CoulombScat,0", coul(ParticleType::kMuonMinus)},
      {"pi+,CoulombScat,0", coul(ParticleType::kPionPlus)},
      {"kaon+,CoulombScat,0", coul(ParticleType::kKaonPlus)},
      {"proton,CoulombScat,0", coul(ParticleType::kProton)},
      {"mu-,muBrems,0", &first.rad_brem[0]},      {"mu-,muPairProd,0", &first.rad_pair[0]},
      {"pi+,hBrems,0", &first.rad_brem[1]},     {"pi+,hPairProd,0", &first.rad_pair[1]},
      {"kaon+,hBrems,0", &first.rad_brem[2]},   {"kaon+,hPairProd,0", &first.rad_pair[2]},
      {"proton,hBrems,0", &first.rad_brem[3]},  {"proton,hPairProd,0", &first.rad_pair[3]}};
  struct Seen { int rows = 0, bad = 0; double worst = 0, e = 0; };
  std::map<std::string, Seen> seen;
  char line[512], part[16], proc[32], mat[64];
  int wrong_z = 0, printed = 0;
  while (std::fgets(line, sizeof line, f) != nullptr) {
    int model = 0, i = 0, z = 0;
    double cut = 0, e = 0, want = 0;
    if (std::sscanf(line, "%15[^,],%31[^,],%d,%63[^,],%lf,%lf,%d,%d,%lf", part, proc, &model, mat, &cut, &e, &i,
                    &z, &want)
        != 9) {
      continue;
    }
    const std::string key = std::string(part) + "," + proc + "," + std::to_string(model);
    const auto it = names.find(mat);
    const auto who = ask.find(key);
    if (it == names.end() || who == ask.end()) { continue; }  // the dump program has materials B1 does not
    const int im = it->second;
    if (static_cast<int>(mats[im].z[i] + 0.5) != z) { ++wrong_z; }
    const bool brem = std::string(proc) == "eBrem";
    double a = 0, b = 1;
    for (int s = 0; s < 60; ++s) {
      const double c = 0.5 * (a + b);
      // eBrem goes through the dispatch between its two models, but for 1 GeV itself, where both have an
      // answer and the port gives the energy to the first, as G4RegionModels::SelectIndex does.
      const int k = (brem && !(model == 1 && e <= data::kSeltzerBergerLimit<double>()))
                        ? t->brem_element(im, part[1] == '+', e, c)
                        : in_material(who->second, im).select(e, std::log(e), c);
      (k <= i ? a : b) = c;
    }
    Seen& s = seen[key];
    ++s.rows;
    const double d = std::fabs(a - want);
    if (d > s.worst) {
      s.worst = d;
      s.e = e;
    }
    if (d > 1e-9) {
      ++s.bad;
      if (printed++ < 12) {
        std::printf("  FAIL %s %s %.6g MeV element %d: %.9f, Geant4 %.9f\n", key.c_str(), mat, e, i, a, want);
      }
    }
  }
  std::fclose(f);
  int bad = 0, short_rows = 0;
  for (const auto& q : ask) {
    const Seen& s = seen[q.first];
    bad += s.bad;
    short_rows += (s.rows != 656) ? 1 : 0;
    std::printf("  %-22s %4d thresholds, worst difference %.1e (%.4g MeV)\n", q.first.c_str(), s.rows, s.worst,
                s.e);
  }
  const int let_through = refusals(mats, *t);
  int went_on = 0;
  for (const char* how : {"null", "empty"}) {
    const int rc = std::system((std::string("\"\"") + argv[0] + "\" --without " + how + "\"").c_str());
    went_on += (rc != 3) ? 1 : 0;
  }
  std::printf("  %d faulty tables let through, %d of 2 interactions without a table went on\n", let_through, went_on);
  bad += let_through + went_on;
  bad += wiring(mats, range_cut, *t);
  const bool ok = bad == 0 && short_rows == 0 && wrong_z == 0;
  std::printf("%s: %d comparisons off, %d elements out of order, %d models with rows missing\n",
              ok ? "PASS" : "FAIL", bad, wrong_z, short_rows);
  return ok ? 0 : 1;
}
