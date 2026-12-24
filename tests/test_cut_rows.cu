// The production cuts of a material stand in its row (docs/RISK.md V1136), as Geant4 has them for each couple of material and G4Region: the same material with
// other cuts is another row. Host only.
//
//  1. THE TABLES. Water with a cut of 0.7 mm and water with 0.05 mm in one scene get, each, the tables it has in a scene of its own, to the last bit; and
//     the two differ, or the first half would say nothing. Where the cut is in no table: Coulomb scattering above the energies its tables begin at. It counts
//     only angles past the limit of multiple scattering, and there no electron of the atom gives such a kick, whatever the cut.
//  2. THE STEPS. The same of whole steps in the row with 0.05 mm: leptons, a muon, a pion and a proton, with elastic scattering.
//  3. WHICH CUT GOES WHERE. Rows of 0.7 mm in which only the electron's or only the proton's range is 0.05 mm. The recoiling nuclei below 70 keV appear with the
//     proton's alone (100 keV a mm: 5 keV). The electron's alone changes nothing, in 11.1.1 neither: G4WentzelVIModel::ComputeTruePathLengthLimit reads it for
//     min(r, c * sqrt(r / c)) where c > r, and that is r.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "core/rng.cuh"
#include "data/materials.cuh"
#include "host/element_selectors_upload.cuh"
#include "host/hadron_lambda_upload.cuh"
#include "host/hadronic_upload.cuh"
#include "host/pe_upload.cuh"
#include "physics/em/hadron_range.cuh"
#include "physics/em/lepton_lambda.cuh"
#include "physics/scene.cuh"
#include "physics/stepper.cuh"

using R = double;
using namespace g4gpu;

namespace {
int g_fails = 0;
void check(bool ok, const char* what) {
  std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
  g_fails += !ok;
}

constexpr R kWide = 0.7, kNarrow = 0.05;  // mm

int add_water(data::MaterialTable<R>& t, R cut_mm) {
  const int z[2] = {1, 8};
  const R w[2] = {0.111894, 0.888106};
  const int i = data::add_material<R>(t, 1.0, 2, z, w, 78.0, cut_mm);
  data::set_nist_stopping<R>(t.m[i], "G4_WATER", nullptr);
  return i;
}

/// Everything a scene needs, made for the materials of @p t.
struct World {
  data::MaterialTable<R> t{};
  em::EmElementSelectors<R> elements{};
  em::HadronRangeTable<R> hrt{};
  em::HadronLambdaTables<R> hadron{};
  em::LeptonLambdaTables<R> lepton{};
  em::WentzelLeptonTable<R> wv{};
  em::UrbanTable<R> urban{};
  em::RangeTable<R> range{};
  data::BremsTable<R> brems{};
  data::SBTableSet<R> sb{};

  bool build(const em::ShellTables<R>& shell) {
    const int zs[2] = {1, 8};
    std::vector<R> cuts;
    for (int i = 0; i < t.count; ++i) { cuts.push_back(t.m[i].cut_electron); }
    if (!data::load_sb_tables<R>(host::default_sb_dir(), zs, 2, sb) || !host::make_element_selectors<R>(t.m, t.count, elements)
        || !em::build_lepton_lambda_tables<R>(t.m, t.count, sb, lepton) || !em::build_hadron_lambda_tables<R>(t.m, t.count, hadron)
        || !host::build_hadronic_peaks<R>(t.m, t.count, hadron)) {
      return false;
    }
    em::build_hadron_range_table<R>(t.m, cuts.data(), hrt, &shell, t.count);
    em::build_wentzel_lepton_table<R>(t.m, t.count, wv);
    em::build_urban_table<R>(t.m, t.count, urban);
    data::build_brems_tables<R>(t.m, sb, brems, t.count);
    em::build_range_table<R>(t.m, range, &sb, t.count);
    return true;
  }
  Scene<R> scene(geom::Volume<R>* vol, int mat) {
    vol[0] = {{geom::SolidType::kBox, {200, 200, 200}}, geom::make_translation<R>({0, 0, 0}), 0, mat, 0};
    Scene<R> s{};
    s.geometry = geom::Geometry<R>{vol, 1, 0};
    s.materials = t.m;
    s.elements = &elements;
    s.hadron_range = &hrt;
    s.hadron_lambda = &hadron;
    s.lepton_lambda = &lepton;
    s.wv_lepton = &wv;
    s.msc = &urban;
    s.range_table = &range;
    s.brems = &brems;
    s.sb = &sb;
    s.scoring_volume = 0;
    return s;
  }
};

struct Emitter {
  EmitterBooks books{};
  Vec3<R> pos{};
  int volume = 0, event = 0;
  unsigned int child_count = 0u;
  int last_secondary = -1;
  R parent_time = 0;
  double sum = 0;
  int nuclei = 0, slow = 0;  ///< recoils, and those below the 70 keV of a cut of 0.7 mm
  __host__ __device__ int push(ParticleType t, const Vec3<R>& d, R e, int, unsigned short za = 0) {
    ++child_count;
    sum += double(e) * (1.0 + double(d.x)) + int(t) + za;
    return 0;
  }
  __host__ __device__ int push_nucleus(int z, int a, const Vec3<R>& d, R e, int ev) {
    ++nuclei;
    slow += e < R(0.07);
    return push(particle_type_of_nucleus(z, a), d, e, ev, ion_za_of(z, a));
  }
};

struct Walk { ParticleType type; const char* name; R ekin; int tracks, steps; };
const Walk kWalks[] = {{ParticleType::kElectron, "e- 10 MeV", 10, 200, 60},       {ParticleType::kElectron, "e- 2 GeV", 2000, 200, 60},
                       {ParticleType::kPositron, "e+ 2 GeV", 2000, 200, 60},      {ParticleType::kMuonMinus, "mu- 5 MeV", 5, 400, 60},
                       {ParticleType::kPionPlus, "pi+ 200 MeV", 200, 400, 60},    {ParticleType::kProton, "proton 400 MeV", 400, 400, 60}};

struct Sum { long steps = 0; int nuclei = 0, slow = 0; double length = 0, first = 0; std::vector<double> all; };

Sum walk(const Scene<R>& scene, const had::HadronicWiring<R>& had, const Walk& w) {
  Sum out;
  for (int i = 0; i < w.tracks; ++i) {
    TrackState<R> p{};
    p.species = w.type;
    p.volume = 0;
    p.event = i;
    p.begin(Vec3<R>{0, 0, -140}, Vec3<R>{0, 0, 1}, w.ekin, 0, 0u, ProcessId::fNotDefined, 0, 1);
    p.pos = Vec3<R>{0, 0, -140};
    p.dir = Vec3<R>{0, 0, 1};
    p.ekin = w.ekin;
    p.rng_key = 0x11360000u + static_cast<unsigned int>(i) * 7919u;
    p.step = 0u;
    for (int s = 0; s < w.steps; ++s) {
      StepReport<R> r;
      Emitter e;
      e.pos = p.pos;
      R d = 0;
      Philox<R> g(p.rng_key, p.step, 0xB19Du);
      const bool lep = w.type == ParticleType::kElectron || w.type == ParticleType::kPositron;
      const bool alive = lep ? step_lepton(scene, p, w.type == ParticleType::kPositron, g, e, d, r) : step_hadron(scene, p, w.type, had, g, e, d, r);
      out.all.insert(out.all.end(), {double(r.true_length), double(d), double(p.ekin), double(p.pos.x), double(p.pos.y), double(p.pos.z), double(p.dir.x),
                                     double(p.dir.z), e.sum, double(e.child_count), double(int(r.process))});
      ++out.steps;
      out.nuclei += e.nuclei;
      out.slow += e.slow;
      out.length += double(r.true_length);
      if (s == 0) { out.first += double(r.true_length); }
      if (!alive || p.volume == geom::kOutsideWorld) { break; }
      ++p.step;
    }
  }
  return out;
}
bool same(const Sum& a, const Sum& b) { return a.all.size() == b.all.size() && std::memcmp(a.all.data(), b.all.data(), a.all.size() * sizeof(double)) == 0; }
}  // namespace

int main() {
  static em::ShellTables<R> shell;
  em::build_shell_tables(shell);
  auto both = std::make_unique<World>(), alone = std::make_unique<World>();
  const int wide = add_water(both->t, kWide), narrow = add_water(both->t, kNarrow);
  const int only_e = add_water(both->t, kWide), only_p = add_water(both->t, kWide);
  both->t.m[only_e].range_cut_electron = kNarrow;
  both->t.m[only_p].range_cut_proton = kNarrow;
  add_water(alone->t, kNarrow);
  if (!both->build(shell) || !alone->build(shell)) { std::printf("FAIL: tables\n"); return 1; }

  std::printf("1. the tables of a row\n");
  int equal = 0, differ = 0, n = 0, without = 0;
  const auto rows = [&](const auto& joint, const auto& own, bool has_cut) {
    ++n;
    equal += std::memcmp(&joint[narrow], &own[0], sizeof own[0]) == 0;
    differ += (std::memcmp(&joint[narrow], &joint[wide], sizeof own[0]) != 0) == has_cut;
    without += !has_cut;
  };
  for (int p = 0; p < 2; ++p) {
    rows(both->lepton.ioni[p], alone->lepton.ioni[p], true);
    rows(both->lepton.brem[p], alone->lepton.brem[p], true);
    rows(both->lepton.coul[p], alone->lepton.coul[p], false);
    rows(both->elements.coul_lepton[p], alone->elements.coul_lepton[p], false);
  }
  for (int r = 0; r < em::kNumHadCoulRows; ++r) {
    rows(both->hadron.coul[r], alone->hadron.coul[r], false);
    rows(both->elements.coul_hadron[r], alone->elements.coul_hadron[r], true);
  }
  for (int r = 0; r < em::kNumHadIoniRows; ++r) { rows(both->hadron.ioni[r], alone->hadron.ioni[r], true); }
  std::printf("  %d tables, %d of them without the cut\n", n, without);
  check(equal == n, "a row's tables do not depend on the rows beside it");
  check(differ == n, "and those with the cut in them differ from the ones of 0.7 mm, the others do not");

  namespace hxs = g4gpu::hadronic::xs;
  auto bn = std::make_unique<hxs::BggNucleonTable<R>>();
  auto bp = std::make_unique<hxs::BggPionTable<R>>();
  hxs::bgg_build_nucleon_table<R>(true, *bn, true);
  hxs::bgg_build_pion_table<R>(true, *bp);
  had::HadronicWiring<R> had{};
  had.elastic.bgg_nucleon = bn.get();
  had.elastic.bgg_pion = bp.get();
  had.hadron_elastic = true;
  std::vector<int> rn(static_cast<int>(had::HadronicRefusal::kNumHadronicRefusals), 0);
  std::vector<double> re(rn.size(), 0.0);
  had.books.count = rn.data();
  had.books.energy = re.data();

  std::printf("2. and 3. the steps in a row\n");
  int slow_p = 0;
  bool electron = true;
  for (const Walk& w : kWalks) {
    geom::Volume<R> vol[5];
    const Sum own = walk(alone->scene(vol, 0), had, w), a = walk(both->scene(vol + 1, narrow), had, w), b = walk(both->scene(vol + 2, wide), had, w);
    const Sum e = walk(both->scene(vol + 3, only_e), had, w), p = walk(both->scene(vol + 4, only_p), had, w);
    std::printf("  %-15s %6ld steps, first step %.6g mm (0.7 mm: %.6g, only e-: %.6g, only p: %.6g), nuclei below 70 keV %d (%d, %d, %d)\n", w.name, a.steps,
                a.first / w.tracks, b.first / w.tracks, e.first / w.tracks, p.first / w.tracks, a.slow, b.slow, e.slow, p.slow);
    check(same(a, own), "the steps of 0.05 mm are those of a scene of its own");
    check(!same(a, b), "and not those of 0.7 mm");
    check(b.slow == 0 && e.slow == 0, "no nucleus below 70 keV with the proton's cut at 0.7 mm");
    slow_p += p.slow;
    electron = electron && same(e, b);
  }
  check(slow_p > 0, "nuclei below 70 keV with the proton's cut alone at 0.05 mm");
  check(electron, "the electron's range alone changes no step");
  std::printf("test_cut_rows: %s\n", g_fails == 0 ? "OK" : "FAILED");
  return g_fails == 0 ? 0 : 1;
}
