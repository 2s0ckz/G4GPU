// The impact points of the flat Binary cascade tested side by side (bic/flat/impact_points.cuh, docs/RISK.md V1019),
// on the host: two records take the same calls, one throw by throw as Geant4, one with a crew of 32, and after every
// set-up and at the tail the two must agree in every number, the generator's place in its stream included.
//
// Among the set-ups there must be some whose 200 throws all miss, some whose first throw collides, and some whose
// first collision is the last lane's of a warp's call and the first lane's of the next. And the comparison must see
// a crew that counts the second collision instead of the first, one that skips a throw too many, and one whose lanes
// look at two cascades' nuclei.
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "core/rng.cuh"
#include "physics/hadronic/bic/flat/cascade_flat.cuh"

using namespace g4gpu;
namespace bf = g4gpu::bic::flat;

namespace {

constexpr int kN = 256, kP = 1024, kC = 8192;
using Rec = bf::FlatCascade<kN, kP, kC>;

enum Fault : int { kNoFault = 0, kSecondHit, kOneTooMany, kTwoCascades };

/// The crew's lanes one after another.
struct HostCrew {
  static constexpr int kWidth = bf::kPointLanes;
  Vec3<double>* point;
  const bic::CascadeTrack* other;  ///< another cascade's pool, for `kTwoCascades`
  int fault;
  long long* at;                   ///< [k]: calls whose first collision was lane k's; [32]: none
  Vec3<double>* points() const { return point; }
  int first(const bf::PointTrial& t, int n) const {
    int hits = 0, found = n;
    for (int k = 0; k < n; ++k) {
      bf::PointTrial u = t;
      if (fault == kTwoCascades && k % 2 == 1) { u.pool = other; }
      if (!bf::point_collides(u, point[k])) { continue; }
      ++hits;
      if (hits == ((fault == kSecondHit) ? 2 : 1)) {
        found = k;
        break;
      }
    }
    ++at[found < n ? found : 32];
    return (fault == kOneTooMany && found < n) ? found + 1 : found;
  }
};

struct Host {
  std::vector<deex::Vec3d> mom = std::vector<deex::Vec3d>(kN);
  std::vector<double> fermi = std::vector<double>(kN), block = std::vector<double>(bic::kFlatBlock);
  std::vector<bic::NucleusSortEntry> sums = std::vector<bic::NucleusSortEntry>(kN);
  bic::Nucleus3DScratch nsc;
  bf::FlatScratch<kN, kP> scr;
  Host() {
    nsc.momentum = mom.data();
    nsc.fermi_p = fermi.data();
    nsc.test_sums = sums.data();
    nsc.flat_block = block.data();
    nsc.capacity = kN;
  }
};

template <typename T>
bool same(const T& a, const T& b) { return std::memcmp(&a, &b, sizeof(T)) == 0; }

/// Everything a stage reads later, number by number (the records' padding is nobody's).
const char* differs(const Rec& a, const Rec& b) {
  if (!same(a.rng, b.rng)) { return "the generator"; }
  if (a.stage != b.stage || a.steps != b.steps || a.hand_off != b.hand_off) { return "the stage"; }
  if (a.inner_tries != b.inner_tries || a.interaction_counter != b.interaction_counter) { return "the tries"; }
  if (a.have != b.have || a.outcome != b.outcome || a.tail_work != b.tail_work) { return "the outcome"; }
  if (a.colls.n != b.colls.n) { return "the number of collisions"; }
  for (int i = 0; i < a.colls.n; ++i) {
    const auto &p = a.coll_items[i], &q = b.coll_items[i];
    if (!same(p.collision_time, q.collision_time) || p.primary != q.primary || p.target != q.target || p.target2 != q.target2) { return "a collision"; }
  }
  if (a.st.lists.n_pool != b.st.lists.n_pool || a.st.n_final_pushed != b.st.n_final_pushed) { return "the pool"; }
  for (int i = 0; i < a.st.lists.n_pool; ++i) {
    const auto &p = a.pool[i], &q = b.pool[i];
    if (p.pdg != q.pdg || p.list != q.list || p.state != q.state || !same(p.position, q.position) ||
        !same(p.momentum, q.momentum)) {
      return "a track";
    }
  }
  if (!same(a.st.projectile_4mom, b.st.projectile_4mom) || !same(a.st.current_time, b.st.current_time)) {
    return "the cascade's sums";
  }
  return nullptr;
}

struct Case { int pdg; double e; int z, a, n; };

struct Totals {
  long long setups = 0, all_missed = 0, first_hit = 0, differ = 0, throws = 0;
  long long at[33] = {};
  const char* what = nullptr;
};

template <class Crew>
void setup(Rec& c, const bf::FlatEnv& env, Host& h, const Crew& crew) {
  bf::stage_nucleus(c, env, h.nsc, h.scr, crew);
}

void run(const Case& k, const bf::FlatEnv& env, int fault, Totals& t) {
  auto a = std::make_unique<Rec>(), b = std::make_unique<Rec>(), o = std::make_unique<Rec>();
  auto ha = std::make_unique<Host>(), hb = std::make_unique<Host>();
  std::vector<Vec3<double>> points(bf::kPointLanes);
  // Another cascade on the same nuclide, for the lanes that look at the wrong one.
  if (fault == kTwoCascades) {
    bf::flat_start(*o, 0, k.pdg, k.e, k.z, k.a, Philox<double>(9u, 9u, 9u));
    bf::stage_model(*o);
    bf::stage_nucleus(*o, env, ha->nsc, ha->scr);
  }
  for (int n = 0; n < k.n; ++n) {
    const Philox<double> rng(static_cast<uint32_t>(k.a * 100000 + n), 7u, 3u);
    bf::flat_start(*a, n, k.pdg, k.e, k.z, k.a, rng);
    bf::flat_start(*b, n, k.pdg, k.e, k.z, k.a, rng);
    const HostCrew crew{points.data(), o->pool, fault, t.at};
    const char* bad = nullptr;
    auto stage = [&](Rec& c, Host& h, bool crewed) {
      switch (c.stage) {
        case bf::kStModel: bf::stage_model(c); break;
        case bf::kStNucleus:
          if (crewed) { setup(c, env, h, crew); } else { setup(c, env, h, bf::OneByOne{}); }
          break;
        case bf::kStStep:
        case bf::kStStepOut:
          bf::stage_pre(c, env, h.scr);
          if (c.stage != bf::kStStep && c.stage != bf::kStStepOut) { break; }
          if (c.stepping) {
            for (int i = 0; i < c.st.lists.n_pool; ++i) {
              if (c.prestate[i] >= 0) { bf::item_transport(c, i); }
            }
          }
          bf::stage_post(c, env, h.scr);
          break;
        case bf::kStFinishA: bf::stage_finish_a(c, env, h.scr); break;
        case bf::kStFinishB: bf::stage_finish_b(c); break;
        default: return false;
      }
      return true;
    };
    for (int g = 0; g < (1 << 20) && bad == nullptr; ++g) {
      const int before = a->inner_tries;
      const bool nucleus = (a->stage == bf::kStNucleus);
      if (!stage(*a, *ha, false)) { break; }
      stage(*b, *hb, true);
      if (nucleus) {
        const int thrown = a->inner_tries - before;
        ++t.setups;
        t.throws += thrown;
        t.all_missed += (thrown == 200 && !a->have) ? 1 : 0;
        t.first_hit += (thrown == 1 && a->have) ? 1 : 0;
      }
      bad = differs(*a, *b);
    }
    if (bad != nullptr) {
      ++t.differ;
      t.what = bad;
    }
  }
}

int g_failures = 0;
void check(bool ok, const char* what) {
  std::printf("  %s: %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) { ++g_failures; }
}

}  // namespace

int main() {
  std::printf("== the impact points of the flat Binary cascade, side by side ==\n");
  std::vector<bic::imr::ConcreteChannel> ch(bic::imr::kConcreteChannelCount);
  bf::FlatEnv env;
  env.channels = ch.data();
  env.n_channels = bic::imr::build_concrete_channels(ch.data(), bic::imr::kConcreteChannelCount);
  auto buf = std::make_unique<bic::CascadeBuffers>();
  const bic::CascadeSpecies sp = bf::flat_species();
  bic::CascadeRefusal ref;
  for (int p : {211, -211, 111}) {
    for (int j : {2212, 2112}) {
      bic::ensure_meson_buffer(*buf, p, j, sp.mass_of(p), sp.mass_of(j), bic::CascadeSpecies::iso3_of(p),
                               bic::CascadeSpecies::iso3_of(j), sp.pi_plus_mass, sp.proton_mass, ref);
    }
  }
  for (int i : {2212, 2112}) {
    for (int j : {2212, 2112}) {
      bic::ensure_nn_buffer(*buf, ch.data(), env.n_channels, i, j, sp.mass_of(i), sp.mass_of(j), ref);
    }
  }
  env.buffers = buf.get();

  const std::vector<Case> cases = {
      {-211, 1, 8, 16, 400},     {211, 1, 8, 16, 200},      {-211, 20, 8, 16, 1500},  {211, 20, 6, 12, 1500},
      {-211, 100, 8, 16, 2000},  {2112, 20, 8, 16, 1500},   {2212, 60, 8, 16, 1500},  {2212, 1000, 20, 40, 1000},
      {2212, 150, 13, 27, 1000}, {2112, 1000, 82, 208, 150}, {-211, 5, 82, 208, 150}, {211, 300, 26, 56, 500},
      {-211, 10, 1, 2, 300},     {2212, 200, 1, 2, 500},    {-211, 3, 2, 4, 300}};
  Totals all;
  for (const Case& k : cases) {
    Totals t;
    run(k, env, kNoFault, t);
    std::printf("  %5d of %6g MeV on Z %2d A %3d: %4d calls, %6lld set-ups, %7lld throws; no collision in 200: %lld, "
                "first throw: %lld; calls that differ: %lld%s%s\n",
                k.pdg, k.e, k.z, k.a, k.n, t.setups, t.throws, t.all_missed, t.first_hit, t.differ,
                t.what ? ", first in " : "", t.what ? t.what : "");
    all.setups += t.setups;
    all.all_missed += t.all_missed;
    all.first_hit += t.first_hit;
    all.differ += t.differ;
    for (int i = 0; i <= 32; ++i) { all.at[i] += t.at[i]; }
  }
  check(all.differ == 0, "with the crew every set-up, its draws and the cascade after it are the serial ones");
  std::printf("  the crew's first collision on lane 0: %lld, on lane 31: %lld; no collision in a call: %lld\n", all.at[0],
              all.at[31], all.at[32]);
  check(all.all_missed > 0, "there are set-ups whose 200 throws all miss");
  check(all.first_hit > 0, "there are set-ups whose first throw collides");
  check(all.at[31] > 0, "there are calls in which only the last lane finds a collision first");
  check(all.at[32] > 0 && all.at[0] > 0, "there are calls without a collision, and calls that lane 0 ends");

  const char* names[4] = {"", "the second collision counts", "a throw too many is skipped",
                          "a warp's lanes look at two cascades"};
  for (int f = kSecondHit; f <= kTwoCascades; ++f) {
    Totals t;
    run({-211, 100, 8, 16, 300}, env, f, t);
    char line[160];
    std::snprintf(line, sizeof line, "planted: %s - %lld of 300 calls differ", names[f], t.differ);
    check(t.differ > 0, line);
  }
  std::printf("%s\n", g_failures ? "FAILED" : "OK");
  return g_failures ? 1 : 0;
}
