// The Binary cascade on a record that holds the heavy nuclei (transport_run_int_binary_heavy.cu's), on the host: every stage as the card
// runs it, the search for new collisions and the widths of the de-excitation shared out over 32 lanes, one lane after another, against
// `bic::apply_yourself` from the same key. Every final state must be the same to the last bit (docs/RISK.md V1025).
//
// The comparison must see a lane whose nucleons are not asked and a pion absorbed with the wrong second nucleon, and the calls must have
// what the shared-out code is for: absorptions, and residuals whose widths the lanes worked out. None may be handed back.
//
// The order of two nucleons' answers in the collision list counts only where their times are equal, and none of the cascades had such a pair
// that mattered. `equal_times` makes one.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "core/rng.cuh"
#include "host/g4data.cuh"
#define G4GPU_DEFINES_LAYOUT  // linked alone, without transport_run.cu (core/layout_tag.cuh)
#include "host/level_upload.cuh"
#include "physics/hadronic/bic/flat/cascade_flat.cuh"
#include "physics/hadronic/interaction_apply.cuh"

using namespace g4gpu;
namespace bf = g4gpu::bic::flat;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
  std::printf("  %s  %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) { ++g_failures; }
}

constexpr int kN = 240, kP = 384, kC = 2304;  // the heavy unit's
using Rec = bf::FlatCascade<kN, kP, kC>;

/// The thread path's slot, on the host.
struct HostStore {
  std::vector<bic::Nucleon> nucleons;
  std::vector<deex::Vec3d> mom;
  std::vector<double> fermi, flat, pfield, nfield;
  std::vector<bic::NucleusSortEntry> sums;
  std::vector<bic::CascadeTrack> pool;
  std::vector<bic::imr::CollisionInitialState> colls;
  std::vector<bic::imr::ConcreteChannel> chans;
  std::vector<bic::CascadeProduct> products, preco;
  std::vector<deex::Fragment> evap, results, step;
  std::vector<deex::DeexProduct> deex_products, pproducts;
  bic::CascadeBuffers buffers;
  bic::BicScratch scratch;
  bic::BicStorage store;
  std::vector<bic::Nucleon> pnucleons;
  std::vector<bic::BlirProduct> spec, casc;
  std::vector<bic::CascadeTrack> initial;
  bic::BlirStorage ion;
  preco::PrecoWorkspace ws;
  HostStore()
      : nucleons(bic::kSlotNucleons), mom(bic::kSlotNucleons), fermi(bic::kSlotNucleons),
        flat(bic::kFlatBlock), pfield(bic::kMaxFieldTable), nfield(bic::kMaxFieldTable),
        sums(bic::kSlotNucleons), pool(bic::kSlotPoolCap), colls(bic::kSlotCollisionCap),
        chans(bic::imr::kConcreteChannelCount), products(bic::kSlotProductCap),
        preco(bic::kSlotPrecoCap), evap(4096), results(1024), step(512), deex_products(1024),
        pproducts(1024), pnucleons(bic::kSlotNucleons), spec(bic::kSlotSpectatorCap),
        casc(bic::kSlotCascaderCap), initial(bic::kSlotInitialCap) {
    store.nucleons = nucleons.data();
    store.scratch.momentum = mom.data();
    store.scratch.fermi_p = fermi.data();
    store.scratch.test_sums = sums.data();
    store.scratch.flat_block = flat.data();
    store.scratch.capacity = bic::kSlotNucleons;
    store.proton_field = pfield.data();
    store.neutron_field = nfield.data();
    store.field_capacity = bic::kMaxFieldTable;
    store.cascade.pool = pool.data();
    store.cascade.pool_capacity = bic::kSlotPoolCap;
    store.cascade.collisions = colls.data();
    store.cascade.collision_capacity = bic::kSlotCollisionCap;
    store.cascade.channels = chans.data();
    store.cascade.n_channels =
        bic::imr::build_concrete_channels(chans.data(), bic::imr::kConcreteChannelCount);
    store.cascade.buffers = &buffers;
    store.cascade.scratch = &scratch;
    store.cascade.products = products.data();
    store.cascade.product_capacity = bic::kSlotProductCap;
    store.cascade.preco_products = preco.data();
    store.cascade.preco_capacity = bic::kSlotPrecoCap;
    ws.deex.evap_list = evap.data();
    ws.deex.evap_capacity = 4096;
    ws.deex.results = results.data();
    ws.deex.results_capacity = 1024;
    ws.deex.step = step.data();
    ws.deex.step_capacity = 512;
    ws.deex.products = deex_products.data();
    ws.deex.products_capacity = 1024;
    ws.products = pproducts.data();
    ws.products_capacity = 1024;
    ion.projectile_nucleons = pnucleons.data();
    ion.target_nucleons = nucleons.data();
    ion.scratch = store.scratch;
    ion.proton_field = pfield.data();
    ion.neutron_field = nfield.data();
    ion.field_capacity = bic::kMaxFieldTable;
    ion.cascade = store.cascade;
    ion.spectators = spec.data();
    ion.spectator_capacity = bic::kSlotSpectatorCap;
    ion.cascaders = casc.data();
    ion.cascader_capacity = bic::kSlotCascaderCap;
    ion.initial = initial.data();
    ion.initial_capacity = bic::kSlotInitialCap;
  }
};

struct Totals {
  long long searches = 0, absorptions = 0, scatterings = 0, evaporated = 0;
};
enum Fault : int { kNoFault = 0, kLaneNotAsked, kWrongPartner };

/// The warp's lanes one after another, the last first: what a lane finds must not depend on the others. And the faults.
struct HostSearch {
  static constexpr bool kCrew = true;
  bf::SearchCrew* crew;
  double *absorb_time, *scatter_time;
  int* partner;
  int fault;
  Totals* total;
  void run(const bf::SearchTask& t) const {
    for (int l = bf::kSearchLanes - 1; l >= 0; --l) { bf::search_lane(t, l, *crew); }
    ++total->searches;
    for (int l = 0; l < bf::kSearchLanes; ++l) {
      for (unsigned int b = crew->absorbs[l]; b != 0; b &= b - 1) { ++total->absorptions; }
      for (unsigned int b = crew->scatters[l]; b != 0; b &= b - 1) { ++total->scatterings; }
    }
    if (fault == kLaneNotAsked) { crew->absorbs[3] = crew->scatters[3] = 0; }
    if (fault == kWrongPartner) {
      for (int i = 0; i < t.n_pool; ++i) {
        for (int j = i + 1; j < t.n_pool; ++j) {
          if (t.pool[j].list == bic::kListTarget) { partner[i] = j; break; }
        }
      }
    }
  }
};

struct Bench {
  const data::LevelTable& lt;
  const deex::FermiPool& fp;
  bf::FlatEnv env;
  std::unique_ptr<HostStore> store = std::make_unique<HostStore>();
  std::unique_ptr<Rec> rec = std::make_unique<Rec>();
  std::unique_ptr<bf::FlatScratch<kN, kP>> scr = std::make_unique<bf::FlatScratch<kN, kP>>();
  std::unique_ptr<bf::SearchCrew> search = std::make_unique<bf::SearchCrew>();
  std::unique_ptr<deex::WidthCrew> widths = std::make_unique<deex::WidthCrew>();
  std::unique_ptr<bic::BicFinalState> fs = std::make_unique<bic::BicFinalState>();
  std::vector<double> ta = std::vector<double>(kP), ts = std::vector<double>(kP);
  std::vector<int> pa = std::vector<int>(kP);
};

/// The final state as one number: every product's species and all bits of its energy and direction.
unsigned long long hash_of(const bic::BicFinalState& fs) {
  unsigned long long h = 0xCBF29CE484222325ull;
  const auto mix = [&](const void* p, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) { h = (h ^ static_cast<const unsigned char*>(p)[i]) * 0x100000001B3ull; }
  };
  const int status = static_cast<int>(fs.status);
  mix(&status, sizeof status);
  mix(&fs.energy_change, sizeof fs.energy_change);
  mix(&fs.n_secondaries, sizeof fs.n_secondaries);
  for (int i = 0; i < fs.n_secondaries; ++i) {
    const auto& s = fs.secondaries[i];
    mix(&s.pdg, sizeof s.pdg);
    mix(&s.kin_energy, sizeof s.kin_energy);
    mix(&s.direction, sizeof s.direction);
  }
  return h;
}

unsigned long long by_thread(Bench& b, int pdg, double ekin, int z, int a, unsigned key) {
  physics::hadronic::HadProjectile<double> p;
  p.pdg = pdg;
  p.mass = (pdg == 2212) ? units::proton_mass_c2<double>() : (pdg == 2112) ? units::neutron_mass_c2<double>() : bic::pdg_mass_pion_charged();
  p.charge = (pdg == 2212 || pdg == 211) ? 1.0 : (pdg == -211) ? -1.0 : 0.0;
  p.kin_energy = ekin;
  p.baryon_number = (pdg == 2212 || pdg == 2112) ? 1 : 0;
  const physics::hadronic::HadNucleus t{z, a, 0};
  Philox<double> rng(key, 7u, had::kInteractionRngPurpose);
  bic::BicRefusal ref;
  bic::BicReport rep;
  bic::apply_yourself(p, t, b.lt, b.fp, b.store->ws, b.store->store, rng, *b.fs, ref, rep);
  return ref.any() ? 1 : hash_of(*b.fs);
}

/// The stages in the drain's order. Returns 0 for a call that was handed back.
unsigned long long by_stages(Bench& b, int pdg, double ekin, int z, int a, unsigned key, int fault, Totals& total) {
  Rec& c = *b.rec;
  const HostSearch search{b.search.get(), b.ta.data(), b.ts.data(), b.pa.data(), fault, &total};
  const bf::WidthsByWarp widths{b.widths.get()};
  bf::flat_start(c, 0, pdg, ekin, z, a, Philox<double>(key, 7u, had::kInteractionRngPurpose));
  bf::flat_set_key(c, key, 7u);
  b.widths->go = 0;  // `work` sets it, and on the host nobody takes it back
  for (int guard = 0; guard < 100000; ++guard) {
    switch (c.stage) {
      case bf::kStModel: bf::stage_model(c); break;
      case bf::kStNucleus: bf::stage_nucleus(c, b.env, b.store->store.scratch, *b.scr); break;
      case bf::kStStep:
      case bf::kStStepOut:
        bf::stage_pre(c, b.env, *b.scr);
        if (c.stage != bf::kStStep && c.stage != bf::kStStepOut) { break; }
        if (c.stepping) {
          for (int i = 0; i < c.st.lists.n_pool; ++i) { if (c.prestate[i] >= 0) { bf::item_transport(c, i); } }
        }
        bf::stage_post(c, b.env, *b.scr, search);
        break;
      case bf::kStFinishA: bf::stage_finish_a(c, b.env, *b.scr); break;
      case bf::kStFinishB: bf::stage_finish_b(c); break;
      case bf::kStTail:
        if (c.tail_work == bf::kTailPrecompound) {
          b.fs->clear();
          if (!bf::flat_tail_precompound(c, b.lt, b.fp, b.store->ws, *b.fs, nullptr, widths)) { return 0; }
          return hash_of(*b.fs);
        }
        if (!bf::stage_tail(c, b.store->store.cascade, b.store->scratch.decay_list, bic::kCascadeMaxScratch, b.lt, b.fp, b.store->ws,
                            nullptr, 0, widths)) {
          break;  // back to a stage, or handed back: the switch finds out
        }
        return bf::flat_pack_nucleon(c, b.store->store.cascade, *b.fs) ? hash_of(*b.fs) : 0;
      default: return 0;
    }
  }
  return 0;
}

/// Nucleons at the same depth before a track along z, so that all their collisions have the same time to the bit: the only case in which the
/// order of the list counts, and one that 2,160 cascades did not have. In places 5, 9, 37 and 70 of the pool, which are three lanes and three
/// rows; the rest of the pool is out of reach. Returns the number of equal times, or -1 when the list is not that of the thread path's loop.
int equal_times(Bench& b, int pdg, int second_pdg) {
  Totals t;
  struct Item { double time; int primary, target, target2, generator; };
  std::vector<Item> list[2];
  int next[2] = {-1, -1};
  for (int way = 0; way < 2; ++way) {
    Rec& c = *b.rec;
    bf::flat_start(c, 0, pdg, 200.0, 82, 208, Philox<double>(1u, 7u, had::kInteractionRngPurpose));
    const bic::CascadeSpecies sp = bf::flat_species();
    c.colls.clear();  // `flat_start` leaves the last cascade's; the set-up of a nucleus empties it
    c.st.lists.n_pool = 80;
    for (int i = 0; i < 80; ++i) {
      bic::CascadeTrack& k = c.st.lists.pool[i];
      k = bic::CascadeTrack{};
      k.pdg = (i == 0) ? pdg : (i % 2) ? 2112 : second_pdg;
      k.charge = (k.pdg == 2212 || k.pdg == 211) ? 1 : (k.pdg == -211) ? -1 : 0;
      k.pdg_mass = sp.mass_of(k.pdg);
      const double p = (i == 0) ? 300.0 : 0.0;
      k.momentum = bic::imr::LorentzVector(deex::Vec3d{0.0, 0.0, p}, std::sqrt(p * p + k.pdg_mass * k.pdg_mass));
      const double side = (i == 5) ? 0.4 : (i == 9) ? -0.4 : (i == 37) ? 0.3 : (i == 70) ? -0.3 : 50.0;
      k.position = (i == 0) ? deex::Vec3d{0.0, 0.0, 0.0} : deex::Vec3d{side * 1e-12, 0.0, 3e-12};  // fm in mm
      k.list = (i == 0) ? bic::kListSecondary : bic::kListTarget;
    }
    const int track = 0;
    bic::CascadeRefusal ref;
    if (way == 0) {
      bf::flat_find_collisions(c.st, c.colls, &track, 1, b.env, c.prop, c.rng, *b.scr, ref);
    } else {
      const HostSearch search{b.search.get(), b.ta.data(), b.ts.data(), b.pa.data(), kNoFault, &t};
      bf::flat_find_collisions(c.st, c.colls, &track, 1, b.env, c.prop, c.rng, *b.scr, ref, search);
    }
    for (int i = 0; i < c.colls.n; ++i) {
      const auto& e = c.colls.items[i];
      list[way].push_back({e.collision_time, e.primary, e.target, e.target2, e.generator});
    }
    const int n = c.colls.next_collision();
    next[way] = n < 0 ? -1 : c.colls.items[n].target;
  }
  if (list[0].size() != list[1].size() || next[0] != next[1]) { return -1; }
  int equal = 0;
  for (std::size_t i = 0; i < list[0].size(); ++i) {
    const Item &x = list[0][i], &y = list[1][i];
    if (x.time != y.time || x.primary != y.primary || x.target != y.target || x.target2 != y.target2 || x.generator != y.generator) { return -1; }
    equal += i > 0 && x.time == list[0][i - 1].time;
  }
  return equal;
}

struct Case {
  int pdg;
  double e;
  int z, a, n;
};

}  // namespace

int main() {
  std::printf("== the Binary cascade on heavy targets, its long stages shared out ==\n");
  const std::string pe = host::g4photon_evaporation_dir();
  if (pe.empty()) {
    std::printf("  skipped: no PhotonEvaporation dataset\nOK\n");
    return 0;
  }
  static data::LevelTableStorage lts;
  data::read_all_level_data(
      lts, pe, data::kLevelZMax, [](int z, int a) { return deex::shell_correction(a, z); },
      [](int z, int a) { return deex::level_manager_level_density(z, a); });
  const data::LevelTable lt = lts.view();
  static deex::FermiPoolStorage fps;
  deex::build_fermi_pool(fps, lt);
  const deex::FermiPool fp = fps.view();
  Bench b{lt, fp};
  auto buf = std::make_unique<bic::CascadeBuffers>();
  const bic::CascadeSpecies sp = bf::flat_species();
  bic::CascadeRefusal ref;
  HostStore& hs = *b.store;
  for (int p : {211, -211, 111}) {
    for (int j : {2212, 2112}) {
      bic::ensure_meson_buffer(*buf, p, j, sp.mass_of(p), sp.mass_of(j), bic::CascadeSpecies::iso3_of(p), bic::CascadeSpecies::iso3_of(j),
                               sp.pi_plus_mass, sp.proton_mass, ref);
    }
  }
  for (int i : {2212, 2112}) {
    for (int j : {2212, 2112}) {
      bic::ensure_nn_buffer(*buf, hs.chans.data(), hs.store.cascade.n_channels, i, j, sp.mass_of(i), sp.mass_of(j), ref);
    }
  }
  b.env.channels = hs.chans.data();
  b.env.n_channels = hs.store.cascade.n_channels;
  b.env.buffers = buf.get();
  b.env.k_steps = 1024;

  const std::vector<Case> cases = {{2212, 1000, 82, 208, 200}, {2112, 1000, 82, 208, 200}, {2112, 150, 82, 208, 400}, {2112, 30, 82, 208, 300},
                                   {-211, 300, 82, 208, 200},  {211, 60, 82, 208, 200},   {2212, 1400, 92, 238, 60}, {2212, 200, 47, 107, 300},
                                   {-211, 100, 29, 65, 300}};
  Totals all;
  long long unlike = 0, handed = 0, refused = 0;
  std::vector<unsigned long long> pions;  // the thread path's answers of the pion case, for the faults
  for (const Case& k : cases) {
    int d = 0, h = 0;
    for (int i = 0; i < k.n; ++i) {
      const unsigned key = 16777216u * 3u + 1000003u * static_cast<unsigned>(k.e) + static_cast<unsigned>(i);
      const unsigned long long x = by_thread(b, k.pdg, k.e, k.z, k.a, key);
      const unsigned long long y = by_stages(b, k.pdg, k.e, k.z, k.a, key, kNoFault, all);
      all.evaporated += b.widths->go;
      if (k.pdg == -211 && k.z == 82) { pions.push_back(x); }
      refused += x == 1;
      h += y == 0;
      d += x != 1 && y != 0 && x != y;
    }
    std::printf("  %5d of %4g MeV on Z %2d A %3d: %3d calls, %d unlike the thread path, %d handed back\n", k.pdg, k.e, k.z, k.a, k.n, d, h);
    unlike += d;
    handed += h;
  }
  std::printf("  %lld searches found %lld absorptions and %lld scatterings; the lanes worked out the widths in %lld calls; %lld refused by the thread path\n",
              all.searches, all.absorptions, all.scatterings, all.evaporated, refused);
  check(unlike == 0, "every final state is the thread path's to the last bit");
  check(handed == 0 && refused == 0, "and none is handed back or refused");
  check(all.absorptions > 0 && all.scatterings > 0 && all.evaporated > 0, "pions were absorbed, nucleons scattered and residuals evaporated by the lanes");

  // A proton finds scatterings only, a pion absorptions and scatterings.
  const int by_proton = equal_times(b, 2212, 2212), by_pion = equal_times(b, 211, 2212);
  std::printf("  nucleons at equal depth: %d and %d collisions at the time of the one before\n", by_proton, by_pion);
  check(by_proton >= 3 && by_pion >= 3, "collisions at equal times stand in the list in the order of the thread path");

  const char* names[3] = {"", "a lane's nucleons are not asked", "a pion is absorbed with the wrong second nucleon"};
  for (int f = kLaneNotAsked; f <= kWrongPartner; ++f) {
    Totals t;
    int d = 0;
    for (std::size_t i = 0; i < pions.size(); ++i) {
      const unsigned key = 16777216u * 3u + 1000003u * 300u + static_cast<unsigned>(i);
      d += by_stages(b, -211, 300, 82, 208, key, f, t) != pions[i];
    }
    char line[160];
    std::snprintf(line, sizeof line, "planted: %s - %d of %zu calls differ", names[f], d, pions.size());
    check(d > 0, line);
  }
  std::printf("%s\n", g_failures ? "FAILED" : "OK");
  return g_failures ? 1 : 0;
}
