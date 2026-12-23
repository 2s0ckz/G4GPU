// P58 (docs/RISK.md V1080): one hadronic interaction at a time, the port's side.
//
// A TOOL, not a pipeline test (it has no gate and is on no TESTS line): the counterpart of
// ref/reaction/reaction.cc, which says what the files hold and why the pair exists. It makes each
// interaction with the functions the engine's kernels call and in their order -
// `choose_inelastic_model`, `run_inelastic<model>` (the target, the model, CheckResult), then
// `fill_result` - or `run_at_rest` and `fill_result` for a stopped particle. Host threads, one
// interaction slot each. tools/compare_reaction.pl joins the two outputs.
//
// Usage: tool_reaction_tape <case file> <out.csv> <seed> <threads>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "core/rng.cuh"
#include "data/materials.cuh"
#include "host/hadronic_upload.cuh"
#include "physics/hadronic/interaction_apply.cuh"
#include "physics/hadronic/neutron_wiring.cuh"

using namespace g4gpu;
using real_t = double;
namespace hp = g4gpu::physics::hadronic;
namespace bert = g4gpu::physics::hadronic::bert;
namespace hxs = g4gpu::hadronic::xs;
namespace ftfe = g4gpu::hadronic::ftf::entry;
namespace stop = g4gpu::physics::hadronic::stopping;

namespace {

const int kElements[] = {1,  6,  7,  8,  12, 13, 14, 15, 16, 20, 26, 29, 47,
                         50, 64, 74, 79, 82, 83, 92};

struct Case { int id; char kind; int pdg; double t; int z; long long n; };

struct Acc {
  double n = 0, n2 = 0, ke = 0, ke2 = 0;
  void add(double k, double e) { n += k; n2 += k * k; ke += e; ke2 += e * e; }
  void add(const Acc& o) { n += o.n; n2 += o.n2; ke += o.ke; ke2 += o.ke2; }
};

int species_key(const hp::HadSecondary<real_t>& s) {
  if (!had::secondary_is_nucleus(s)) { return s.pdg; }
  if (s.a == 1) { return (s.z == 1) ? 2212 : 2112; }
  if (s.a <= 4) { return 1000000000 + s.z * 10000 + s.a * 10; }
  return 1;
}

int group_of(int key) {
  if (key == 211 || key == -211) { return 1; }
  if (key == 2212) { return 3; }
  if (key == 2112) { return 4; }
  if (key == 22) { return 5; }
  if (key == 1) { return 7; }
  if (key > 1000000000) { return 6; }
  return 0;
}

int bin_of(double ke) {
  if (!(ke > 1e-3)) { return 0; }
  const int b = 1 + int(std::floor(std::log10(ke / 1e-3) * 10.0));
  return (b > 80) ? 80 : b;
}

struct Tables {
  data::ParticleXsTable<real_t> t[8];
  hxs::PxsDataSet<real_t> p, d, tr, h3, a, n_inel, n_elas, n_cap;
  hxs::BggPionTable<real_t> pion_inel, pion_elas;
  hxs::BggNucleonTable<real_t> nucleon_elas;
  had::InelasticTables<real_t> inelastic{};
  had::ElasticTables<real_t> elastic{};
};

struct Pool {
  std::vector<had::InteractionSlot<real_t>> slots;
  std::vector<ftfe::Workspace> ftf_slots;
  g4gpu::hadronic::ftf::LundTables<double> lund{};
  std::vector<bic::imr::ConcreteChannel> channels;
  deex::FermiPoolStorage fermi_storage;
  had::InteractionPool<real_t> view{};
  void build(int n, const data::LevelTable& lt) {
    slots.resize(static_cast<std::size_t>(n));
    ftf_slots.resize(static_cast<std::size_t>(n));
    channels.resize(bic::imr::kConcreteChannelCount);
    const int n_ch =
        bic::imr::build_concrete_channels(channels.data(), bic::imr::kConcreteChannelCount);
    deex::build_fermi_pool(fermi_storage, lt);
    view.slots = slots.data();
    view.n_slots = n;
    view.bic_channels = channels.data();
    view.n_bic_channels = n_ch;
    view.ftf = ftfe::host_handle(ftf_slots.data(), n, &lund);
    view.fermi = fermi_storage.view();
  }
};

data::Material<real_t> element(int z) {
  data::Material<real_t> m{};
  m.n_elements = 1;
  m.z[0] = z;
  m.n_atoms[0] = 1.0e19;  // atoms/mm3: any positive number, one element
  return m;
}

/// One thread's share of one case, merged under the lock.
struct Tally {
  std::map<int, Acc> acc;
  std::map<int, std::pair<long long, double>> hist;
  std::map<int, long long> res;
  long long none = 0, refused = 0, resampled = 0;
  std::map<int, long long> why;
};

void run_share(const Case& c, unsigned seed, int slot_index, int n_threads, const Tables& tb,
               Pool& pool, const data::LevelTable& lt, Tally& out) {
  const bool ion = c.pdg > 1000000000;
  const int pz = ion ? (c.pdg / 10000) % 1000 : 0, pa = ion ? (c.pdg / 10) % 1000 : 0;
  ParticleType t = ParticleType::kGenericIon;
  if (!ion || pa <= 4) {
    t = particle_type_of_pdg(c.pdg);
    if (t == ParticleType::kNumTypes) { return; }
  }
  const bool bare = (c.kind == 'P' || c.kind == 'C');  // the bare cascade on the isotope Z*1000+A
  const data::Material<real_t> mat = element(bare ? c.z / 1000 : c.z);
  had::InteractionSlot<real_t>& slot = pool.slots[static_cast<std::size_t>(slot_index)];
  hp::HadProjectile<real_t> proj;
  proj.pdg = c.pdg;
  proj.charge = ion ? pz : particle_def<real_t>(t).charge;
  proj.mass = (t == ParticleType::kGenericIon) ? deex::nuclear_mass(pa, pz)
                                               : particle_def<real_t>(t).mass;
  proj.kin_energy = c.t;
  proj.baryon_number = had::baryon_number_of(t, pa);
  hxs::MaterialXs<real_t> mxs{};
  const real_t xs0 = (c.kind == 'R' || bare) ? real_t(0)
                                     : had::inelastic_xs_per_volume<real_t>(
                                           tb.inelastic, mat, t, c.t, pz, pa, mxs);

  for (long long ev = slot_index; ev < c.n; ev += n_threads) {
    Philox<real_t> rng(static_cast<unsigned>(ev), seed + static_cast<unsigned>(c.id) * 7919u,
                       0x5EACu);
    had::InteractionOutcome oc;
    if (bare) {
      const bert::ApplyResult r = bert::apply_yourself<real_t, had::kInteractionSecondaryCap>(
          proj, hp::HadNucleus{c.z / 1000, c.z % 1000}, slot.fs,
          (c.kind == 'P') ? bert::DeexciteChoice::kPreCompound : bert::DeexciteChoice::kCascade,
          bert::default_cascade_params(), bert::default_interface_limits(), slot.bert_model,
          slot.co_global, slot.co_out, slot.co_dex, slot.co_tmp, slot.epo, slot.bert_ws, lt,
          pool.view.fermi, had::preco_workspace_of<real_t>(slot), 0, rng);
      oc.ran = (r.refusal == bert::InterfaceRefusal::kNone && !r.would_throw);
      if (!oc.ran) {
        ++out.refused;
        ++out.why[1000 * int(r.refusal) + 100 * int(r.cascader_refusal) + int(r.fate_refusal)
                  + (r.would_throw ? 100000 : 0)];
        continue;
      }
      for (int i = 0; i < slot.fs.n_secondaries; ++i) {
        slot.pdg_mass[i] = had::definition_mass_of<real_t>(slot.fs.secondaries[i], 0);
      }
    } else if (c.kind == 'R') {
      had::CompositionScratch<real_t> sc{};
      const hp::MaterialComposition<real_t> mc = had::material_composition_of<real_t>(mat, sc);
      stop::AtRestResult ar;
      oc = had::run_at_rest<real_t>(proj, mc, slot, pool.view, slot_index, lt, pool.view.fermi,
                                    had::NuclearMassMeV(), rng, ar);
    } else {
      if (had::range_manager_draws_is_applicable(t)) { (void)rng.uniform(); }
      hp::ModelChoice st;
      const had::InelasticModel m =
          had::choose_inelastic_model<real_t>(t, c.t, proj.baryon_number, rng, st);
      switch (m) {
        case had::InelasticModel::kFtfp:
          oc = had::run_inelastic<real_t, had::InelasticModel::kFtfp>(
              proj, t, mat, tb.inelastic, xs0, slot, pool.view, slot_index, lt, pool.view.fermi,
              pz, pa, rng);
          break;
        case had::InelasticModel::kBertini:
          oc = had::run_inelastic<real_t, had::InelasticModel::kBertini>(
              proj, t, mat, tb.inelastic, xs0, slot, pool.view, slot_index, lt, pool.view.fermi,
              pz, pa, rng);
          break;
        case had::InelasticModel::kBinary:
          oc = had::run_inelastic<real_t, had::InelasticModel::kBinary>(
              proj, t, mat, tb.inelastic, xs0, slot, pool.view, slot_index, lt, pool.view.fermi,
              pz, pa, rng);
          break;
        case had::InelasticModel::kLightIon:
          oc = had::run_inelastic<real_t, had::InelasticModel::kLightIon>(
              proj, t, mat, tb.inelastic, xs0, slot, pool.view, slot_index, lt, pool.view.fermi,
              pz, pa, rng);
          break;
        default:
          break;
      }
    }
    if (oc.refusal != had::HadronicRefusal::kNumHadronicRefusals) {
      ++out.refused;
      ++out.why[static_cast<int>(oc.refusal)];
      if (!oc.ran) { continue; }
    }
    if (!oc.ran) { ++out.none; continue; }
    out.resampled += oc.attempts;
    // The excitation a heavy fragment carries, before FillResult touches it.
    double excit = 0, nexc = 0;
    for (int i = 0; i < slot.fs.n_secondaries; ++i) {
      const hp::HadSecondary<real_t>& s = slot.fs.secondaries[i];
      if (species_key(s) != 1) { continue; }
      const double ex = s.mass - deex::nuclear_mass(s.a, s.z);
      excit += ex;
      if (ex > 1e-3) { nexc += 1; }
    }
    slot.filled = hp::fill_result<real_t, had::kInteractionSecondaryCap,
                                  had::kInteractionSecondaryCap>(
        slot.fs, Vec3<real_t>{0, 0, 1}, real_t(0), real_t(1), had::has_at_rest_arm(t),
        slot.pdg_mass);
    if (slot.filled.status == hp::TrackStatusChange::kAlive && slot.filled.n_secondaries == 0) {
      ++out.none;  // Bertini's NoInteraction and FTFP's unchanged primary: Geant4's own answer
      continue;
    }
    std::map<int, std::pair<double, double>> per;
    double charged = 0, nsec = 0, rA = 0, rZ = 0;
    auto book = [&](int key, double ke, bool is_charged) {
      auto& q = per[key];
      q.first += 1;
      q.second += ke;
      nsec += 1;
      if (is_charged) { charged += ke; }
      auto& h = out.hist[group_of(key) * 100 + bin_of(ke)];
      h.first += 1;
      h.second += ke;
    };
    if (slot.filled.status == hp::TrackStatusChange::kAlive) {
      book(c.pdg, slot.filled.energy, proj.charge != real_t(0));
    }
    for (int i = 0; i < slot.filled.n_secondaries; ++i) {
      const hp::HadSecondary<real_t>& s = slot.filled.secondaries[i];
      const int key = species_key(s);
      bool chg = s.z != 0;
      if (!had::secondary_is_nucleus(s)) {
        const ParticleType st = particle_type_of_pdg(s.pdg);
        chg = st != ParticleType::kNumTypes && particle_def<real_t>(st).charge != real_t(0);
      }
      book(key, s.kin_energy, chg);
      if (key == 1) {
        rA += s.a;
        rZ += s.z;
        ++out.res[s.z * 1000 + s.a];
      }
    }
    for (const auto& kv : per) { out.acc[kv.first].add(kv.second.first, kv.second.second); }
    out.acc[0].add(nsec, slot.filled.local_energy_deposit);
    out.acc[2].add(rA, rZ);
    out.acc[3].add(nexc, excit);
    out.acc[4].add(1, charged);
  }
}

void run_xs(FILE* fx, const Case& c, const Tables& tb) {
  const bool ion = c.pdg > 1000000000;
  const int pz = ion ? (c.pdg / 10000) % 1000 : 0, pa = ion ? (c.pdg / 10) % 1000 : 0;
  ParticleType t = particle_type_of_pdg(c.pdg);
  if (ion && pa > 4) { t = ParticleType::kGenericIon; }
  for (int z : kElements) {
    const data::Material<real_t> mat = element(z);
    for (int k = -40; k <= 50; ++k) {
      const double e = std::pow(10.0, 0.1 * k);
      hxs::MaterialXs<real_t> mxs{};
      const double inel =
          had::inelastic_xs_per_volume<real_t>(tb.inelastic, mat, t, e, pz, pa, mxs);
      std::fprintf(fx, "%d,inelastic,%d,%.17g,%.17g\n", c.pdg, z, e, inel / 1.0e19);
      double elas = 0;
      if (t == ParticleType::kNeutron) {
        elas = had::neutron_sub_xs_per_volume<real_t>(&tb.n_elas, mat, e, std::log(e), mxs);
        const double cap =
            had::neutron_sub_xs_per_volume<real_t>(&tb.n_cap, mat, e, std::log(e), mxs);
        std::fprintf(fx, "%d,capture,%d,%.17g,%.17g\n", c.pdg, z, e, cap / 1.0e19);
      } else {
        elas = had::elastic_xs_per_volume<real_t>(tb.elastic, mat, t, e, mxs, pz, pa);
      }
      std::fprintf(fx, "%d,elastic,%d,%.17g,%.17g\n", c.pdg, z, e, elas / 1.0e19);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::printf("usage: tool_reaction_tape <case file> <out.csv> <seed> <threads>\n");
    return 1;
  }
  const unsigned seed = static_cast<unsigned>(std::strtoul(argv[3], nullptr, 10));
  const int n_threads = std::atoi(argv[4]);

  const std::string pe = host::g4photon_evaporation_dir();
  if (pe.empty()) { std::printf("FAIL: no PhotonEvaporation data\n"); return 1; }
  static data::LevelTableStorage lts;
  data::read_all_level_data(
      lts, pe, data::kLevelZMax, [](int Z, int A) { return deex::shell_correction(A, Z); },
      [](int Z, int A) { return deex::level_manager_level_density(Z, A); });
  const data::LevelTable lt = lts.view();
  static Pool pool;
  pool.build(n_threads, lt);

  static Tables tb;
  using K = hxs::PxsKind;
  const bool got =
      hxs::pxs_load<real_t>(K::kParticleInelastic, hxs::proton<real_t>(),
                            host::g4particlexs_subdir("proton"), tb.t[0], tb.p) &&
      hxs::pxs_load<real_t>(K::kParticleInelastic, hxs::deuteron<real_t>(),
                            host::g4particlexs_subdir("deuteron"), tb.t[1], tb.d) &&
      hxs::pxs_load<real_t>(K::kParticleInelastic, hxs::triton<real_t>(),
                            host::g4particlexs_subdir("triton"), tb.t[2], tb.tr) &&
      hxs::pxs_load<real_t>(K::kParticleInelastic, hxs::he3<real_t>(),
                            host::g4particlexs_subdir("He3"), tb.t[3], tb.h3) &&
      hxs::pxs_load<real_t>(K::kParticleInelastic, hxs::alpha<real_t>(),
                            host::g4particlexs_subdir("alpha"), tb.t[4], tb.a) &&
      hxs::pxs_load<real_t>(K::kNeutronInelastic, hxs::neutron<real_t>(),
                            host::g4particlexs_subdir("neutron"), tb.t[5], tb.n_inel) &&
      hxs::pxs_load<real_t>(K::kNeutronElastic, hxs::neutron<real_t>(),
                            host::g4particlexs_subdir("neutron"), tb.t[6], tb.n_elas) &&
      hxs::pxs_load<real_t>(K::kNeutronCapture, hxs::neutron<real_t>(),
                            host::g4particlexs_subdir("neutron"), tb.t[7], tb.n_cap);
  if (!got) { std::printf("FAIL: G4PARTICLEXS4.0 is incomplete\n"); return 1; }
  hxs::bgg_build_pion_table<real_t>(false, tb.pion_inel);
  hxs::bgg_build_pion_table<real_t>(true, tb.pion_elas);
  hxs::bgg_build_nucleon_table<real_t>(true, tb.nucleon_elas, true);
  tb.inelastic.particle[0] = &tb.p;
  tb.inelastic.particle[1] = &tb.d;
  tb.inelastic.particle[2] = &tb.tr;
  tb.inelastic.particle[3] = &tb.h3;
  tb.inelastic.particle[4] = &tb.a;
  tb.inelastic.neutron = &tb.n_inel;
  tb.inelastic.bgg_pion = &tb.pion_inel;
  tb.elastic.bgg_nucleon = &tb.nucleon_elas;
  tb.elastic.bgg_pion = &tb.pion_elas;

  std::vector<Case> cases;
  {
    std::ifstream in(argv[1]);
    std::string line;
    while (std::getline(in, line)) {
      if (line.empty() || line[0] == '#') { continue; }
      std::istringstream is(line);
      Case c;
      if (is >> c.id >> c.kind >> c.pdg >> c.t >> c.z >> c.n) { cases.push_back(c); }
    }
  }
  const std::string base = argv[2];
  FILE* f = std::fopen(base.c_str(), "w");
  FILE* fh = std::fopen((base + ".hist").c_str(), "w");
  FILE* fr = std::fopen((base + ".res").c_str(), "w");
  FILE* fx = nullptr;
  std::fprintf(f, "id,kind,pdg,T,Z,N,none,key,n,n2,ke,ke2\n");
  std::fprintf(fh, "id,group,bin,count,ke\n");
  std::fprintf(fr, "id,Z,A,count\n");
  for (const Case& c : cases) {
    if (c.kind == 'X') {
      if (fx == nullptr) {
        fx = std::fopen((base + ".xs").c_str(), "w");
        std::fprintf(fx, "pdg,process,Z,E,xs_per_atom\n");
      }
      run_xs(fx, c, tb);
      continue;
    }
    std::vector<Tally> part(static_cast<std::size_t>(n_threads));
    std::vector<std::thread> th;
    for (int i = 0; i < n_threads; ++i) {
      th.emplace_back([&, i]() { run_share(c, seed, i, n_threads, tb, pool, lt, part[i]); });
    }
    for (std::thread& x : th) { x.join(); }
    Tally all;
    for (const Tally& p : part) {
      for (const auto& kv : p.acc) { all.acc[kv.first].add(kv.second); }
      for (const auto& kv : p.hist) {
        all.hist[kv.first].first += kv.second.first;
        all.hist[kv.first].second += kv.second.second;
      }
      for (const auto& kv : p.res) { all.res[kv.first] += kv.second; }
      for (const auto& kv : p.why) { all.why[kv.first] += kv.second; }
      all.none += p.none;
      all.refused += p.refused;
      all.resampled += p.resampled;
    }
    const long long done = static_cast<long long>(all.acc.count(4) ? all.acc[4].n : 0);
    for (const auto& kv : all.acc) {
      std::fprintf(f, "%d,%c,%d,%.10g,%d,%lld,%lld,%d,%.17g,%.17g,%.17g,%.17g\n", c.id, c.kind,
                   c.pdg, c.t, c.z, done, all.none, kv.first, kv.second.n, kv.second.n2,
                   kv.second.ke, kv.second.ke2);
    }
    for (const auto& kv : all.hist) {
      std::fprintf(fh, "%d,%d,%d,%lld,%.10g\n", c.id, kv.first / 100, kv.first % 100,
                   kv.second.first, kv.second.second);
    }
    for (const auto& kv : all.res) {
      std::fprintf(fr, "%d,%d,%d,%lld\n", c.id, kv.first / 1000, kv.first % 1000, kv.second);
    }
    std::fflush(f);
    std::fflush(fh);
    std::fflush(fr);
    std::printf("case %d %c pdg %d T %g Z %d: %lld done, %lld without a final state, %lld "
                "refused, %lld resampled, <n> %.3f\n", c.id, c.kind, c.pdg, c.t, c.z, done,
                all.none, all.refused, all.resampled, done ? all.acc[0].n / done : 0.0);
    for (const auto& kv : all.why) { std::printf("    refusal %d: %lld\n", kv.first, kv.second); }
    std::fflush(stdout);
  }
  std::fclose(f);
  std::fclose(fh);
  std::fclose(fr);
  if (fx != nullptr) { std::fclose(fx); }
  return 0;
}
