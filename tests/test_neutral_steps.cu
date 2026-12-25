// P52 (docs/RISK.md V1076): whole steps of neutrons, pi0, eta and the neutral strange hadrons, `step_neutral` and
// `step_neutral_strange` against the running QBBC's own G4SteppingManager, as tests/test_hadron_steps.cu does it for what
// has a charge.
//
// `ref/settings/neutral_steps.cc` writes the steps. Each starts with the number of interaction lengths Geant4's general
// neutron process brought from the step before and has to end the same: which length was the shortest, how long it was, which
// process it named, the nucleus an elastic scattering hit, both energies and directions, what a capture and a decay make and
// when, the clock, and how many random numbers all that took. What an inelastic reaction or an annihilation at rest makes is
// its model's test's matter (test_bic_calls, test_bert_calls, test_ftfp_calls, test_stopping); that it is handed over, and to
// which model, is this one's.
//
// Usage: test_neutral_steps [oracle csv [metals]], without arguments both recordings. Host only.
#define main hadron_steps_main  // for its tables of cross sections
#include "test_hadron_steps.cu"
#include "step_ends.cuh"
#undef main
#include "data/level_data.cuh"
#include "host/g4data.cuh"
#include "physics/hadronic/deexcitation/corrections.cuh"

namespace {

/// The recorder's order, which is the order the port asks for the lengths in.
enum NeutralSlot : int { kNDecay = 0, kNGeneral, kNElastic, kNInelastic, kNSlots };

struct NeutralTape {
  std::uint64_t step = 0, x = 0;
  bool post = false;
  double left[kNSlots] = {};
  double set_first = 0;
  int lengths = 0, n_lengths = 0, n_post = 0;
  __host__ __device__ real_t uniform() {
    if (!post && n_lengths == lengths) {
      post = true;
      x = (step * 8 + 4) * 0x9E3779B97F4A7C15ull ^ 0x5252525252525252ull;
    }
    if (!post) { return std::exp(-left[n_lengths++]); }
    x += 0x9E3779B97F4A7C15ull;
    if (n_post++ == 0 && set_first > 0) { return set_first; }
    std::uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (static_cast<double>(z >> 11) + 0.5) / 9007199254740992.0;
  }
};

constexpr int kKeep = 40;
/// What the port emits, with the clock of the engine's BufferEmitter.
struct NeutralEmitter {
  Vec3<real_t> pos{};
  int volume = 0, event = 0, last_secondary = -1;
  unsigned int child_count = 0u;
  real_t parent_time = 0, velocity = 0;
  const StepReport<real_t>* report = nullptr;
  struct Sec { int pdg = 0, z = 0, a = 0; double e = 0, t = 0; Vec3<real_t> d{}; } sec[kKeep];
  __host__ __device__ int keep(const Sec& s) {
    if (child_count < kKeep) {
      sec[child_count] = s;
      sec[child_count].t = parent_time + TrackState<real_t>::step_delta_time(report->true_length, velocity);
    }
    ++child_count;
    return 0;
  }
  __host__ __device__ int push(ParticleType t, const Vec3<real_t>& d, real_t e, int, unsigned short = 0) {
    return keep({pdg_code(t), 0, 0, double(e), 0, d});
  }
  __host__ __device__ int push_nucleus(int z, int a, const Vec3<real_t>& d, real_t e, int) { return keep({0, z, a, double(e), 0, d}); }
};

/// The neutron's tables in host memory, as host::upload_neutron_tables makes them for the card.
struct Neutron {
  data::ParticleXsTable<real_t> file[3];
  hxs::PxsDataSet<real_t> set[3];
  hxs::NeutronGeneralTable<real_t> table;
  had::NeutronGeneralXs<real_t> xs;
  data::LevelTableStorage levels;
  bool build(const data::Material<real_t>* mats, int n, had::HadronicWiring<real_t>& w) {
    const hxs::PxsKind kind[3] = {hxs::PxsKind::kNeutronElastic, hxs::PxsKind::kNeutronInelastic, hxs::PxsKind::kNeutronCapture};
    for (int i = 0; i < 3; ++i) {
      if (!hxs::pxs_load<real_t>(kind[i], hxs::neutron<real_t>(), host::g4particlexs_subdir("neutron"), file[i], set[i])) { return false; }
    }
    hxs::ngp_build_table<real_t>(set[0], set[1], set[2], mats, n, table);
    xs.t0 = table.v0.data();
    xs.t1 = table.v1.data();
    xs.t2 = table.v2.data();
    xs.t3 = table.v3.data();
    xs.t4 = table.v4.data();
    xs.n_materials = n;
    w.neutron.elastic = &set[0];
    w.neutron.inelastic = &set[1];
    w.neutron.capture = &set[2];
    const std::string pe = host::g4photon_evaporation_dir();
    if (pe.empty()) { return false; }
    namespace deex = g4gpu::deex;
    data::read_all_level_data(levels, pe, data::kLevelZMax, [](int Z, int A) { return deex::shell_correction(A, Z); },
                              [](int Z, int A) { return deex::level_manager_level_density(Z, A); });
    w.level_data = levels.view();
    return true;
  }
};

bool neutral_species(const std::string& name, ParticleType& t) {
  static const std::map<std::string, ParticleType> known = {
      {"neutron", ParticleType::kNeutron}, {"pi0", ParticleType::kPiZero}, {"kaon0L", ParticleType::kKaonZeroLong},
      {"kaon0S", ParticleType::kKaonZeroShort}, {"lambda", ParticleType::kLambda}, {"sigma0", ParticleType::kSigmaZero},
      {"xi0", ParticleType::kXiZero}, {"eta", ParticleType::kEta}, {"eta_prime", ParticleType::kEtaPrime},
      {"anti_neutron", ParticleType::kAntiNeutron}, {"anti_lambda", ParticleType::kAntiLambda},
      {"anti_sigma0", ParticleType::kAntiSigmaZero}, {"anti_xi0", ParticleType::kAntiXiZero}};
  const auto it = known.find(name);
  if (it == known.end()) { return false; }
  t = it->second;
  return true;
}

const char* neutral_name(ProcessId p, StepStatus s, bool queued) {
  switch (p) {
    case ProcessId::fTransportation: return "Transportation";
    case ProcessId::fHadronElastic: return "hadElastic";
    case ProcessId::fHadronInelastic: return "Inelastic";
    case ProcessId::fNeutronCapture: return "nCapture";
    case ProcessId::fNeutronKiller: return "NeutronGeneralProc";  // its time limit, before it names one of the three
    case ProcessId::fDecay: return "Decay";
    case ProcessId::fHadronAtRest: return queued && s == StepStatus::fAtRestDoItProc ? "hFritiofCaptureAtRest" : "?";
    default: return "?";
  }
}

int neutral_replay(const std::string& path, bool metals) {
  const int show = std::getenv("STEPS_SHOW") != nullptr ? std::atoi(std::getenv("STEPS_SHOW")) : 2;
  auto blocks = std::make_unique<step_blocks::Blocks>();
  auto had_ = std::make_unique<Hadronic>();
  auto n_ = std::make_unique<Neutron>();
  if (!blocks->build(metals) || !had_->build(blocks->table.m, blocks->table.count)
      || !n_->build(blocks->table.m, blocks->table.count, had_->w)) {
    std::printf("FAIL: the materials or Geant4's data\n");
    return 1;
  }
  had::HadronicWiring<real_t>& w = had_->w;
  w.stage = had::HadronicStage::kFinal;
  Scene<real_t> scene{};
  scene.geometry = geom::Geometry<real_t>{blocks->vol, 4, 0};
  scene.materials = blocks->table.m;

  std::ifstream in(path);
  std::string line;
  if (!std::getline(in, line)) {
    std::printf("FAIL: no %s\n", path.c_str());
    return 1;
  }
  std::map<std::string, Tally> tally;
  std::map<std::string, int> seen, wrong_of;
  int steps = 0, wrong = 0, left_out = 0, own_masses = 0, insides = 0;
  struct { unsigned long long step = 0; double left = 0, before = 0; } last;
  while (std::getline(in, line)) {
    std::vector<std::string> f;
    std::stringstream ss(line);
    for (std::string c; std::getline(ss, c, ',');) { f.push_back(c); }
    if (f.size() < 44) { continue; }
    auto v = [&](std::size_t i) { return i < f.size() ? std::strtod(f[i].c_str(), nullptr) : 0.0; };
    auto vec = [&](std::size_t i) { return Vec3<real_t>{v(i), v(i + 1), v(i + 2)}; };
    ParticleType type;
    if (!neutral_species(f[1], type)) { std::printf("FAIL: %s\n", f[1].c_str()); return 1; }
    const bool neutron = type == ParticleType::kNeutron, face = f[4] == "1", at_rest = v(3) == 0;
    const std::string& g4 = f[24];
    const std::string g4_short = g4.size() > 9 && g4.compare(g4.size() - 9, 9, "Inelastic") == 0 ? "Inelastic" : g4;
    const unsigned long long step = std::strtoull(f[0].c_str(), nullptr, 10);

    TrackState<real_t> p{};
    p.species = type;
    p.dir = vec(9);
    p.pos = vec(6);
    if (face) { p.pos = p.pos + geom::kPushDistance<real_t>() * p.dir; }
    p.ekin = v(3);
    p.volume = blocks->volume_of(f[2], v(6));
    int behind = 0;  // a secondary born on a face belongs to the volume it goes into
    const bool born_on = !face && !(geom::step_to_boundary(scene.geometry, p.volume, p.pos, p.dir, behind) > 0);
    if (born_on) { p.pos = p.pos + geom::kPushDistance<real_t>() * p.dir; }
    p.begin(p.pos, p.dir, p.ekin, p.volume, 0u, ProcessId::fNotDefined, v(5), 1);
    p.ngp_left = v(13);
    p.ngp_prev_step = v(14);

    NeutralTape t;
    t.step = step;
    t.set_first = v(23);
    double smallest = 1;
    // A meson that lives no time at all, a rho0 or omega of the eta_prime's, the port decays at once and Geant4 in a step of its own.
    bool inside = false;
    for (std::size_t c = 44; c < f.size(); c += 8) { inside = inside || f[c] == "113" || f[c] == "223"; }
    // A model may leave its sigma0 some 1e-7 off the mass of a sigma0, and Geant4 decays it with that. The port's track has the particle's.
    const double off = std::fabs(v(42) - particle_def<real_t>(type).mass);
    const bool own_mass = off > 1e-9 * v(42);
    own_masses += own_mass;
    for (int k = 0; k < kNSlots; ++k) {
      const double l = v(15 + 2 * k);
      // Of a lifetime of 0 the port asks no number: the length is 0 whatever it is.
      if (l < 0 || (k == kNGeneral && v(13) >= 0) || (at_rest && g4 != "Decay") || (!at_rest && v(16 + 2 * k) < 1e-300)) { continue; }
      t.left[t.lengths++] = l;
      if (l * v(16 + 2 * k) <= 1.0001 * v(26)) { smallest = l; }
    }
    // The number of lengths goes in as exp(-left): what the last bit of that is in the length.
    const double rounding = 1e-12 + 4e-16 / smallest;
    if (rounding > 1e-3) { ++left_out; continue; }

    std::string what;
    double size = 0;
    auto check = [&](const char* name, double d, double limit) {
      Tally& y = tally[name];
      ++y.n;
      if (d <= limit) { y.worst = std::max(y.worst, d); return; }
      ++y.bad;
      if (what.empty()) { what = name; size = d; }
    };
    if (neutron && !at_rest && last.step + 1 == step) {
      check("lengths brought along", last.left < 0 ? (v(12) < 0 ? 0 : 1) : std::fabs(last.left - v(12)) / std::max(1e-6, v(12)), 1e-9);
      if (v(12) >= 0) { check("step before", std::fabs(last.before - v(14)), 2.1 * geom::kPushDistance<real_t>()); }
    }

    NeutralEmitter em;
    StepReport<real_t> r;
    const double mass = particle_def<real_t>(type).mass, e_pre = p.ekin;
    em.parent_time = p.global_time;
    em.velocity = TrackState<real_t>::pre_step_velocity(e_pre, mass);
    em.report = &r;
    real_t deposit = 0;
    bool queued = false;
    had_->cursor = 0;
    const bool alive = neutron || type == ParticleType::kPiZero
                           ? step_neutral(scene, p, type, neutron ? &n_->xs : nullptr, w, t, em, deposit, r, vis::no_capture(), &queued)
                           : step_neutral_strange(scene, p, type, w, t, em, deposit, r, vis::no_capture(), &queued);
    if (e_pre > 0) { p.advance(r.true_length, e_pre, mass); }
    last.step = step;
    last.left = p.ngp_left;
    last.before = p.ngp_prev_step;
    ++steps;
    ++seen[f[1] + " " + g4_short];

    const std::string mine = neutral_name(r.process, r.status, queued);
    const double push = face || born_on || g4 == "Transportation" ? 2.1 * geom::kPushDistance<real_t>() : 0;
    const bool killed = g4 == "NeutronGeneralProc", handed = g4_short == "Inelastic" || g4 == "hFritiofCaptureAtRest";
    check("process", mine == g4_short ? 0 : 1, 0);
    if (mine == g4_short) {
      check("numbers of lengths used", killed || t.n_lengths == t.lengths ? 0 : 1, 0);
      check("length", std::max(0.0, std::fabs(r.true_length - v(26)) - push - 1e-12) / std::max(v(26), 1e-9), rounding);  // 1e-12: a length is the difference of two places
      check("position (mm)", std::max(0.0, distance(p.pos, vec(30)) - push), 1e-9 + rounding * v(26));
      check("handed over", queued == handed ? 0 : 1, 0);
      if (alive && !(p.ekin > 0)) {
        const char* unfit = step_ends::unfit_to_wait(p);
        check(unfit != nullptr ? unfit : "stopped: fit to wait", unfit != nullptr ? 1 : 0, 0);
      }
      check(at_rest ? "status, at rest" : "status", step_ends::same_status(r.status, p.volume, std::atoi(f[25].c_str())) ? 0 : 1, 0);
      if (!handed && f[25] != "0") { check("track status", step_ends::same_track_status(alive, p.ekin, std::atoi(f[38].c_str())) ? 0 : 1, 0); }
      if (!handed || e_pre > 0) { check("time (ns)", std::max(0.0, std::fabs(p.global_time - v(36)) - push / em.velocity) / std::max(1e-3, v(36)), 1e-9 + rounding); }
      if (handed) {
        if (g4_short == "Inelastic") {
          const had::InelasticModel m = had_->item[0].model;
          const std::string name = m == had::InelasticModel::kBinary ? "Binary Cascade" : m == had::InelasticModel::kBertini ? "BertiniCascade" : "FTFP";
          // Where two models share an energy one number chooses, after the target in Geant4 and before it in the port.
          const bool shared = (e_pre >= 1000 && e_pre <= 1500) || (e_pre >= 3000 && e_pre <= 6000);
          if (!shared) { check("model", f[39].find(name) != std::string::npos ? 0 : 1, 0); }
        }
      } else if (inside) {
        ++insides;
      } else if (!killed) {
        check("numbers after the step", t.n_post == std::atoi(f[37].c_str()) ? 0 : 1, 0);
        check("energy after", relative(p.ekin, g4 == "Decay" ? p.ekin : v(29)), 1e-9);
        if (alive) { check("direction", distance(p.dir, vec(33)), 1e-9); }
        check("deposit", std::fabs(deposit - v(27)), 1e-9 * std::max(1e-3, v(27)));
        check("not ionising", std::fabs(r.non_ionizing - v(28)), 1e-9 * std::max(1e-3, v(28)));
        const int n = std::atoi(f[43].c_str());
        check("products", static_cast<int>(em.child_count) == n ? 0 : 1, 0);
        for (int i = 0; i < std::min(n, kKeep) && static_cast<int>(em.child_count) == n; ++i) {
          // G4Decay takes the products from the end of its list.
          const std::size_t c = 44 + 8 * static_cast<std::size_t>(g4 == "Decay" ? n - 1 - i : i);
          const auto& s = em.sec[i];
          const int z = std::atoi(f[c + 1].c_str()), a = std::atoi(f[c + 2].c_str()), pdg = std::atoi(f[c].c_str());
          check("product", s.a > 0 ? (s.z == z && s.a == a ? 0 : 1) : (s.pdg == pdg ? 0 : 1), 0);
          const std::string k = g4 == "Decay" ? f[1] + " Decay " : g4 + " ";
          // Geant4 keeps what the rounding of E^2 - p^2 leaves a boosted photon or neutrino as its mass (V285): sqrt(8 eps) of the parent's energy.
          const double boosted = g4 == "Decay" && decay::particle_mass(pdg) == 0 ? 4.2e-8 * (e_pre + mass) / std::max(1e-3, v(c + 3)) : 0;
          // 5e-12 MeV: a kinetic energy is what two energies of 1 GeV leave.
          const double limit = 1e-9 + boosted + (5e-12 + (own_mass ? 3 * off * (1 + e_pre / mass) : 0)) / std::max(1e-3, v(c + 3));
          check((k + "product's energy").c_str(), std::fabs(s.e - v(c + 3)) / std::max(1e-3, v(c + 3)), limit);
          check((k + "product's direction").c_str(), distance(s.d, vec(c + 4)), own_mass ? 1e-5 : 1e-9);
          check((k + "product's time").c_str(), std::fabs(s.t - v(c + 7)) / std::max(1e-3, v(c + 7)), 1e-9 + rounding);
        }
      }
    }
    if (what.empty()) { continue; }
    ++wrong;
    ++wrong_of[what + ": " + f[1] + " " + g4];
    if (tally[what].shown++ < show) {
      std::printf("  %s (%.2g): step %s %s %s %.6g MeV face %d t %.9g; Geant4 %s l %.9g E %.9g on %s %s/%s, %s numbers, %s products %s %s/%s %.9g\n"
                  "      port %s l %.9g E %.9g numbers %d + %d products %u %d %d/%d %.9g queued %d; lengths",
                  what.c_str(), size, f[0].c_str(), f[1].c_str(), f[2].c_str(), e_pre, face, v(5), g4.c_str(), v(26), v(29), f[39].c_str(),
                  f[40].c_str(), f[41].c_str(), f[37].c_str(), f[43].c_str(), f.size() > 44 ? f[44].c_str() : "-", f.size() > 45 ? f[45].c_str() : "-",
                  f.size() > 46 ? f[46].c_str() : "-", v(47), mine.c_str(), r.true_length, p.ekin, t.n_lengths, t.n_post, em.child_count, em.sec[0].pdg,
                  em.sec[0].z, em.sec[0].a, em.sec[0].e, queued);
      if (own_mass) { std::printf(" mass %.12g", v(42)); }
      for (int k = 0; k < kNSlots; ++k) { std::printf(" [%d] %.6g x %.9g", k, v(15 + 2 * k), v(16 + 2 * k)); }
      std::printf(" begin %.9g before %.9g\n", v(13), v(14));
    }
  }
  for (const auto& kv : tally) {
    std::printf("%s %-32s %6d compared, %5d differ, the others within %.1e\n", kv.second.bad == 0 ? "pass" : "FAIL", kv.first.c_str(), kv.second.n,
                kv.second.bad, kv.second.worst);
  }
  for (const auto& kv : wrong_of) { std::printf("     %6d  %s\n", kv.second, kv.first.c_str()); }
  std::printf("steps:");
  for (const auto& kv : seen) { std::printf(" %s %d;", kv.first.c_str(), kv.second); }
  std::printf("\n");
  bool all = left_out < steps / 100;
  for (const char* k : {"neutron Decay", "neutron hadElastic", "neutron Inelastic", "neutron nCapture", "neutron NeutronGeneralProc", "pi0 Decay",
                        "kaon0L hadElastic", "kaon0L Inelastic", "kaon0S hadElastic", "kaon0S Inelastic", "lambda hadElastic", "lambda Inelastic",
                        "anti_neutron hadElastic", "anti_neutron Inelastic", "anti_neutron hFritiofCaptureAtRest"}) {
    if (seen[k] < 10) { std::printf("FAIL: only %d of %s\n", seen[k], k); all = false; }
  }
  std::printf("%s: %d steps, %d not Geant4's; %d left out, an interaction too near for its number of lengths; %d of a mass of their own, %d with a decay inside the decay\n", wrong == 0 && all ? "PASS" : "FAIL",
              steps, wrong, left_out, own_masses, insides);
  return wrong == 0 && all ? 0 : 1;
}
}  // namespace

/// A neutron stops at every wall of a phantom, whoever scores it, as a photon does not (test_gamma_steps, docs/RISK.md V1244): 11.1.1 looks at the neutron's clock, and may
/// count the length it has left, where a step begins. No cross sections, so that nothing else ends a step.
int neutron_in_a_phantom() {
  SolidScene of;
  of.build(false);
  Scene<real_t> scene{};
  scene.geometry = of.geometry();
  scene.materials = of.flat.materials.m;
  TrackState<real_t> p{};
  p.species = ParticleType::kNeutron;
  p.pos = Vec3<real_t>{step_solids::kApart * static_cast<double>(of.name.size() - 1) - step_solids::kPhantom + 1, 5, 5};
  p.dir = Vec3<real_t>{1, 0, 0};
  p.ekin = 1;
  const int phantom = p.volume = geom::locate(scene.geometry, p.pos);
  int steps = 0, to_equal = 0;
  for (; p.volume == phantom && steps < 100; ++steps) {
    NeutralTape t;
    NeutralEmitter em;
    StepReport<real_t> r;
    em.report = &r;
    real_t deposit = 0;
    const int before = geom::material_at(scene.geometry, p.volume, p.pos);
    step_neutral<real_t>(scene, p, ParticleType::kNeutron, nullptr, had::HadronicWiring<real_t>{}, t, em, deposit, r);
    to_equal += p.volume == phantom && geom::material_at(scene.geometry, p.volume, p.pos) == before;
  }
  const bool ok = of.flat.volumes[static_cast<std::size_t>(phantom)].solid.type == geom::SolidType::kVoxelGrid && steps == step_solids::kCells && to_equal > 0;
  std::printf("%s: a neutron along a row of %d cells of a phantom takes %d steps, %d of them to an equal cell\n", ok ? "PASS" : "FAIL", step_solids::kCells, steps, to_equal);
  return ok ? 0 : 1;
}

int main(int argc, char** argv) {
  if (argc > 1) { return neutral_replay(argv[1], argc > 2 && std::strcmp(argv[2], "metals") == 0); }
  const int a = neutral_replay("ref/oracle/neutral_steps.csv", false), b = neutral_replay("ref/oracle/neutral_steps_metals.csv", true);
  const int c = neutron_in_a_phantom();
  std::printf("%s\n", a + b + c == 0 ? "PASS" : "FAIL");
  return a + b + c;
}
