// P64 (docs/RISK.md V1125): along a track, interactions happen as often as the path divided by the mean free path says.
//
// The replay tests (test_lepton_steps, test_hadron_steps) hold single steps to Geant4's for the same numbers. They were all
// right while electrons made 1.7% too many photons in lead: the engine draws the distances to the interactions anew at every
// step, and Urban's random step limit looked at them. No single step shows that. The rate over many does.
//
// For a state on a track and one process, the distance to that process takes values up to beyond the longest step,
// equally likely ones, while all other random numbers stay. The step ends at the process if its length is that
// distance. Summed over the distance, that has to be the step's length divided by the mean free path, for any limit that does
// not depend on the distance. The mean free path is the one the step itself uses: a distance of 1e-4 of them, measured.
// A step whose interaction is then rejected (the integral approach) counts as one: the rate is the majorant's.
//
// The same states with a limit that does look, as Geant4's code reads and as the engine had it for a day, have to fail.
//
// Host only.
#define main hadron_steps_main  // for its scene: the ions' tables and the emitter
#include "test_hadron_steps.cu"
#undef main
#include "lepton_exit.cuh"  // the electron's tables

namespace {

/// nvcc compiles the device half of step_lepton too, which books what it refuses.
struct LeptonEmitter : Emitter {
  EmitterBooks books{};
};

/// Philox, but the distance number `forced` is x mean free paths, and with `far` the other distances are out of reach.
template <bool kCarried>
struct Forced {
  Philox<real_t> g;
  int forced = -1;
  double x = 0;
  bool far = false;
  bool lengths = true;  ///< until Urban's limit is asked: the distances come first
  int n = 0;
  const double* rate = nullptr;  ///< kCarried: one over the mean free path of each distance, 0 if unknown
  double nearest = 1e30;         ///< kCarried: the shortest distance so far
  __host__ __device__ real_t uniform() {
    real_t u = g.uniform();
    if (!lengths) { return u; }
    u = n == forced ? std::exp(-x) : (far ? 1e-300 : u);
    if (kCarried && rate != nullptr && n < kSlots && rate[n] > 0) { nearest = std::min(nearest, -std::log(u) / rate[n]); }
    ++n;
    return u;
  }
};
using Fresh = Forced<false>;
using Carried = Forced<true>;
template <typename Rng>
struct Rest {
  Rng* r;
  __host__ __device__ real_t uniform() { return r->uniform(); }
};
}  // namespace

namespace g4gpu::em {
template <typename Rng>
double limit_e(const UrbanCoeffs<double>& c, double l0, double t, double range, double safety, double path, bool pos, Rng& rng,
               double& base, double& min) {
  rng.lengths = false;
  Rest<Rng> s{&rng};
  return urban_step_limit(c, l0, t, range, safety, std::min(path, rng.nearest), pos, s, base, min);
}
template <typename Rng>
double limit_ion(const UrbanCoeffs<double>& c, double l0, double fac, double t, double mass, double range, double safety,
                 double path, Rng& rng, double& lim) {
  rng.lengths = false;
  Rest<Rng> s{&rng};
  return urban_step_limit_heavy(c, l0, fac, t, mass, range, safety, std::min(path, rng.nearest), s, lim);
}
#define G4GPU_TEST_LIMIT(R)                                                                                              \
  template <>                                                                                                            \
  __host__ __device__ inline double urban_step_limit<double, R>(const UrbanCoeffs<double>& c, double l0, double t,       \
                                                                double range, double safety, double path, bool pos,      \
                                                                R& rng, double& base, double& min) {                     \
    return limit_e(c, l0, t, range, safety, path, pos, rng, base, min);                                                  \
  }                                                                                                                      \
  template <>                                                                                                            \
  __host__ __device__ inline double urban_step_limit_heavy<double, R>(                                                   \
      const UrbanCoeffs<double>& c, double l0, double fac, double t, double mass, double range, double safety,           \
      double path, R& rng, double& lim) {                                                                                \
    return limit_ion(c, l0, fac, t, mass, range, safety, path, rng, lim);                                                \
  }
G4GPU_TEST_LIMIT(Fresh)
G4GPU_TEST_LIMIT(Carried)
#undef G4GPU_TEST_LIMIT
}  // namespace g4gpu::em

namespace {

/// Sums over the states of one process: interactions, path / mean free path, and the square of their difference.
struct Rate {
  double made = 0, due = 0, diff2 = 0;
  int states = 0;
  double ratio() const { return made / due; }
  double error() const { return std::sqrt(diff2) / due; }
};

/// @param step  runs one step from a copy of the state: step(rng, report) -> void
template <typename Rng, typename Step>
void at_state(const Step& step, unsigned int key, unsigned int number, std::map<ProcessId, Rate>& rates) {
  double rate_of[kSlots] = {};
  ProcessId process_of[kSlots] = {};
  auto run = [&](int forced, double x, bool far, StepReport<real_t>& r) {
    Rng rng{Philox<real_t>(key, number, 0x7A7Eu)};
    rng.forced = forced;
    rng.x = x;
    rng.far = far;
    if (!far) { rng.rate = rate_of; }
    r = StepReport<real_t>{};
    step(rng, r);
    return double(r.true_length);
  };
  StepReport<real_t> r;
  Philox<real_t> shift(key, number, 0x7A7Fu);
  for (int k = 0; k < kSlots; ++k) {  // which distance is whose, and its mean free path
    const double probe = run(k, 1e-4, true, r);
    if (r.status == StepStatus::fGeomBoundary || r.status == StepStatus::fAlongStepDoItProc) { continue; }
    const ProcessId which = r.process;
    if (which != ProcessId::fIonisation && which != ProcessId::fBremsstrahlung && which != ProcessId::fAnnihilation
        && which != ProcessId::fHadronElastic && which != ProcessId::fHadronInelastic) { continue; }
    // Just above a threshold even 1e-4 mean free paths can be longer than the step: then this was not the process's length.
    if (std::fabs(run(k, 0.5e-4, true, r) / probe - 0.5) > 1e-6) { continue; }
    rate_of[k] = 1e-4 / probe;
    process_of[k] = which;
  }
  for (int k = 0; k < kSlots; ++k) {
    if (!(rate_of[k] > 0)) { continue; }
    // The step without this process. Where the limit looks, the process can win a little beyond it: Urban's limit spreads
    // by a tenth, and 1.6 is six of those. Six values above it and ten below, or 80 where
    // the step is long against the mean free path, so that where the limit does not look the edge
    // falls between two of them and adds no scatter.
    const double without = run(k, 600.0, false, r), rate = rate_of[k];
    const double edge[3] = {0, std::min(600.0, rate * without), std::min(600.0, 1.6 * rate * without)};
    const int parts[2] = {edge[1] > 0.3 ? 80 : 10, 6};
    double made = 0, due = 0;
    const double u = shift.uniform();
    for (int side = 0; side < 2; ++side) {
      const double w = std::exp(-edge[side]) * -std::expm1(edge[side] - edge[side + 1]) / parts[side];
      for (int m = 0; m < parts[side]; ++m) {
        const double x = edge[side] - std::log1p(-(m + u) * w * std::exp(edge[side])), length = run(k, x, false, r);
        // The generator hands over exp(-x), which is rounded to 1e-16.
        if (std::fabs(length * rate - x) < 1e-7 * x + 1e-15) { made += w; }
        due += w * length * rate;
      }
    }
    due += std::exp(-edge[2]) * without * rate;
    Rate& s = rates[process_of[k]];
    s.made += made;
    s.due += due;
    s.diff2 += (made - due) * (made - due);
    ++s.states;
  }
}

const char* process_name(ProcessId p) {
  switch (p) {
    case ProcessId::fIonisation: return "delta ray";
    case ProcessId::fBremsstrahlung: return "photon";
    case ProcessId::fAnnihilation: return "annihilation";
    case ProcessId::fHadronElastic: return "elastic";
    default: return "inelastic";
  }
}

int g_bad = 0;

/// The engine's rates within 0.3%, known to a third of that; the control's outside, where scattering limits the steps.
void judge(const char* who, const char* in, bool limited, const std::map<ProcessId, Rate>& now, const std::map<ProcessId, Rate>& seen) {
  bool control = false;
  for (const auto& [p, a] : now) {
    const Rate& b = seen.at(p);
    const bool ok = std::fabs(a.ratio() - 1) < 0.003 && a.error() < 0.001;
    control = control || std::fabs(b.ratio() - 1) > 0.003 + 3 * b.error();
    std::printf("  %-8s %-6s %-13s %6d states  made / due %.5f +- %.5f %s   where the limit looks: %.5f +- %.5f\n", who, in,
                process_name(p), a.states, a.ratio(), a.error(), ok ? "ok  " : "FAIL", b.ratio(), b.error());
    g_bad += !ok;
  }
  if (now.empty()) { std::printf("  FAIL: %s in %s: no process\n", who, in); ++g_bad; }
  if (limited && !control) { std::printf("  FAIL: %s in %s: the control passes, so this decides nothing\n", who, in); ++g_bad; }
}

}  // namespace

int main() {
  enum { kVacuum, kTheWater, kLead, kMats };
  static data::MaterialTable<real_t> table;
  table.count = 0;
  const int z_h[1] = {1}, z_w[2] = {1, 8}, z_pb[1] = {82};
  const real_t one[1] = {1}, w_w[2] = {real_t(0.111894), real_t(0.888106)};
  data::add_material<real_t>(table, real_t(1e-25), 1, z_h, one, real_t(21.8), real_t(0.7), data::MaterialState::kGas);
  data::add_material<real_t>(table, real_t(1), 2, z_w, w_w, real_t(78));
  data::add_material<real_t>(table, real_t(11.35), 1, z_pb, one, real_t(823));
  const data::Material<real_t>* mats = table.m;

  const int zs[3] = {1, 8, 82};
  auto sb = std::make_unique<data::SBTableSet<real_t>>();
  auto bt = std::make_unique<data::BremsTable<real_t>>();
  auto rt = std::make_unique<em::RangeTable<real_t>>();
  auto urban = std::make_unique<em::UrbanTable<real_t>>();
  auto wv = std::make_unique<em::WentzelLeptonTable<real_t>>();
  auto llt = std::make_unique<em::LeptonLambdaTables<real_t>>();
  auto elements = std::make_unique<em::EmElementSelectors<real_t>>();
  auto shell = std::make_unique<em::ShellTables<real_t>>();
  auto hrt = std::make_unique<em::HadronRangeTable<real_t>>();
  auto hlt = std::make_unique<em::HadronLambdaTables<real_t>>();
  auto had_ = std::make_unique<Hadronic>();
  real_t cuts[kMats];
  for (int i = 0; i < kMats; ++i) { cuts[i] = mats[i].cut_electron; }
  bool ok = data::load_sb_tables<real_t>(host::default_sb_dir(), zs, 3, *sb);
  if (ok) {
    data::build_brems_tables<real_t>(mats, *sb, *bt, kMats);
    em::build_range_table<real_t>(mats, *rt, sb.get(), kMats);
    em::build_urban_table<real_t>(mats, kMats, *urban);
    em::build_wentzel_lepton_table<real_t>(mats, kMats, *wv);
    em::build_shell_tables(*shell);
    em::build_hadron_range_table<real_t>(mats, cuts, *hrt, shell.get(), kMats);
    ok = em::build_lepton_lambda_tables<real_t>(mats, kMats, *sb, real_t(0.7), *llt)
         && host::make_element_selectors<real_t>(mats, kMats, real_t(0.7), *elements)
         && em::build_hadron_lambda_tables<real_t>(mats, kMats, real_t(0.7), *hlt)
         && host::build_hadronic_peaks<real_t>(mats, kMats, *hlt) && had_->build(mats, kMats);
  }
  if (!ok) {
    std::printf("FAIL: no Geant4 data\n");
    return 1;
  }

  std::printf("interactions made / path over mean free path\n");
  for (const int mat : {kTheWater, kLead}) {
    const char* in = mat == kLead ? "lead" : "water";
    // A block in a vacuum, thick enough that no step from its face reaches the other side.
    geom::Volume<real_t> vols[2] = {
        {{geom::SolidType::kBox, {2000, 2000, 2000}}, geom::make_translation<real_t>({0, 0, 0}), 0, kVacuum, 0},
        {{geom::SolidType::kBox, {500, 500, 500}}, geom::make_translation<real_t>({0, 0, 500}), 1, mat, 0}};
    Scene<real_t> s{};
    s.geometry = geom::Geometry<real_t>{vols, 2, 0};
    s.materials = mats;
    s.elements = elements.get();
    s.range_table = rt.get();
    s.brems = bt.get();
    s.sb = sb.get();
    s.msc = urban.get();
    s.wv_lepton = wv.get();
    s.lepton_lambda = llt.get();
    s.hadron_range = hrt.get();
    s.hadron_lambda = hlt.get();
    s.range_cut = real_t(0.7);

    auto start = [&](ParticleType type, double e, unsigned int key) {
      TrackState<real_t> p{};
      p.species = type;
      p.volume = 0;
      p.pos = {0, 0, -1};
      p.dir = {0, 0, 1};
      p.ekin = e;
      p.rng_key = key;
      p.begin(p.pos, p.dir, p.ekin, 0, key, ProcessId::fNotDefined, 0, 1);
      return p;
    };
    // e- and e+: every step in the block of tracks that start with 14 or 1.5 MeV, down to 0.3 MeV. In lead Urban's limit is
    // shorter than the loss's at both, in water only where the track enters below 1.7 MeV.
    for (const int kind : {0, 1, 2, 3}) {
      const bool pos = kind % 2 == 1, slow = kind >= 2;
      std::map<ProcessId, Rate> now, seen;
      for (int i = 0; i < (slow ? 600 : 300); ++i) {
        TrackState<real_t> p = start(pos ? ParticleType::kPositron : ParticleType::kElectron, slow ? 1.5 : 14, 0x11250000u + i);
        for (int k = 0; k < 2000 && p.ekin > 0.3; ++k) {
          auto step = [&](auto& rng, StepReport<real_t>& r) {
            TrackState<real_t> q = p;
            LeptonEmitter em_;
            em_.pos = q.pos;
            real_t d = 0;
            step_lepton(s, q, pos, rng, em_, d, r, vis::no_capture());
          };
          if (p.volume == 1) {
            at_state<Fresh>(step, p.rng_key, p.step, now);
            at_state<Carried>(step, p.rng_key, p.step, seen);
          }
          Philox<real_t> rng(p.rng_key, p.step, 0xB19Du);
          LeptonEmitter em_;
          StepReport<real_t> r;
          real_t d = 0;
          const bool alive = step_lepton(s, p, pos, rng, em_, d, r, vis::no_capture());
          ++p.step;
          if (!alive || p.volume == geom::kOutsideWorld) { break; }
        }
      }
      judge(slow ? (pos ? "e+ 1.5" : "e- 1.5") : (pos ? "e+ 14" : "e- 14"), in, slow || mat == kLead, now, seen);
    }
    // Ions of 100 to 400 MeV per nucleon, the step behind the face. There Urban's limit is a fifth of the transport mean free
    // path, which for an ion is far longer than the range, so the loss's limit ends every step before it and no limit looks at
    // anything. So half of them get what the track can carry from an earlier face, here half of a step's
    // length: the only way to see that the ions' call is right too.
    for (const bool carbon : {false, true}) {
      const ParticleType type = carbon ? ParticleType::kGenericIon : ParticleType::kAlpha;
      std::map<ProcessId, Rate> now, seen;
      for (int i = 0; i < 1500; ++i) {
        TrackState<real_t> p = start(type, (carbon ? 12 : 4) * (100 + 0.2 * i), 0x11260000u + i);
        p.ion_za = carbon ? ion_za_of(6, 12) : static_cast<unsigned short>(0);
        auto step_of = [&](TrackState<real_t>& q, auto& rng, StepReport<real_t>& r) {
          had_->cursor = had_->cursor_mu = 0;
          Emitter em_;
          em_.pos = q.pos;
          real_t d = 0;
          bool queued = false;
          step_hadron(s, q, type, had_->w, rng, em_, d, r, vis::no_capture(), &queued);
        };
        for (int k = 0; k < 10 && p.volume != 1; ++k) {
          Philox<real_t> rng(p.rng_key, p.step, 0xB19Du);
          StepReport<real_t> r;
          step_of(p, rng, r);
          ++p.step;
        }
        if (i % 2 == 1) {
          Philox<real_t> rng(p.rng_key, 0xFFFFu, 0xB19Du);
          StepReport<real_t> r;
          TrackState<real_t> q = p;
          step_of(q, rng, r);
          p.msc_tlimit = 0.5 * r.true_length;
        }
        auto step = [&](auto& rng, StepReport<real_t>& r) {
          TrackState<real_t> q = p;
          step_of(q, rng, r);
        };
        at_state<Fresh>(step, p.rng_key, p.step, now);
        at_state<Carried>(step, p.rng_key, p.step, seen);
      }
      judge(carbon ? "C12" : "alpha", in, true, now, seen);
    }
  }
  std::printf("%s\n", g_bad ? "FAILED" : "PASSED");
  return g_bad ? 1 : 0;
}
