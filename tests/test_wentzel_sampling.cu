// One step's scattering of Geant4 11.1.1's own G4WentzelVIModel, call by call on the same random numbers (P52, P62,
// docs/RISK.md V1060): 14,040 steps of mu+-, pi+-, K+-, p, pbar in water, bone and lead. Direction, displacement and the
// count of random numbers drawn. The oracle is ref/version_diff/dump_em.cc (ref/oracle/em1110_scatter.csv); this is part
// 7 of P62's test_em_1150.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "data/materials.cuh"
#include "data/nist_materials.hh"
#include "physics/em/wentzel_msc.cuh"

using namespace g4gpu;
using R = double;

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "pass" : "FAIL", what.c_str());
  if (!ok) { ++fails; }
}

/// The dumper's random sequence.
struct Tape {
  std::uint64_t state = 0;
  long count = 0;
  explicit Tape(std::uint64_t s) : state(s) {}
  double uniform() {
    ++count;
    std::uint64_t x = (state += 0x9E3779B97F4A7C15ull);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    x ^= x >> 31;
    const double u = static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
    return u > 0.0 ? u : 1.0 / 18014398509481984.0;
  }
};

/// A file of the oracle: rows of named columns.
struct Csv {
  std::map<std::string, int> column;
  std::vector<std::vector<std::string>> rows;
  explicit Csv(const char* name) {
    const char* env = std::getenv("G4GPU_ORACLE");
    const std::string path = std::string(env && *env ? env : "ref/oracle") + "/em1110_" + name;
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) {
      std::printf("FAIL no %s: ref/version_diff/dump_em.cc writes it\n", path.c_str());
      ++fails;
      return;
    }
    static char line[4096];
    while (std::fgets(line, sizeof line, f)) {
      if (line[0] == '#') { continue; }
      std::vector<std::string> cells(1);
      for (const char* c = line; *c && *c != '\n' && *c != '\r'; ++c) {
        if (*c == ',') { cells.emplace_back(); } else { cells.back() += *c; }
      }
      if (column.empty()) {
        for (std::size_t i = 0; i < cells.size(); ++i) { column[cells[i]] = static_cast<int>(i); }
      } else {
        rows.push_back(cells);
      }
    }
    std::fclose(f);
  }
  const std::string& text(std::size_t r, const char* c) const { return rows[r][static_cast<std::size_t>(column.at(c))]; }
  double num(std::size_t r, const char* c) const { return std::strtod(text(r, c).c_str(), nullptr); }
};

struct Beam { ParticleType type; ParticleDef<R> def; int z, a; };
Beam beam(const std::string& n) {
  for (int i = 0; i < static_cast<int>(ParticleType::kNumTypes); ++i) {
    const auto t = static_cast<ParticleType>(i);
    if (n == particle_name(t)) { return {t, particle_def<R>(t), 0, 0}; }
  }
  std::printf("FAIL no species %s\n", n.c_str());
  std::exit(1);
}
int material(const std::string& n) {
  return n == "G4_WATER" ? static_cast<int>(data::kWater) : static_cast<int>(data::kBoneCompact);
}
bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol * std::fmax(std::fabs(a), std::fabs(b)); }
/// The third material of scatter.csv, which the port's B1 set does not have.
int add_lead(data::MaterialTable<R>& t) {
  for (int i = 0; i < g4::nist::kNumNistMaterials; ++i) {
    const g4::nist::NistMaterial& e = g4::nist::kNistMaterials[i];
    if (std::strcmp(e.name, "G4_Pb") != 0) { continue; }
    const int z[1] = {82};
    const R w[1] = {1};
    return data::add_material<R>(t, e.density_g_cm3, 1, z, w, e.mean_excitation_eV, R(0.7), data::MaterialState::kSolid);
  }
  return -1;
}
void scatter() {
  const Csv f("scatter.csv");
  data::MaterialTable<R> t{};
  data::build_b1_materials<R>(t.m);
  t.count = data::kNumMaterials;
  const int lead = add_lead(t);
  int wrong = 0, sums = 0, singles = 0, lateral = 0, worst_row = -1;
  std::map<std::string, int> bad;
  for (std::size_t r = 0; r < f.rows.size(); ++r) {
    const Beam b = beam(f.text(r, "particle"));
    const auto& mm = t.m[f.text(r, "material") == "G4_Pb" ? lead : material(f.text(r, "material"))];
    em::WentzelMscState<R> st{};
    st.pre_kin_energy = f.num(r, "energy_MeV");
    st.eff_kin_energy = f.num(r, "eff_MeV");
    st.t_path = f.num(r, "true_path");
    st.z_path = f.num(r, "z_path");
    st.lambda_eff = f.num(r, "lambda_eff");
    st.cos_theta_min = 1 - f.num(r, "omc_min");
    st.cos_tet_max_nuc = 1 - f.num(r, "omc_nuc");
    st.single_scattering_mode = f.num(r, "single") != 0;
    const double cut = f.num(r, "cut_MeV");
    em::WentzelElementXs<R> els{};
    // A step of single scatters keeps the sums it started with.
    const double at = st.single_scattering_mode ? st.pre_kin_energy : st.eff_kin_energy;
    em::wv_transport_xs(mm, b.def, b.type, R(at), R(cut), R(-1), st.cos_theta_min, st.cos_tet_max_nuc, els, st.xtsec);
    if (!near(st.xtsec, f.num(r, "xtsec"), 1e-7)) { ++sums; }
    st.xtsec = f.num(r, "xtsec");
    const bool lat = f.num(r, "lat") != 0;
    singles += st.single_scattering_mode;
    lateral += lat;
    Tape rng((static_cast<std::uint64_t>(f.num(r, "call")) << 20) + 17);
    const auto o = em::wv_sample_scattering<R>(mm, b.def, b.type, st, els, cut, R(-1), Vec3<R>{0, 0, 1}, lat, rng);
    const double omc = o.dir.z > 0 ? (o.dir.x * o.dir.x + o.dir.y * o.dir.y) / (1 + o.dir.z) : 1 - o.dir.z;
    const double tol = 1e-6 * std::sqrt(std::max(f.num(r, "omc"), 1e-20)), len = 1e-7 * st.t_path;
    const bool ok = rng.count == static_cast<long>(f.num(r, "draws")) && near(omc, f.num(r, "omc"), 1e-6) &&
                    std::fabs(o.dir.x - f.num(r, "x")) < tol && std::fabs(o.dir.y - f.num(r, "y")) < tol &&
                    (!lat || (std::fabs(o.displacement.x - f.num(r, "dx")) < len && std::fabs(o.displacement.y - f.num(r, "dy")) < len &&
                              std::fabs(o.displacement.z - f.num(r, "dz")) < len));
    if (!ok) {
      ++bad[f.text(r, "particle") + " " + f.text(r, "material")];
      if (wrong++ == 0) { worst_row = static_cast<int>(r); }
    }
  }
  std::string where;
  for (const auto& b : bad) { where += ", " + std::to_string(b.second) + " " + b.first; }
  if (worst_row >= 0) {
    where += "; first at";
    for (const auto& c : f.rows[worst_row]) { where += " " + c; }
  }
  check(f.rows.size() > 14000 && wrong == 0 && sums == 0,
        "multiple scattering: " + std::to_string(f.rows.size()) + " steps (" + std::to_string(singles) + " single only, " +
            std::to_string(lateral) + " displaced), " + std::to_string(sums) + " other sums, " + std::to_string(wrong) + " differ" + where);
}
}  // namespace

int main() {
  scatter();
  std::printf("%s: %d failures\n", fails == 0 ? "PASS" : "FAIL", fails);
  return fails == 0 ? 0 : 1;
}
