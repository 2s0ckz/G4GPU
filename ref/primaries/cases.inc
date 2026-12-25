// The gun, the general particle source and the random distributions, driven by commands: compiled into Geant4's program (g4_primaries.cc) and into tests/test_gps.cu,
// with the same random engine, so that the primaries can be compared one by one.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

namespace primaries {

/// The numbers of both programs. A multiplicative generator with a 64-bit state; never 0 and never 1.
struct Numbers {
  std::uint64_t s = 0x9E3779B97F4A7C15ull;
  double next() {
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    return (static_cast<double>((s * 0x2545F4914F6CDD1Dull) >> 12) + 0.5) / 4503599627370496.0;
  }
};

struct Primary {
  int event = 0;
  double v[9] = {};  ///< position, direction, kinetic energy, time, weight
  std::string name;
};

struct Case {
  const char* name;
  bool gun;
  std::vector<std::string> commands;
};

inline void append(std::vector<std::string>& to, std::initializer_list<const char*> more) { for (const char* m : more) { to.push_back(m); } }

inline std::vector<Case> all() {
  std::vector<Case> c;
  // ---- the gun
  c.push_back({"gun without a command: a geantino", true, {"/gun/particle no_such_particle"}});
  c.push_back({"gun as it is made", true, {"/gun/particle proton"}});
  c.push_back({"gun energy, direction, position, time", true, {"/gun/particle e-", "/gun/energy 6 MeV", "/gun/direction 1 2 3", "/gun/position 1 2 -3 mm", "/gun/time 20 us"}});
  c.push_back({"gun without units", true, {"/gun/particle proton", "/gun/energy 0.25", "/gun/position 1 2 3", "/gun/time 7"}});
  c.push_back({"gun momentum", true, {"/gun/particle proton", "/gun/momentum 0 3 4 GeV"}});
  c.push_back({"gun momentum kept for another particle", true, {"/gun/particle proton", "/gun/momentumAmp 700 MeV", "/gun/direction 0 1 0", "/gun/particle alpha"}});
  c.push_back({"gun energy kept for another particle", true, {"/gun/momentumAmp 700 MeV", "/gun/energy 30 MeV", "/gun/particle proton", "/gun/particle alpha"}});
  c.push_back({"gun refusals", true, {"/gun/particle proton", "/gun/direction 0 0 0", "/gun/number 0", "/gun/momentum 0 0 0", "/gun/number -3"}});
  c.push_back({"gun of three", true, {"/gun/particle gamma", "/gun/number 3"}});
  c.push_back({"source without a command: a geantino", false, {"/gps/number 1"}});
  c.push_back({"source told to be one", false, {"/gps/particle chargedgeantino", "/gps/particle no_such_particle", "/gps/particle"}});
  // ---- the source: energies
  const auto gps = [&c](const char* name, std::initializer_list<const char*> lines) {
    c.push_back({name, false, {"/gps/source/clear", "/gps/source/add 1", "/gps/particle proton"}});
    append(c.back().commands, lines);
  };
  gps("as it is made", {});
  gps("the simple commands", {"/gps/particle e-", "/gps/energy 6 MeV", "/gps/direction 1 2 3", "/gps/position 1 2 -3 mm", "/gps/time 20 us", "/gps/number 3"});
  gps("units left out", {"/gps/energy 2", "/gps/position 1 2 3", "/gps/time 5", "/gps/direction 0 0 7"});
  gps("the simple commands take back a spectrum, a volume and an angle", {"/gps/ene/type Gauss", "/gps/ene/sigma 1 MeV", "/gps/pos/type Volume", "/gps/pos/shape Sphere", "/gps/pos/radius 1 cm",
                                                                           "/gps/ang/type iso", "/gps/energy 5 MeV", "/gps/position 1 2 3 cm", "/gps/direction 0 1 0"});
  gps("Mono", {"/gps/ene/mono 250"});
  gps("Gauss", {"/gps/ene/type Gauss", "/gps/ene/mono 10 MeV", "/gps/ene/sigma 4 MeV"});
  gps("Gauss between limits", {"/gps/ene/type Gauss", "/gps/ene/mono 10 MeV", "/gps/ene/sigma 4 MeV", "/gps/ene/min 9 MeV", "/gps/ene/max 12 MeV"});
  gps("Lin", {"/gps/ene/type Lin", "/gps/ene/min 1 MeV", "/gps/ene/max 10 MeV", "/gps/ene/gradient 2", "/gps/ene/intercept 1"});
  gps("Lin falling", {"/gps/ene/type Lin", "/gps/ene/min 1 MeV", "/gps/ene/max 10 MeV", "/gps/ene/gradient -1", "/gps/ene/intercept 11"});
  gps("Lin flat", {"/gps/ene/type Lin", "/gps/ene/min 1 MeV", "/gps/ene/max 10 MeV", "/gps/ene/gradient 0", "/gps/ene/intercept 1"});
  gps("Pow", {"/gps/ene/type Pow", "/gps/ene/min 1 MeV", "/gps/ene/max 100 MeV", "/gps/ene/alpha -2.7"});
  gps("Pow -1", {"/gps/ene/type Pow", "/gps/ene/min 1 MeV", "/gps/ene/max 100 MeV", "/gps/ene/alpha -1"});
  gps("Exp", {"/gps/ene/type Exp", "/gps/ene/min 1 MeV", "/gps/ene/max 100 MeV", "/gps/ene/ezero 20"});
  gps("CPow", {"/gps/ene/type CPow", "/gps/ene/min 1 MeV", "/gps/ene/max 100 MeV", "/gps/ene/alpha -1.5", "/gps/ene/ezero 20"});
  gps("Brem", {"/gps/ene/type Brem", "/gps/ene/min 1 MeV", "/gps/ene/max 20 MeV", "/gps/ene/temp 2e10"});
  gps("Bbody", {"/gps/ene/type Bbody", "/gps/ene/min 0.01 MeV", "/gps/ene/max 20 MeV", "/gps/ene/temp 2e10"});
  gps("Cdg over the knee", {"/gps/ene/type Cdg", "/gps/ene/min 5 keV", "/gps/ene/max 100 keV", "/gps/ene/calculate"});
  gps("Cdg below", {"/gps/ene/type Cdg", "/gps/ene/min 1 keV", "/gps/ene/max 10 keV", "/gps/ene/calculate"});
  gps("Cdg above", {"/gps/ene/type Cdg", "/gps/ene/min 20 keV", "/gps/ene/max 300 keV", "/gps/ene/calculate"});
  gps("User", {"/gps/ene/type User", "/gps/hist/type energy", "/gps/hist/point 1 0", "/gps/hist/point 2 3", "/gps/hist/point 4 1", "/gps/hist/point 9 2 5"});
  gps("User, momenta", {"/gps/ene/type User", "/gps/ene/emspec false", "/gps/hist/type energy", "/gps/hist/point 100 0", "/gps/hist/point 200 3", "/gps/hist/point 400 1", "/gps/hist/point 900 2"});
  const std::initializer_list<const char*> points = {"/gps/ene/type Arb", "/gps/hist/type arb", "/gps/hist/point 1 2", "/gps/hist/point 2 5", "/gps/hist/point 4 3", "/gps/hist/point 7 1.5", "/gps/hist/point 10 1"};
  for (const char* how : {"Lin", "Log", "Exp", "Spline"}) {
    static const char* const names[] = {"Arb Lin", "Arb Log", "Arb Exp", "Arb Spline"};
    static int k = 0;
    c.push_back({names[k++ % 4], false, {"/gps/source/clear", "/gps/source/add 1", "/gps/particle proton"}});
    append(c.back().commands, points);
    c.back().commands.push_back(std::string("/gps/hist/inter ") + how);
  }
  gps("Arb, an integral spectrum", {"/gps/ene/type Arb", "/gps/ene/diffspec false", "/gps/hist/type arb", "/gps/hist/point 1 10", "/gps/hist/point 2 7", "/gps/hist/point 5 3", "/gps/hist/point 8 1",
                                    "/gps/hist/point 9 0", "/gps/hist/inter Lin"});
  gps("Arb from a file", {"/gps/ene/type Arb", "/gps/hist/file gps_points.txt", "/gps/hist/inter Log"});
  // No case for the type Epn: the first event with it ends 11.1.1, whose GenEpnHistEnergies locks one mutex twice ("resource deadlock would occur").
  gps("a histogram made anew", {"/gps/ene/type User", "/gps/hist/type energy", "/gps/hist/point 1 1", "/gps/hist/point 2 3", "/gps/hist/reset energy", "/gps/hist/point 5 1", "/gps/hist/point 8 1"});
  // ---- places, each with the directions that go by the place
  const auto place = [&c](const char* name, const char* type, const char* shape, const char* law) {
    c.push_back({name, false, {"/gps/source/clear", "/gps/source/add 1", "/gps/particle gamma", std::string("/gps/pos/type ") + type}});
    auto& l = c.back().commands;
    if (shape[0] != 0) { l.push_back(std::string("/gps/pos/shape ") + shape); }
    append(l, {"/gps/pos/centre 1 -2 3 cm", "/gps/pos/rot1 1 1 0", "/gps/pos/rot2 -1 1 1", "/gps/pos/halfx 3 cm", "/gps/pos/halfy 2 cm", "/gps/pos/halfz 5", "/gps/pos/radius 4 cm",
               "/gps/pos/inner_radius 15 mm", "/gps/pos/paralp 10 deg", "/gps/pos/parthe 20 deg", "/gps/pos/parphi 0.3"});
    l.push_back(std::string("/gps/ang/type ") + law);
  };
  place("Beam Circle", "Beam", "Circle", "iso");
  c.back().commands.push_back("/gps/pos/sigma_r 2 mm");
  place("Beam Rectangle", "Beam", "Rectangle", "beam2d");
  append(c.back().commands, {"/gps/pos/sigma_x 2 mm", "/gps/pos/sigma_y 3 mm", "/gps/ang/sigma_x 20 mrad", "/gps/ang/sigma_y 30 mrad", "/gps/ang/rot1 0 1 0", "/gps/ang/rot2 0 0 1"});
  place("Plane Circle", "Plane", "Circle", "cos");
  place("Plane Annulus", "Plane", "Annulus", "iso");
  place("Plane Ellipse", "Plane", "Ellipse", "cos");
  place("Plane Square", "Plane", "Square", "cos");
  place("Plane Rectangle, the normal the other way", "Plane", "Rectangle", "cos");
  append(c.back().commands, {"/gps/pos/rot1 1 0 0", "/gps/pos/rot2 0 -1 0"});
  place("Plane of no shape", "Plane", "Sphere", "cos");
  place("Surface Sphere", "Surface", "Sphere", "cos");
  place("Surface Ellipsoid", "Surface", "Ellipsoid", "cos");
  place("Surface Cylinder", "Surface", "Cylinder", "cos");
  place("Surface EllipticCylinder", "Surface", "EllipticCylinder", "cos");
  place("Surface Para", "Surface", "Para", "cos");
  place("Volume Sphere", "Volume", "Sphere", "cos");
  place("Volume Ellipsoid", "Volume", "Ellipsoid", "iso");
  place("Volume Cylinder", "Volume", "Cylinder", "user");
  append(c.back().commands, {"/gps/hist/type theta", "/gps/hist/point 0 0", "/gps/hist/point 1 2", "/gps/hist/point 2 1"});
  place("Volume EllipticCylinder", "Volume", "EllipticCylinder", "iso");
  place("Volume Para", "Volume", "Para", "iso");
  gps("confined to a box with a hole", {"/gps/pos/type Volume", "/gps/pos/shape Sphere", "/gps/pos/radius 12 cm", "/gps/pos/centre 0 0 5 cm", "/gps/pos/confine Box"});
  gps("confined to nothing", {"/gps/pos/type Volume", "/gps/pos/shape Sphere", "/gps/pos/radius 12 cm", "/gps/pos/confine Bix"});
  // ---- directions
  gps("iso within limits", {"/gps/ang/type iso", "/gps/ang/mintheta 20 deg", "/gps/ang/maxtheta 60 deg", "/gps/ang/minphi 0.5", "/gps/ang/maxphi 1.5"});
  gps("iso about axes", {"/gps/ang/type iso", "/gps/ang/maxtheta 0.2", "/gps/ang/rot1 0 1 1", "/gps/ang/rot2 1 1 0"});
  gps("iso, the axes given up", {"/gps/ang/type iso", "/gps/ang/maxtheta 0.2", "/gps/ang/rot1 0 1 1", "/gps/ang/user_coor false"});
  gps("cos within limits", {"/gps/ang/type cos", "/gps/ang/mintheta 20 deg", "/gps/ang/maxtheta 60 deg"});
  gps("beam1d", {"/gps/ang/type beam1d", "/gps/ang/sigma_r 3 deg"});
  gps("beam2d", {"/gps/ang/type beam2d", "/gps/ang/sigma_x 3 deg", "/gps/ang/sigma_y 1 deg"});
  gps("focused", {"/gps/pos/type Plane", "/gps/pos/shape Square", "/gps/pos/halfx 2 cm", "/gps/pos/halfy 2 cm", "/gps/ang/type focused", "/gps/ang/focuspoint 0 1 20 cm"});
  gps("user phi", {"/gps/ang/type user", "/gps/hist/type phi", "/gps/hist/point 0 0", "/gps/hist/point 1 2", "/gps/hist/point 6 1", "/gps/ang/surfnorm false"});
  gps("user theta and phi about axes", {"/gps/ang/type user", "/gps/hist/type phi", "/gps/hist/point 0 0", "/gps/hist/point 1 2", "/gps/hist/point 6 1", "/gps/hist/type theta", "/gps/hist/point 0 0",
                                        "/gps/hist/point 0.5 1", "/gps/hist/point 1.5 3", "/gps/ang/surfnorm false", "/gps/ang/rot1 0 1 1", "/gps/ang/rot2 1 1 0"});
  gps("user theta along the surface", {"/gps/pos/type Surface", "/gps/pos/shape Sphere", "/gps/pos/radius 5 cm", "/gps/ang/type user", "/gps/hist/type theta", "/gps/hist/point 0 0", "/gps/hist/point 1 1"});
  // ---- several sources
  const std::initializer_list<const char*> three = {"/gps/energy 1 MeV", "/gps/source/add 3", "/gps/particle gamma", "/gps/energy 2 MeV", "/gps/ang/type iso", "/gps/source/add 0.5", "/gps/particle e-",
                                                    "/gps/ene/type Gauss", "/gps/ene/mono 3 MeV", "/gps/ene/sigma 100 keV"};
  gps("three sources", three);
  gps("three sources, the second made strong", three);
  append(c.back().commands, {"/gps/source/set 1", "/gps/source/intensity 40", "/gps/time 3 ns"});
  gps("three sources, one taken away", three);
  append(c.back().commands, {"/gps/source/delete 1"});
  gps("three at once", three);
  append(c.back().commands, {"/gps/source/multiplevertex true"});
  gps("one after another again", {"/gps/source/multiplevertex false", "/gps/source/show", "/gps/source/list"});
  // ---- weights
  static const char* const kinds_of_bias[] = {"biasx", "biasy", "biasz", "biast", "biasp", "biase", "biaspt", "biaspp"};
  for (const char* const kind : kinds_of_bias) {
    static std::vector<std::string> names;
    names.reserve(8);
    names.push_back(std::string("bias ") + kind);
    gps(names.back().c_str(), {"/gps/pos/type Volume", "/gps/pos/shape Cylinder", "/gps/pos/radius 2 cm", "/gps/pos/halfz 3 cm", "/gps/ang/type iso", "/gps/ene/type Lin", "/gps/ene/min 1 MeV",
                               "/gps/ene/max 10 MeV", "/gps/ene/gradient 2", "/gps/ene/intercept 1"});
    if (std::strncmp(kind, "biasp", 5) == 0 && kind[5] != 0) { append(c.back().commands, {"/gps/pos/type Surface", "/gps/pos/shape Sphere", "/gps/ang/type cos"}); }
    c.back().commands.push_back(std::string("/gps/hist/type ") + kind);
    append(c.back().commands, {"/gps/hist/point 0 0", "/gps/hist/point 0.3 1", "/gps/hist/point 0.6 5", "/gps/hist/point 1 2"});
  }
  gps("two biases, one taken back after them", {"/gps/ang/type iso", "/gps/ene/type Pow", "/gps/ene/min 1 MeV", "/gps/ene/max 10 MeV", "/gps/ene/alpha -2", "/gps/hist/type biast", "/gps/hist/point 0 0",
                                                "/gps/hist/point 0.1 3", "/gps/hist/point 1 1", "/gps/hist/type biase", "/gps/hist/point 0 0", "/gps/hist/point 0.9 1", "/gps/hist/point 1 1",
                                                "/gps/hist/reset biast"});
  c.push_back({"a bias taken back after events keeps its last weight", false, {"/gps/hist/reset biase"}});
  gps("biasAlpha of Pow", {"/gps/ene/type Pow", "/gps/ene/min 1 MeV", "/gps/ene/max 100 MeV", "/gps/ene/alpha -2.7", "/gps/ene/biasAlpha -1"});
  c.push_back({"biasAlpha, other limits and the first norm", false, {"/gps/ene/max 50 MeV", "/gps/ene/biasAlpha -0.5", "/gps/number 2"}});
  gps("biasAlpha of Pow -1", {"/gps/ene/type Pow", "/gps/ene/min 1 MeV", "/gps/ene/max 100 MeV", "/gps/ene/alpha -1", "/gps/ene/biasAlpha 0"});
  gps("biasAlpha of Lin", {"/gps/ene/type Lin", "/gps/ene/min 1 MeV", "/gps/ene/max 10 MeV", "/gps/ene/gradient -1", "/gps/ene/intercept 11", "/gps/ene/biasAlpha 1"});
  gps("biasAlpha of Exp", {"/gps/ene/type Exp", "/gps/ene/min 1 MeV", "/gps/ene/max 100 MeV", "/gps/ene/ezero 20", "/gps/ene/biasAlpha -1"});
  gps("biasAlpha of Gauss, which has no formula", {"/gps/ene/type Gauss", "/gps/ene/min 1 MeV", "/gps/ene/max 100 MeV", "/gps/ene/sigma 1 MeV", "/gps/ene/biasAlpha -1"});
  for (const char* const how : {"Lin", "Log", "Exp", "Spline"}) {
    static std::vector<std::string> names;
    names.reserve(8);
    names.push_back(std::string("LW ") + how);
    gps(names.back().c_str(), {"/gps/ene/type LW"});
    append(c.back().commands, points);
    c.back().commands.erase(c.back().commands.begin() + 4);  // its /gps/ene/type Arb
    c.back().commands.push_back(std::string("/gps/hist/inter ") + how);
    names.push_back(std::string("Arb with biasAlpha ") + how);
    c.push_back({names.back().c_str(), false, {"/gps/source/clear", "/gps/source/add 1", "/gps/particle proton"}});
    append(c.back().commands, points);
    append(c.back().commands, {"/gps/ene/min 1 MeV", "/gps/ene/max 10 MeV", "/gps/ene/biasAlpha -1"});
    c.back().commands.push_back(std::string("/gps/hist/inter ") + how);
  }
  gps("Lin with the weights of a spectrum, and without them again", {"/gps/hist/type arb", "/gps/hist/point 1 2", "/gps/hist/point 2 5", "/gps/hist/point 4 3", "/gps/hist/inter Lin", "/gps/ene/type Lin",
                                                                      "/gps/ene/intercept 1", "/gps/ene/applyEneWeight true"});
  c.push_back({"without them", false, {"/gps/ene/min 1 MeV", "/gps/ene/max 4 MeV", "/gps/ene/applyEneWeight false"}});
  gps("sources drawn evenly", {"/gps/source/flatsampling true", "/gps/energy 1 MeV", "/gps/source/add 3", "/gps/particle gamma", "/gps/source/add 0.5", "/gps/particle e-"});
  gps("sources drawn evenly, said last", {"/gps/source/flatsampling false", "/gps/source/add 3", "/gps/particle gamma", "/gps/source/add 0.5", "/gps/particle e-", "/gps/source/flatsampling true"});
  c.push_back({"and an intensity after it", false, {"/gps/source/set 0", "/gps/source/intensity 2"}});
  c.push_back({"all of them at once, with those weights", false, {"/gps/source/multiplevertex true"}});
  c.push_back({"by intensity again", false, {"/gps/source/multiplevertex false", "/gps/source/flatsampling false", "/gps/source/intensity 2"}});
  // ---- what is refused, and that it changes nothing
  gps("refusals", {"/gps/pos/type Sphere", "/gps/pos/shape Cube", "/gps/number 0", "/gps/number 2.5", "/gps/number\t5", "/gps/number  5", "/gps/number 1 ", "/gps/direction 0 0 0", "/gps/direction 0 0", "/gps/ene/mono 5 cm", "/gps/ene/min", "/gps/ene/mono",
                   "/gps/hist/point -1 2", "/gps/hist/type nothing", "/gps/particle foo", "/gps/ion 6 12", "/gps/source/add 0", "/gps/source/add", "/gps/source/delete 0", "/gps/ang/type wide",
                   "/gps/ang/rot1 0 0 0", "/gps/pos/rot2 0 0 0", "/gps/energy ten MeV", "/gps/verbose 3", "/gps/polarization 0 0 0", "/gps/polarization 2 0 0", "/gps/ene/biasAlpha", "/gps/source/flatsampling 7", "/gps/hist/reset nothing", "/gps/ene/applyEneWeight true"});
  gps("ions", {"/gps/particle ion", "/gps/ion 26 56 26", "/gps/ion 2", "/gps/ion 0 5", "/gps/energy 1 GeV"});
  gps("an ion's ground level", {"/gps/particle ion", "/gps/ionLvl 8 16 8 0", "/gps/energy 1 GeV"});
  gps("angles left to their defaults", {"/gps/ang/type iso", "/gps/ang/maxtheta 0.3", "/gps/ang/maxphi 0.3", "/gps/ang/maxtheta", "/gps/ang/maxphi"});
  return c;
}

inline std::string text(const double* v, int n) {
  std::string s;
  char b[40];
  for (int i = 0; i < n; ++i) { std::snprintf(b, sizeof b, " %.17g", v[i]); s += b; }
  return s;
}
/// Over the values as floats: a last digit of another library's sine does not change it, another number does.
inline void mix(std::uint64_t& h, const void* p, std::size_t n) {
  const auto* b = static_cast<const unsigned char*>(p);
  for (std::size_t i = 0; i < n; ++i) { h = (h ^ b[i]) * 1099511628211ull; }
}

/// @param apply  does a command and gives its code
/// @param shoot  one event of the gun or of the source
/// @param only  one group of cases, which begins where the sources are cleared; the last is that of the distributions. 11.1.1 runs each in a program of its own, for it
///              ends ("Cache001") when a source that had a bias is deleted. Empty after the last.
/// @return for each case the codes, its first primaries, and over 2,000 events two sums, of floats and of all bits
inline std::vector<std::string> run(const std::function<int(const std::string&)>& apply, const std::function<void(bool gun, int event, std::vector<Primary>&)>& shoot,
                                    const std::function<void(std::uint64_t)>& seed, const std::function<std::vector<double>(int)>& draw, int only = -1) {
  std::FILE* f = std::fopen("gps_points.txt", "w");
  std::fputs("1 1\n3 4\n10 2\n40 0.5\n", f);
  std::fclose(f);
  std::vector<std::string> out;
  std::uint64_t k = 1;
  int group = 0;
  for (const Case& c : all()) {
    group += c.commands[0] == "/gps/source/clear";
    if (only >= 0 && group != only) { ++k; continue; }
    out.push_back(std::string("CASE ") + c.name);
    for (const std::string& s : c.commands) { if (std::getenv("PRIMARIES_SAY")) { std::fprintf(stderr, "%s\n", s.c_str()); } out.push_back(s + " -> " + std::to_string(apply(s))); }
    seed(0x9E3779B97F4A7C15ull * ++k);
    std::vector<Primary> made;
    for (int e = 0; e < 2000; ++e) { shoot(c.gun, e, made); }
    std::uint64_t narrow = 14695981039346656037ull, all_bits = narrow;
    for (std::size_t i = 0; i < made.size(); ++i) {
      const Primary& p = made[i];
      if (i < 5) { out.push_back(std::to_string(p.event) + " " + p.name + text(p.v, 9)); }
      for (double v : p.v) {
        const float x = static_cast<float>(v + 0.);  // no minus zero
        const double y = v + 0.;
        mix(narrow, &x, sizeof x);
        mix(all_bits, &y, sizeof y);
      }
      mix(narrow, p.name.data(), p.name.size());
    }
    out.push_back("SUM " + std::to_string(made.size()) + " " + std::to_string(narrow));
    out.push_back("BITS " + std::to_string(all_bits));
  }
  std::remove("gps_points.txt");
  if (only >= 0 && only <= group) { return out; }
  static const char* const kinds[] = {"G4RandGauss", "G4RandGauss 5 2", "RandGauss", "RandGauss 5 2 after a new seed", "RandFlat 3", "RandFlat 3 7", "shootInt 10", "shootInt 10 20", "G4UniformRand",
                                      "RandExponential", "RandExponential 7", "G4RandomDirection", "G4RandomDirection 0.8"};
  for (int i = 0; i < 13 && only <= group + 1; ++i) {
    seed(1000 + i);
    std::vector<double> v = draw(i);
    out.push_back(std::string("DRAW ") + kinds[i]);
    out.push_back(text(v.data(), 5));
    std::uint64_t h = 14695981039346656037ull;
    for (double x : v) { mix(h, &x, sizeof x); }
    out.push_back("BITS " + std::to_string(h));
  }
  return out;
}

/// 1,001 values of a distribution: an odd number, so that a value kept for the next call shows in the case after it.
template <typename F>
std::vector<double> many(F f) {
  std::vector<double> v;
  while (v.size() < 1001) { f(v); }
  return v;
}

}  // namespace primaries
