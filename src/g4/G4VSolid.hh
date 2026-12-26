// The G4VSolid hierarchy, as a thin builder layer over src/geometry/solids.cuh.
//
// A G4Solid object here is not the thing the GPU sees. It is a description that, when the
// detector is finished, emits itself into a flat pool of geom::Solid records plus the shared
// aux array those records index. That keeps the authoring API object-oriented and virtual, and
// the device representation flat and virtual-free, without either one compromising for the
// other.
//
// Constructor signatures and argument order follow Geant4 exactly, including the places where
// Geant4's order is not the obvious one (G4Trd takes dx1, dx2, dy1, dy2, dz; G4Cons takes the
// two radii of one face before the two of the other). Existing detector code is meant to
// compile unchanged, so the arguments cannot be tidied.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>
#include "g4/G4SystemOfUnits.hh"
#include "g4/G4SolidExtents.hh"
#include "g4/G4ThreeVector.hh"
#include "g4/G4Types.hh"
#include "geometry/bvh_build.hh"
#include "geometry/solid_limits.hh"
#include "geometry/solids.cuh"
#include "geometry/volume_of.cuh"
#include "geometry/voxels.cuh"

namespace g4gpu::g4 {

using Sol = geom::Solid<G4double>;
using Xf = geom::Transform<G4double>;

/// The flat pools a finished detector is emitted into.
struct SolidPool {
  std::vector<Sol> solids;
  std::vector<Xf> xforms;
  std::vector<G4double> aux;
  /// Per-cell materials for every voxel volume, concatenated; a solid's `a` is its offset.
  std::vector<short> voxel_cells;
  /// Per-cell CLASS index, the same length and the same offsets as voxel_cells. Render-only:
  /// the transport reads the material, and a phantom whose classes have no materials assigned
  /// yet still has to be drawable - that is the whole point of it, since you assign materials
  /// by looking at the picture. -1 where a cell's value matched no class.
  std::vector<short> voxel_class_cells;
  /// One 0xAARRGGBB per voxel class, concatenated over volumes. A voxel solid's p[6] is where
  /// its own run starts and p[7] how long it is - the same trick as `a` for the cells, and for
  /// the same reason: a flattened volume has no back-reference to the model solid it came
  /// from, so anything the renderer needs per voxel volume has to ride on the solid.
  std::vector<unsigned int> voxel_class_rgba;
  /// One LAYER per voxel class, at the same offsets as voxel_class_rgba - the same run of
  /// classes, so the same p[6] finds both.
  ///
  /// Always the same length as the colour run, filled with the volume's own layer for a volume
  /// that named none. It has to be: the runs are concatenated over volumes, so a volume opting
  /// out would shift every later volume's offset and the one number p[6] could no longer find
  /// both. `any_class_layers` is what says whether any of it was chosen, and that flag rather
  /// than emptiness is what decides whether the device and the navigator ever see it.
  std::vector<int> voxel_class_layer;
  /// One flag per voxel class, at the same offsets again, non-zero where the class is NOT IN
  /// THE SCENE. Same length as the other two runs for the same reason: one offset finds all
  /// three, so a volume cannot opt out of any of them.
  std::vector<unsigned char> voxel_class_absent;
  /// Triangles (9 reals each) and BVH nodes (8 reals each) for every mesh in the scene.
  /// G4TessellatedSolid::Build appends to both through geom::build_bvh.
  std::vector<G4double> tri;
  std::vector<G4double> bvh;

  int add_solid(const Sol& s) {
    solids.push_back(s);
    return static_cast<int>(solids.size()) - 1;
  }
  int add_xform(const Xf& x) {
    xforms.push_back(x);
    return static_cast<int>(xforms.size()) - 1;
  }
  int add_aux(const G4double* v, int n) {
    const int off = static_cast<int>(aux.size());
    aux.insert(aux.end(), v, v + n);
    return off;
  }
  /// Appends a volume's cells and returns its offset.
  ///
  /// @p classes may be null, in which case the class array is filled with -1 so that it stays
  /// the same length as the material array. Keeping the two in lockstep is what lets one
  /// offset - the solid's `a` - index both, and VoxelGrid::index already carries it.
  int add_class_colours(const unsigned int* rgba, int n) {
    const int off = static_cast<int>(voxel_class_rgba.size());
    voxel_class_rgba.insert(voxel_class_rgba.end(), rgba, rgba + n);
    return off;
  }
  bool any_class_layers = false;   ///< did any volume name layers of its own?
  bool any_class_absent = false;   ///< is any class in the scene absent from it?
  /// Appends a volume's per-class absence flags. @p absent may be null, in which case the run
  /// is filled with zeroes - every class present, which is what every volume said before the
  /// null layer existed.
  void add_class_absent(const unsigned char* absent, int n) {
    if (absent != nullptr) {
      voxel_class_absent.insert(voxel_class_absent.end(), absent, absent + n);
      for (int k = 0; k < n; ++k) {
        if (absent[k] != 0) { any_class_absent = true; }
      }
    } else {
      voxel_class_absent.insert(voxel_class_absent.end(), static_cast<std::size_t>(n), 0u);
    }
  }
  /// Appends a volume's per-class layers. @p layers may be null, in which case the run is
  /// filled with @p own - the volume's own layer - so the two runs stay the same length and
  /// one offset finds both.
  void add_class_layers(const int* layers, int n, int own) {
    if (layers != nullptr) {
      voxel_class_layer.insert(voxel_class_layer.end(), layers, layers + n);
      any_class_layers = true;
    } else {
      voxel_class_layer.insert(voxel_class_layer.end(), static_cast<std::size_t>(n), own);
    }
  }
  int add_voxels(const short* cells, int n, const short* classes = nullptr) {
    const int off = static_cast<int>(voxel_cells.size());
    voxel_cells.insert(voxel_cells.end(), cells, cells + n);
    if (classes != nullptr) {
      voxel_class_cells.insert(voxel_class_cells.end(), classes, classes + n);
    } else {
      voxel_class_cells.insert(voxel_class_cells.end(), static_cast<std::size_t>(n),
                               static_cast<short>(-1));
    }
    return off;
  }
  /// The per-cell pools as the navigator wants them.
  ///
  /// One place, because four host callers assemble a geom::Geometry by hand - the run
  /// manager's scored mass, the builder's overlap check and its ray probe, and the tests -
  /// and a field added to VoxelStore has to reach all of them or one of them silently gets
  /// the old behaviour.
  ///
  /// The class arrays are handed over only when some class carries a layer. Otherwise the
  /// navigator must not see them: `cls` non-null is what switches on the per-point layer
  /// path, and paying for it when every class is on one layer would be a cost for nothing.
  geom::VoxelStore<G4double> voxel_store() const {
    geom::VoxelStore<G4double> vs{};
    vs.material = voxel_cells.empty() ? nullptr : voxel_cells.data();
    vs.count = static_cast<int>(voxel_cells.size());
    // EITHER reason to look. A class can be absent without any class naming a layer, and then
    // the navigator still has to consult the per-cell class array to find out - so the switch
    // is on both, not on layers alone.
    if ((any_class_layers || any_class_absent)
        && voxel_class_cells.size() == voxel_cells.size()) {
      vs.cls = voxel_class_cells.data();
      vs.class_layer = voxel_class_layer.data();
      if (any_class_absent && voxel_class_absent.size() == voxel_class_layer.size()) {
        vs.class_absent = voxel_class_absent.data();
      }
    }
    return vs;
  }
  geom::SolidStore<G4double> store() const {
    geom::SolidStore<G4double> st{};
    st.solids = solids.empty() ? nullptr : solids.data();
    st.xforms = xforms.empty() ? nullptr : xforms.data();
    st.aux = aux.empty() ? nullptr : aux.data();
    st.tri = tri.empty() ? nullptr : tri.data();
    st.bvh = bvh.empty() ? nullptr : bvh.data();
    return st;
  }
};

}  // namespace g4gpu::g4

/// Base of every solid. `Build` appends this solid to @p pool and returns its index there.
class G4VSolid {
 public:
  explicit G4VSolid(const G4String& name) : name_(name) {}
  virtual ~G4VSolid() = default;
  G4VSolid(const G4VSolid&) = delete;
  G4VSolid& operator=(const G4VSolid&) = delete;

  const G4String& GetName() const { return name_; }
  void SetName(const G4String& n) { name_ = n; }
  /// "G4Box" for a G4Box, as in Geant4.
  virtual G4String GetEntityType() const = 0;

  /// The volume of the solid, in internal units.
  ///
  /// Closed form where one exists, and a Monte Carlo estimate where it does not - which is
  /// what G4VSolid::GetCubicVolume() does in Geant4 too. See geometry/volume_of.cuh.
  G4double GetCubicVolume() const {
    g4gpu::g4::SolidPool pool;
    const G4int idx = Build(pool);
    return g4gpu::geom::solid_volume(pool.store(), pool.solids[idx]) * mm3;
  }

  /// Why the engine cannot carry this solid, or nothing: beyond a fixed limit of its distance routines a surface would silently not be there
  /// (docs/RISK.md V1260). `Build` ends the program with it; the window, where the user is still at work, asks first and leaves the solid out.
  virtual G4String Refusal() const { return {}; }
  /// Boolean operations on the longest way from this solid down to a plain one: 0 for a plain one, n for n holes subtracted one after the other.
  virtual G4int BooleanLevels() const { return 0; }
  /// How often a line can cross its surface, at most (geometry/solid_limits.hh).
  virtual G4int MostCrossings() const {
    g4gpu::g4::SolidPool pool;
    const G4int idx = Build(pool);
    return g4gpu::geom::most_crossings(pool.store(), pool.solids[idx]);
  }

  /// Another number after every change of the shape, by which the run manager sees that the card has the old one.
  virtual std::uint64_t Version() const { return version_; }

  virtual G4int Build(g4gpu::g4::SolidPool& pool) const = 0;

  /// Rough half-extent, used to place a default camera and to size the world when the user
  /// does not give one. Not a physics quantity; an overestimate is harmless.
  virtual G4double Extent() const = 0;

  using P3 = g4gpu::g4::extent::P3;
  using Bounds = g4gpu::g4::extent::Limits;
  using Move = g4gpu::g4::extent::Affine;
  /// The box round the solid, as Geant4's BoundingLimits gives it.
  void BoundingLimits(G4ThreeVector& lo, G4ThreeVector& hi) const {
    P3 a, b;
    Limits(a, b);
    lo = {a.x, a.y, a.z};
    hi = {b.x, b.y, b.z};
  }
  virtual void Limits(P3& lo, P3& hi) const = 0;
  /// Whether Inside(p) says kSurface wherever others say kInside: a G4Torus across phi = 0 does in 11.1.1 (its Inside, the branch `fSPhi < 0`).
  virtual G4bool NeverInside() const { return false; }
  /// Geant4's CalculateExtent: from where to where the solid, moved by @p f, reaches along @p axis within the limits. False if nothing of it is there.
  virtual G4bool CalculateExtent(int axis, const Bounds& l, const Move& f, G4double& low, G4double& high) const {
    P3 lo, hi;
    Limits(lo, hi);
    return g4gpu::g4::extent::box(axis, l, f, low, high, lo, hi);
  }

 protected:
  /// The constructors of Geant4's solids end the program ("GeomSolids0002") for a length, a radius or an angle that makes no solid. Here such a thing was built, empty or odd, and the run went
  /// on without a word (docs/RISK.md V1275). @p takes: does Geant4 take it? Written so that a NaN is refused.
  static G4String AsGeant4(G4bool takes, const char* what) { return takes ? G4String() : G4String(what) + ", as Geant4 does not take it either (docs/RISK.md V1275)"; }
  static constexpr G4double kThin = 2e-9 * mm;  ///< 2 kCarTolerance
  void Changed() { ++version_; }
  void EndIfRefused() const {
    if (const G4String why = Refusal(); !why.empty()) {
      std::printf("\nFATAL: solid \"%s\": %s\n", GetName().c_str(), why.c_str());
      std::exit(2);
    }
  }
  /// The angles as Geant4's solids give them back: a full turn starts at 0, and another start lies in 0 to 2 pi, or below 0 if the solid goes across it.
  static G4double DeltaPhi(G4double dphi) { return dphi >= kTurn - 0.5e-9 ? kTurn : dphi; }
  static G4double StartPhi(G4double sphi, G4double dphi) {
    if (dphi >= kTurn - 0.5e-9) { return 0; }
    const G4double s = sphi < 0 ? kTurn - std::fmod(std::fabs(sphi), kTurn) : std::fmod(sphi, kTurn);
    return s + dphi > kTurn ? s - kTurn : s;
  }
  static constexpr G4double kTurn = 2 * 3.14159265358979323846;
  static g4gpu::g4::extent::Phi Directions(G4double from, G4double to, G4double delta) { return {std::sin(from), std::cos(from), std::sin(to), std::cos(to), delta, false}; }
  static g4gpu::g4::extent::Phi PhiOf(G4double sphi, G4double dphi) {
    const G4double from = StartPhi(sphi, dphi), delta = DeltaPhi(dphi);
    return Directions(from, from + delta, delta);
  }

  static g4gpu::g4::Sol make(g4gpu::geom::SolidType t, std::initializer_list<G4double> ps) {
    g4gpu::g4::Sol s{};
    s.type = t;
    int i = 0;
    for (G4double v : ps) {
      if (i < 8) { s.p[i++] = v; }
    }
    s.xform = -1;
    return s;
  }

 private:
  G4String name_;
  std::uint64_t version_ = 0;
};
