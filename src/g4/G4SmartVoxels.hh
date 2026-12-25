// Cuts a mother volume into the slices of geometry/slices.cuh as G4SmartVoxelHeader and G4GeometryManager do it in Geant4 11.1.1.
//
// The number of slices, the axis and the list in each slice come out of a chain of divisions and truncations of the daughters' extents, which carry a
// tolerance at both ends. A daughter that ends on the edge of a slice is in the next one too, or not, by the last bit. So nothing here is put more
// simply than there: tests/test_slices.cu compares the tables with 11.1.1's own.
#pragma once
#include <cmath>
#include <functional>
#include <vector>
#include "g4/G4VSolid.hh"
#include "geometry/slices.cuh"

namespace g4gpu::g4 {

/// The slices of all logical volumes, on the host.
struct SliceTables {
  std::vector<geom::SliceHeader<G4double>> header;
  std::vector<int> slice;
  std::vector<geom::SliceNode> node;
  std::vector<int> content;
  geom::Slices<G4double> view() const { return {header.data(), slice.data(), node.data(), content.data()}; }
};

class SmartVoxels {
 public:
  /// A daughter's solid and its place in the mother. The solid may be the same object each time, changed to the copy asked for.
  struct Daughter {
    const G4VSolid* solid;
    extent::Affine place;
  };
  /// @param n          daughters, or copies of the one daughter
  /// @param smartless  G4LogicalVolume::GetSmartless: slices for each daughter, at most
  SmartVoxels(SliceTables& out, const G4VSolid& mother, int n, std::function<Daughter(int)> daughter, G4double smartless = 2.)
      : out_(out), mother_(mother), daughter_(std::move(daughter)), smartless_(smartless) {
    for (int i = 0; i < n; ++i) { all_.push_back(i); }
  }

  /// BuildVoxels, and BuildReplicaVoxels of a parameterisation without an axis. Returns the index of the header.
  int build() { return within({}, all_); }
  /// BuildReplicaVoxels of a parameterisation along @p axis: cut along it only.
  int build_along(int axis) {
    const Nodes nodes = cut({}, all_, axis);
    G4double lo = extent::kInf, hi = -extent::kInf;
    mother_.CalculateExtent(axis, {}, {}, lo, hi);
    const int h = put(axis, lo, hi, nodes, [](int, int, const List&) { return -1; });
    out_.header[h].param_axis = axis;
    return h;
  }

 private:
  using List = std::vector<int>;
  using Nodes = std::vector<List>;

  /// BuildVoxelsWithinLimits: along the axis whose slices hold the fewest daughters on the average, and that average is a whole number.
  int within(const extent::Limits& l, const List& candidates) {
    Nodes best;
    G4double score = 0;
    int axis = -1;
    for (int a = 0; a < 3; ++a) {
      if (l.limited(a)) { continue; }
      Nodes nodes = cut(l, candidates, a);
      std::size_t held = 0, filled = 0;  // CalculateQuality
      for (const List& nd : nodes) {
        held += nd.size();
        filled += nd.empty() ? 0 : 1;
      }
      const G4double s = filled != 0 ? static_cast<G4double>(held / filled) : extent::kInf;
      if (axis < 0 || s < score) {
        axis = a;
        score = s;
        best = std::move(nodes);
      }
    }
    G4double lo = extent::kInf, hi = -extent::kInf;
    if (!mother_.CalculateExtent(axis, l, {}, lo, hi)) { mother_.CalculateExtent(axis, {}, {}, lo, hi); }
    const int above = (l.limited(0) ? 1 : 0) + (l.limited(1) ? 1 : 0) + (l.limited(2) ? 1 : 0);
    const G4double width = (hi - lo) / best.size();
    return put(axis, lo, hi, best, [&](int first, int last, const List& nd) {  // RefineNodes
      if (above >= 2 || nd.size() < (above == 0 ? 3u : 4u)) { return -1; }     // kMinVoxelVolumesLevel2 and 3
      extent::Limits deeper = l;
      deeper.add(axis, lo + width * first, lo + width * (last + 1));
      return within(deeper, nd);
    });
  }

  /// A header with its slices. Those that hold the same, one after the other, are one node, or one header if @p refine makes one of them.
  template <typename Refine>
  int put(int axis, G4double lo, G4double hi, const Nodes& nodes, Refine&& refine) {
    const int n = static_cast<int>(nodes.size()), h = static_cast<int>(out_.header.size()), at = static_cast<int>(out_.slice.size());
    out_.header.push_back({lo, hi, axis, geom::kNoParamAxis, n, at, 0, 0});
    out_.slice.resize(out_.slice.size() + n);
    for (int first = 0, last; first < n; first = last + 1) {
      last = first;
      while (last + 1 < n && nodes[last + 1] == nodes[first]) { ++last; }
      int s = refine(first, last, nodes[first]);
      if (s >= 0) {
        out_.header[s].eq_lo = first;
        out_.header[s].eq_hi = last;
        s = ~s;
      } else {
        s = static_cast<int>(out_.node.size());
        out_.node.push_back({static_cast<int>(out_.content.size()), static_cast<int>(nodes[first].size()), first, last});
        out_.content.insert(out_.content.end(), nodes[first].begin(), nodes[first].end());
      }
      for (int k = first; k <= last; ++k) { out_.slice[at + k] = s; }
    }
    return h;
  }

  /// BuildNodes
  Nodes cut(const extent::Limits& l, const List& candidates, int axis) const {
    G4double mother_lo = extent::kInf, mother_hi = -extent::kInf;
    if (!mother_.CalculateExtent(axis, l, {}, mother_lo, mother_hi)) { mother_.CalculateExtent(axis, {}, {}, mother_lo, mother_hi); }
    const std::size_t n = candidates.size();
    std::vector<G4double> lo(n), hi(n);
    G4double a = extent::kInf, b = -extent::kInf;  // what an extent leaves unset is the last daughter's
    for (std::size_t i = 0; i < n; ++i) {
      const Daughter d = daughter_(candidates[i]);
      if (!d.solid->CalculateExtent(axis, l, d.place, a, b)) { d.solid->CalculateExtent(axis, {}, d.place, a, b); }
      lo[i] = a;
      hi[i] = b;
    }
    G4double least = extent::kInf;
    for (std::size_t i = 0; i < n; ++i) {
      const G4double w = std::abs(hi[i] - lo[i]);
      if (w < least && hi[i] >= l.lo[axis] && lo[i] <= l.hi[axis]) { least = w; }
    }
    const G4double exact = ((mother_hi - mother_lo) * 2.0 / least) + 1.0;
    const G4double computed = exact / n;
    const G4double smart = (computed <= smartless_ ? computed : smartless_) * n;
    const int whole = static_cast<int>(smart);
    long long slices = (smart - whole) >= 0.5 ? whole + 1 : whole;
    if (slices == 0) { slices = 1; }
    if (slices > 1000) { slices = 1000; }  // kMaxVoxelNodes
    const G4double width = (mother_hi - mother_lo) / slices;
    Nodes nodes(static_cast<std::size_t>(slices));
    for (std::size_t i = 0; i < n; ++i) {
      // Rounded to 0 also from just below it, as there.
      long long first = static_cast<long long>((lo[i] - mother_lo) / width), last = static_cast<long long>((hi[i] - mother_lo) / width);
      if (last < 0 || first >= slices) { continue; }
      last = std::min(last, slices - 1);
      first = std::max(first, 0ll);
      for (long long k = first; k <= last; ++k) { nodes[static_cast<std::size_t>(k)].push_back(candidates[i]); }
    }
    return nodes;
  }

  SliceTables& out_;
  const G4VSolid& mother_;
  std::function<Daughter(int)> daughter_;
  G4double smartless_;
  List all_;
};

}  // namespace g4gpu::g4
