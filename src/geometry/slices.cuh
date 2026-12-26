// Geant4's smart voxels: a mother cut into slices along an axis, each slice with the daughters that reach into it, and cut again along another axis
// where too many do. This is what the walks through them need on the card; the slices themselves are made on the host (g4/G4SmartVoxels.hh).
//
// THEY ARE NOT ONLY FOR SPEED. G4VoxelSafety stops looking for daughters at the length that the caller still has a use for, and then its answer is
// longer than the way to the nearest daughter; G4ParameterisedNavigation asks only the slice that the point is in, and counts the slice's wall as if it
// were one, and then its answer is shorter. Multiple scattering takes its steps from that number (docs/RISK.md V1270), so the slices have to be Geant4's
// own, and the questions have to come in its order.
//
// The daughters are asked through a function given by the caller: ask(i) is the DistanceToIn(p) of the mother's daughter i.
#pragma once
#include <cmath>

namespace g4gpu::geom {

constexpr int kSliceLevels = 3;  ///< a mother is cut along each axis once at most
constexpr int kNoParamAxis = -1;
constexpr int kNoSlices = -1;
/// In place of a header, for a mother whose Inside() never says kInside in 11.1.1: G4VoxelSafety takes every point of it for one on its wall and answers 0.
constexpr int kAlwaysOnWall = -2;

/// G4SmartVoxelHeader. slice[first + k] is a node (>= 0) or a header one level down (~index).
template <typename real_t>
struct SliceHeader {
  real_t lo, hi;
  int axis;        ///< 0, 1, 2
  int param_axis;  ///< of a G4PVParameterised that names an axis: that axis; else kNoParamAxis
  int n, first;
  int eq_lo, eq_hi;  ///< the slices of the header above that hold the same as this one does
};
/// G4SmartVoxelNode: its daughters are content[first] and on.
struct SliceNode {
  int first, n, eq_lo, eq_hi;
};

/// The tables of all mothers.
template <typename real_t>
struct Slices {
  const SliceHeader<real_t>* header = nullptr;
  const int* slice = nullptr;
  const SliceNode* node = nullptr;
  const int* content = nullptr;
};

template <typename H>
__host__ __device__ inline auto slice_width(const H& h) { return (h.hi - h.lo) / h.n; }
/// The slice that the coordinate @p x is in.
template <typename H, typename real_t>
__host__ __device__ inline int slice_of(const H& h, real_t x) {
  const int k = static_cast<int>((x - h.lo) / slice_width(h));
  return k < 0 ? 0 : k >= h.n ? h.n - 1 : k;
}

/// G4BlockingList without a bit for each daughter: the daughters asked so far, up to kSeen. Past that one may be asked again, which can only
/// repeat its answer.
struct SeenDaughters {
  static constexpr int kSeen = 24;
  int id[kSeen];
  int n = 0;
  __host__ __device__ bool add(int i) {  ///< false: asked before
    for (int k = 0; k < (n < kSeen ? n : kSeen); ++k) { if (id[k] == i) { return false; } }
    if (n < kSeen) { id[n] = i; }
    ++n;
    return true;
  }
};

/// G4VoxelSafety::SafetyForVoxelHeader: from the point's slice outward to both sides, the nearer next, until the next one is further than the least
/// safety so far or than @p most. Its recursion is one function for each level here, so that the card's stack is known.
/// @param x       the point in the mother's frame
/// @param upper2  the square of the way to this header's slice, from the levels above
/// @param least   the safety so far
template <int kLevel, typename S, typename real_t, typename Ask>
__host__ __device__ inline real_t placed_safety(const S& g, int header, const real_t (&x)[3], real_t upper2, real_t least, real_t most, SeenDaughters& seen, const Ask& ask) {
  [[maybe_unused]] constexpr real_t kFar = real_t(1e30);
  if constexpr (kLevel >= kSliceLevels) {
    return real_t(0);
  } else {
    const auto& h = g.header[header];
    const real_t w = slice_width(h), at_x = x[h.axis];
    const int at = slice_of(h, at_x);
    real_t ours = kFar, up_way = kFar, down_way = kFar, way = 0, reach;
    int k = at, up = at + 1, down = at - 1;
    do {
      int lo, hi;
      const int s = g.slice[h.first + k];
      if (s >= 0) {
        const auto& nd = g.node[s];
        for (int c = nd.n - 1; c >= 0; --c) {
          const int i = g.content[nd.first + c];
          if (seen.add(i)) { ours = fmin(ours, ask(i)); }
        }
        lo = nd.eq_lo;
        hi = nd.eq_hi;
      } else {
        ours = fmin(ours, placed_safety<kLevel + 1>(g, ~s, x, upper2 + way * way, least, most, seen, ask));
        lo = g.header[~s].eq_lo;
        hi = g.header[~s].eq_hi;
      }
      least = fmin(least, ours);
      if (k >= at) {
        up = hi + 1;
        up_way = h.lo + up * w - at_x;
        if (up_way < real_t(0)) { up_way = kFar; }
      }
      if (k <= at) {
        down = lo - 1;
        down_way = at_x - (h.lo + (down + 1) * w);
        if (down_way < real_t(0)) { down_way = kFar; }
      }
      const bool go_up = up < h.n && (up_way < down_way || down < 0);
      k = go_up ? up : down;
      way = go_up ? up_way : down_way;
      reach = fmin(least, most);
    } while (k >= 0 && k < h.n && way * way + upper2 < reach * reach);
    return ours;
  }
}

/// G4VoxelNavigation's stacks, the slice that a point is in at each level, and its ComputeVoxelSafety.
struct SliceWalk {
  int head[kSliceLevels], at[kSliceLevels];
  int depth = 0, node = 0;
  template <typename S, typename real_t>
  __host__ __device__ void locate(const S& g, int root, const real_t (&x)[3]) {
    int h = root;
    for (depth = 0;; ++depth) {
      head[depth] = h;
      at[depth] = slice_of(g.header[h], x[g.header[h].axis]);
      const int s = g.slice[g.header[h].first + at[depth]];
      if (s >= 0) { node = s; return; }
      h = ~s;
    }
  }
  /// To the walls of the slice, and on the last level to those of the slices that hold the same.
  template <typename S, typename real_t>
  __host__ __device__ real_t safety(const S& g, const real_t (&x)[3]) const {
    const auto& last = g.header[head[depth]];
    const auto& nd = g.node[node];
    const real_t w = slice_width(last), lo = x[last.axis] - last.lo - at[depth] * w, hi = w - lo;
    const int up = nd.eq_hi - at[depth], down = at[depth] - nd.eq_lo;
    real_t s = down < up ? down * w + lo : up < down ? up * w + hi : down * w + fmin(lo, hi);
    for (int d = depth - 1; d >= 0 && s > real_t(0); --d) {
      const auto& h = g.header[head[d]];
      const real_t width = slice_width(h), below = x[h.axis] - h.lo - at[d] * width;
      s = fmin(s, fmin(below, width - below));
    }
    return fmax(real_t(0), s);
  }
};

/// G4ParameterisedNavigation::ComputeSafety, but for the way out of the mother: the copies of the point's slice and the slice's walls.
template <typename S, typename real_t, typename Ask>
__host__ __device__ inline real_t copies_safety(const S& g, int root, const real_t (&x)[3], const Ask& ask) {
  const auto& h = g.header[root];
  int node;
  real_t s;
  if (h.param_axis != kNoParamAxis) {
    const int at = slice_of(h, x[h.axis]);
    node = g.slice[h.first + at];
    const real_t w = slice_width(h), lo = x[h.axis] - h.lo - at * w;
    s = fmax(real_t(0), fmin((at - g.node[node].eq_lo) * w + lo, (g.node[node].eq_hi - at) * w + (w - lo)));
  } else {
    SliceWalk walk;
    walk.locate(g, root, x);
    node = walk.node;
    s = walk.safety(g, x);
  }
  for (int c = g.node[node].n - 1; c >= 0; --c) { s = fmin(s, ask(g.content[g.node[node].first + c])); }
  return s;
}

}  // namespace g4gpu::geom
