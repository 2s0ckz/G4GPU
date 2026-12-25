// The histograms and profiles of the analysis manager, with the names that Geant4's own have in g4tools (docs/RISK.md V1204): tools::histo::h1d, h2d, h3d, p1d and p2d, as
// GetH1() and its like give them to a program.
//
// The order of the sums is that of g4tools 5.6 in Geant4 11.1.1, since the last digits that a file shows depend on it: a bin's sum of x times w is added up fill by fill, the
// totals of the range are added up fill by fill as well, and after Scale() or add() they are added up from the bins.
// 11.1.1's faults that a file shows are here too: scaling a profile leaves the sum of its squared values as it was.
//
// Missing: gather_bins, set_bin_content, hprint and the conversions to other data classes. A program that calls one does not compile.
#pragma once
#include <cmath>
#include <map>
#include <string>
#include <vector>

namespace tools {
namespace histo {

enum { axis_UNDERFLOW_BIN = -2, axis_OVERFLOW_BIN = -1 };

template <class TC, class TO>
class axis {
 public:
  using bn_t = unsigned int;
  enum { UNDERFLOW_BIN = axis_UNDERFLOW_BIN, OVERFLOW_BIN = axis_OVERFLOW_BIN };

  bool is_fixed_binning() const { return m_fixed; }
  TC lower_edge() const { return m_minimum_value; }
  TC upper_edge() const { return m_maximum_value; }
  bn_t bins() const { return m_number_of_bins; }
  const std::vector<TC>& edges() const { return m_edges; }
  TC bin_width(int i) const { return !Has(i) ? TC(0) : m_fixed ? m_bin_width : m_edges[i + 1] - m_edges[i]; }
  TC bin_lower_edge(int i) const { return !Has(i) ? TC(0) : m_fixed ? m_minimum_value + i * m_bin_width : m_edges[i]; }
  TC bin_upper_edge(int i) const { return !Has(i) ? TC(0) : m_fixed ? m_minimum_value + (i + 1) * m_bin_width : m_edges[i + 1]; }
  TC bin_center(int i) const { return !Has(i) ? TC(0) : m_fixed ? m_minimum_value + (i + 0.5) * m_bin_width : (m_edges[i] + m_edges[i + 1]) / 2.; }

  int coord_to_index(TC x) const {
    bn_t i;
    if (!coord_to_absolute_index(x, i) || i == 0) { return UNDERFLOW_BIN; }
    return i == m_number_of_bins + 1 ? int(OVERFLOW_BIN) : int(i) - 1;
  }
  /// 0 below the axis, bins() + 1 above it. @return whether the value has a place at all: a NaN has none on an axis with edges
  bool coord_to_absolute_index(TC x, bn_t& i) const {
    i = 0;
    if (x < m_minimum_value) { return true; }
    if (x >= m_maximum_value) { i = m_number_of_bins + 1; return true; }
    if (m_fixed) { i = static_cast<bn_t>((x - m_minimum_value) / m_bin_width) + 1; return true; }
    for (bn_t k = 0; k < m_number_of_bins; ++k) {
      if (m_edges[k] <= x && x < m_edges[k + 1]) { i = k + 1; return true; }
    }
    return false;
  }
  bool in_range_to_absolute_index(int in, bn_t& out) const {
    if (in == UNDERFLOW_BIN) { out = 0; return true; }
    if (in == OVERFLOW_BIN) { out = m_number_of_bins + 1; return true; }
    if (!Has(in)) { return false; }
    out = in + 1;
    return true;
  }

  bool configure(const std::vector<TC>& edges) {
    Clear();
    if (edges.size() <= 1) { return false; }
    for (std::size_t i = 0; i + 1 < edges.size(); ++i) {
      if (edges[i] >= edges[i + 1]) { return false; }
    }
    m_edges = edges;
    m_number_of_bins = static_cast<bn_t>(edges.size() - 1);
    m_minimum_value = edges.front();
    m_maximum_value = edges.back();
    m_fixed = false;
    return true;
  }
  bool configure(bn_t n, TC lo, TC hi) {
    Clear();
    if (n == 0 || hi <= lo) { return false; }
    m_number_of_bins = n;
    m_minimum_value = lo;
    m_maximum_value = hi;
    m_bin_width = (hi - lo) / n;
    return true;
  }

  TO m_offset = 0;
  bn_t m_number_of_bins = 0;
  TC m_minimum_value = 0, m_maximum_value = 0;
  bool m_fixed = true;
  TC m_bin_width = 0;
  std::vector<TC> m_edges;

 private:
  bool Has(int i) const { return i >= 0 && i < static_cast<int>(m_number_of_bins); }
  void Clear() { const TO kept = m_offset; *this = axis(); m_offset = kept; }
};

/// What all of them share. @tparam D the number of axes, @tparam PROFILE whether a bin also holds the sums of a value v
template <unsigned D, bool PROFILE>
class base_histo {
 public:
  using axis_t = axis<double, unsigned int>;
  using bn_t = unsigned int;
  using annotations_t = std::map<std::string, std::string>;

  const std::string& title() const { return m_title; }
  bool set_title(const std::string& t) { m_title = t; return true; }
  unsigned dimension() const { return m_dimension; }
  unsigned entries() const { return m_in_range_entries; }
  unsigned all_entries() const { return m_all_entries; }
  unsigned extra_entries() const { return m_all_entries - m_in_range_entries; }
  bool is_valid() const { return m_dimension != 0; }
  double equivalent_bin_entries() const {
    double sw = 0, sw2 = 0;
    get_Sw_Sw2(sw, sw2);
    return sw2 == 0 ? 0 : (sw * sw) / sw2;
  }
  double sum_bin_heights() const { return Heights(true, false); }
  double sum_all_bin_heights() const { return Heights(true, true); }
  double sum_extra_bin_heights() const { return Heights(false, true); }
  double min_bin_height() const { return Extreme([](double a, double b) { return a <= b; }); }
  double max_bin_height() const { return Extreme([](double a, double b) { return a >= b; }); }
  double get_in_range_Sw() const { return m_in_range_Sw; }
  double get_in_range_Sw2() const { return m_in_range_Sw2; }
  void get_Sw_Sw2(double& sw, double& sw2) const {
    sw = sw2 = 0;
    for (unsigned i = 0; i < m_bin_number; ++i) {
      if (!is_out(i)) { sw += m_bin_Sw[i]; sw2 += m_bin_Sw2[i]; }
    }
  }

  const std::vector<unsigned>& bins_entries() const { return m_bin_entries; }
  const std::vector<double>& bins_sum_w() const { return m_bin_Sw; }
  const std::vector<double>& bins_sum_w2() const { return m_bin_Sw2; }
  const std::vector<std::vector<double>>& bins_sum_xw() const { return m_bin_Sxw; }
  const std::vector<std::vector<double>>& bins_sum_x2w() const { return m_bin_Sx2w; }
  const std::vector<double>& bins_sum_vw() const { return m_bin_Svw; }
  const std::vector<double>& bins_sum_v2w() const { return m_bin_Sv2w; }
  const std::vector<double>& in_range_planes_xyw() const { return m_in_range_plane_Sxyw; }
  const axis_t& get_axis(int i) const { return m_axes[i]; }
  unsigned get_bins() const { return m_bin_number; }

  const annotations_t& annotations() const { return m_annotations; }
  void add_annotation(const std::string& key, const std::string& value) { m_annotations[key] = value; }
  bool annotation(const std::string& key, std::string& value) const {
    const auto it = m_annotations.find(key);
    if (it == m_annotations.end()) { value.clear(); return false; }
    value = it->second;
    return true;
  }

  bool reset() {
    for (unsigned i = 0; i < m_bin_number; ++i) {
      m_bin_entries[i] = 0;
      m_bin_Sw[i] = m_bin_Sw2[i] = 0;
      for (unsigned a = 0; a < m_dimension; ++a) { m_bin_Sxw[i][a] = m_bin_Sx2w[i][a] = 0; }
      if (PROFILE) { m_bin_Svw[i] = m_bin_Sv2w[i] = 0; }
    }
    m_in_range_plane_Sxyw.assign(m_dimension * (m_dimension - (m_dimension != 0)) / 2, 0);
    ResetTotals();
    return true;
  }
  bool multiply(double f) {
    if (f < 0) { return false; }
    const double f2 = f * f;
    for (unsigned i = 0; i < m_bin_number; ++i) {
      m_bin_Sw[i] *= f;
      m_bin_Sw2[i] *= f2;
      for (unsigned a = 0; a < m_dimension; ++a) { m_bin_Sxw[i][a] *= f; m_bin_Sx2w[i][a] *= f; }
    }
    for (double& p : m_in_range_plane_Sxyw) { p *= f; }
    SumTotals();
    if (PROFILE) { for (double& v : m_bin_Svw) { v *= f; } }
    return true;
  }
  bool scale(double f) { return multiply(f); }

 protected:
  void Add(const base_histo& o) {
    for (unsigned i = 0; i < m_bin_number; ++i) {
      m_bin_entries[i] += o.m_bin_entries[i];
      m_bin_Sw[i] += o.m_bin_Sw[i];
      m_bin_Sw2[i] += o.m_bin_Sw2[i];
      for (unsigned a = 0; a < m_dimension; ++a) { m_bin_Sxw[i][a] += o.m_bin_Sxw[i][a]; m_bin_Sx2w[i][a] += o.m_bin_Sx2w[i][a]; }
      if (PROFILE) { m_bin_Svw[i] += o.m_bin_Svw[i]; m_bin_Sv2w[i] += o.m_bin_Sv2w[i]; }
    }
    for (std::size_t p = 0; p < m_in_range_plane_Sxyw.size(); ++p) { m_in_range_plane_Sxyw[p] += o.m_in_range_plane_Sxyw[p]; }
    SumTotals();
  }

  /// @param set gives axis a its bins. An axis that takes none leaves a histogram without bins, in which nothing is counted.
  template <typename F>
  bool Configure(const F& set) {
    const std::string kept = m_title;
    *this = base_histo();
    m_title = kept;
    m_in_range_Sxw.assign(D, 0);
    m_in_range_Sx2w.assign(D, 0);
    m_axes.resize(D);
    for (unsigned a = 0; a < D; ++a) {
      if (!set(m_axes[a], a)) { return false; }
    }
    m_dimension = D;
    m_bin_number = 1;
    for (axis_t& a : m_axes) {
      a.m_offset = m_bin_number;
      m_bin_number *= a.bins() + 2;
    }
    m_bin_entries.assign(m_bin_number, 0);
    m_bin_Sw.assign(m_bin_number, 0);
    m_bin_Sw2.assign(m_bin_number, 0);
    m_bin_Sxw.assign(m_bin_number, std::vector<double>(D, 0));
    m_bin_Sx2w = m_bin_Sxw;
    m_in_range_plane_Sxyw.assign(D * (D - 1) / 2, 0);
    if (PROFILE) { m_bin_Svw.assign(m_bin_number, 0); m_bin_Sv2w = m_bin_Svw; }
    return true;
  }
  bool ConfigureFixed(const unsigned (&n)[D], const double (&lo)[D], const double (&hi)[D]) {
    return Configure([&](axis_t& ax, unsigned a) { return ax.configure(n[a], lo[a], hi[a]); });
  }
  bool ConfigureEdges(const std::vector<double>* const (&edges)[D]) {
    return Configure([&](axis_t& ax, unsigned a) { return ax.configure(*edges[a]); });
  }

  bool FillAt(const double (&x)[D], double w, double v = 0) {
    if (m_dimension != D) { return false; }
    if (PROFILE && m_cut_v && (v < m_min_v || v >= m_max_v)) { return true; }
    unsigned at = 0;
    bool in_range = true;
    for (unsigned a = 0; a < D; ++a) {
      bn_t i;
      if (!m_axes[a].coord_to_absolute_index(x[a], i)) { return false; }
      if (i == 0 || i == m_axes[a].bins() + 1) { in_range = false; }
      at += i * m_axes[a].m_offset;
    }
    ++m_bin_entries[at];
    m_bin_Sw[at] += w;
    m_bin_Sw2[at] += w * w;
    ++m_all_entries;
    if (in_range) {
      if constexpr (D == 2) { m_in_range_plane_Sxyw[0] += x[0] * x[1] * w; }
      if constexpr (D == 3) {
        m_in_range_plane_Sxyw[0] += x[0] * x[1] * w;
        m_in_range_plane_Sxyw[1] += x[1] * x[2] * w;
        m_in_range_plane_Sxyw[2] += x[2] * x[0] * w;
      }
      ++m_in_range_entries;
      m_in_range_Sw += w;
      m_in_range_Sw2 += w * w;
    }
    for (unsigned a = 0; a < D; ++a) {
      const double xw = x[a] * w, x2w = x[a] * xw;
      m_bin_Sxw[at][a] += xw;
      m_bin_Sx2w[at][a] += x2w;
      if (in_range) { m_in_range_Sxw[a] += xw; m_in_range_Sx2w[a] += x2w; }
    }
    if (PROFILE) {
      const double vw = v * w;
      m_bin_Svw[at] += vw;
      m_bin_Sv2w[at] += v * vw;
    }
    return true;
  }

  double get_bin_height(unsigned at) const { return !PROFILE ? m_bin_Sw[at] : m_bin_Sw[at] != 0 ? m_bin_Svw[at] / m_bin_Sw[at] : 0; }
  /// The error of a bin's height; of a profile it is the spread of v in the bin over the root of its weight.
  double Error(unsigned at) const { return !PROFILE ? std::sqrt(m_bin_Sw2[at]) : m_bin_Sw[at] == 0 ? 0 : SpreadV(at) / std::sqrt(m_bin_Sw[at]); }
  double SpreadV(unsigned at) const { return m_bin_Sw[at] == 0 ? 0 : Spread(m_bin_Sw[at], m_bin_Svw[at], m_bin_Sv2w[at]); }
  static double Spread(double sw, double sx, double sx2) {
    const double mean = sx / sw;
    return std::sqrt(std::fabs((sx2 / sw) - mean * mean));
  }
  double Mean(unsigned a) const { return m_in_range_Sw == 0 ? 0 : m_in_range_Sxw[a] / m_in_range_Sw; }
  double Rms(unsigned a) const { return m_in_range_Sw == 0 ? 0 : Spread(m_in_range_Sw, m_in_range_Sxw[a], m_in_range_Sx2w[a]); }

  /// @return the place of a bin from its number on each axis, or -1
  template <typename... I>
  long long At(I... is) const {
    static_assert(sizeof...(I) == D, "one number for each axis");
    if (m_dimension != D) { return -1; }
    const int in[D] = {static_cast<int>(is)...};
    unsigned at = 0;
    for (unsigned a = 0; a < D; ++a) {
      bn_t i;
      if (!m_axes[a].in_range_to_absolute_index(in[a], i)) { return -1; }
      at += i * m_axes[a].m_offset;
    }
    return at;
  }
  bool is_out(unsigned at) const {
    for (unsigned a = static_cast<unsigned>(m_axes.size()); a-- > 0;) {
      const unsigned i = at / m_axes[a].m_offset;
      if (i == 0 || i == m_axes[a].bins() + 1) { return true; }
      at -= i * m_axes[a].m_offset;
    }
    return false;
  }
  /// Of all bins that have the number @p i on axis @p a, those out of range on the other axes included.
  template <typename T, typename F>
  T Along(unsigned a, int i, const F& of) const {
    T sum = 0;
    bn_t want;
    if (m_dimension == 0 || !m_axes[a].in_range_to_absolute_index(i, want)) { return 0; }
    for (unsigned at = 0; at < m_bin_number; ++at) {
      if (at / m_axes[a].m_offset % (m_axes[a].bins() + 2) == want) { sum += of(at); }
    }
    return sum;
  }

  std::string m_title;
  unsigned m_dimension = 0, m_bin_number = 0;
  std::vector<unsigned> m_bin_entries;
  std::vector<double> m_bin_Sw, m_bin_Sw2;
  std::vector<std::vector<double>> m_bin_Sxw, m_bin_Sx2w;
  std::vector<axis_t> m_axes;
  std::vector<double> m_in_range_plane_Sxyw;
  annotations_t m_annotations;
  unsigned m_all_entries = 0, m_in_range_entries = 0;
  double m_in_range_Sw = 0, m_in_range_Sw2 = 0;
  std::vector<double> m_in_range_Sxw, m_in_range_Sx2w;
  std::vector<double> m_bin_Svw, m_bin_Sv2w;  ///< of a profile
  bool m_cut_v = false;                       ///< whether a value of v outside [m_min_v, m_max_v) is left out
  double m_min_v = 0, m_max_v = 0;

 private:
  void ResetTotals() {
    m_all_entries = m_in_range_entries = 0;
    m_in_range_Sw = m_in_range_Sw2 = 0;
    m_in_range_Sxw.assign(m_dimension, 0);
    m_in_range_Sx2w.assign(m_dimension, 0);
  }
  void SumTotals() {
    ResetTotals();
    for (unsigned i = 0; i < m_bin_number; ++i) {
      if (!is_out(i)) {
        m_in_range_entries += m_bin_entries[i];
        m_in_range_Sw += m_bin_Sw[i];
        m_in_range_Sw2 += m_bin_Sw2[i];
        for (unsigned a = 0; a < m_dimension; ++a) { m_in_range_Sxw[a] += m_bin_Sxw[i][a]; m_in_range_Sx2w[a] += m_bin_Sx2w[i][a]; }
      }
      m_all_entries += m_bin_entries[i];
    }
  }
  double Heights(bool inside, bool outside) const {
    double sum = 0;
    for (unsigned i = 0; i < m_bin_number; ++i) {
      if (is_out(i) ? outside : inside) { sum += get_bin_height(i); }
    }
    return sum;
  }
  template <typename F>
  double Extreme(const F& better) const {
    double value = 0;
    bool first = true;
    for (unsigned i = 0; i < m_bin_number; ++i) {
      if (is_out(i)) { continue; }
      const double h = get_bin_height(i);
      if (first || better(h, value)) { value = h; }
      first = false;
    }
    return value;
  }
};

/// One axis: h1d and p1d.
template <bool PROFILE>
class b1 : public base_histo<1, PROFILE> {
  using base = base_histo<1, PROFILE>;

 public:
  using axis_t = typename base::axis_t;
  double mean() const { return this->Mean(0); }
  double rms() const { return this->Rms(0); }
  int coord_to_index(double x) const { return axis().coord_to_index(x); }
  unsigned bin_entries(int i) const { const auto at = this->At(i); return at < 0 ? 0 : this->m_bin_entries[at]; }
  double bin_Sw(int i) const { const auto at = this->At(i); return at < 0 ? 0 : this->m_bin_Sw[at]; }
  double bin_Sw2(int i) const { const auto at = this->At(i); return at < 0 ? 0 : this->m_bin_Sw2[at]; }
  double bin_Sxw(int i) const { const auto at = this->At(i); return at < 0 ? 0 : this->m_bin_Sxw[at][0]; }
  double bin_Sx2w(int i) const { const auto at = this->At(i); return at < 0 ? 0 : this->m_bin_Sx2w[at][0]; }
  double bin_height(int i) const { const auto at = this->At(i); return at < 0 ? 0 : this->get_bin_height(static_cast<unsigned>(at)); }
  double bin_error(int i) const { const auto at = this->At(i); return at < 0 ? 0 : this->Error(static_cast<unsigned>(at)); }
  double bin_center(int i) const { return axis().bin_center(i); }
  double bin_mean(int i) const { const double sw = bin_Sw(i); return sw == 0 ? 0 : bin_Sxw(i) / sw; }
  double bin_rms(int i) const { const double sw = bin_Sw(i); return sw == 0 ? 0 : base::Spread(sw, bin_Sxw(i), bin_Sx2w(i)); }
  const axis_t& axis() const { return this->m_axes[0]; }
  axis_t& axis() { return this->m_axes[0]; }

  bool configure(unsigned n, double lo, double hi) { return this->ConfigureFixed({n}, {lo}, {hi}); }
  bool configure(const std::vector<double>& edges) { return this->ConfigureEdges({&edges}); }
};

class h1d : public b1<false> {
 public:
  static const std::string& s_class() { static const std::string s("tools::histo::h1d"); return s; }
  const std::string& s_cls() const { return s_class(); }
  h1d() : h1d("", 10, 0, 1) {}
  h1d(const std::string& title, unsigned n, double lo, double hi) { m_title = title; configure(n, lo, hi); }
  h1d(const std::string& title, const std::vector<double>& edges) { m_title = title; configure(edges); }
  bool fill(double x, double w = 1) { return FillAt({x}, w); }
  bool Fill(double x, double w = 1) { return fill(x, w); }
  bool add(const h1d& o) { Add(o); return true; }
};

class p1d : public b1<true> {
 public:
  static const std::string& s_class() { static const std::string s("tools::histo::p1d"); return s; }
  const std::string& s_cls() const { return s_class(); }
  p1d() : p1d("", 10, 0, 1) {}
  p1d(const std::string& title, unsigned n, double lo, double hi) { m_title = title; configure(n, lo, hi); }
  p1d(const std::string& title, unsigned n, double lo, double hi, double vmin, double vmax) { m_title = title; configure(n, lo, hi, vmin, vmax); }
  p1d(const std::string& title, const std::vector<double>& edges) { m_title = title; configure(edges); }
  p1d(const std::string& title, const std::vector<double>& edges, double vmin, double vmax) { m_title = title; configure(edges, vmin, vmax); }
  using b1<true>::configure;
  bool configure(unsigned n, double lo, double hi, double vmin, double vmax) { return configure(n, lo, hi) && Cut(vmin, vmax); }
  bool configure(const std::vector<double>& edges, double vmin, double vmax) { return configure(edges) && Cut(vmin, vmax); }
  bool fill(double x, double v, double w = 1) { return FillAt({x}, w, v); }
  bool add(const p1d& o) { Add(o); return true; }
  double bin_Svw(int i) const { const auto at = At(i); return at < 0 ? 0 : m_bin_Svw[at]; }
  double bin_Sv2w(int i) const { const auto at = At(i); return at < 0 ? 0 : m_bin_Sv2w[at]; }
  double bin_rms_value(int i) const { const auto at = At(i); return at < 0 ? 0 : SpreadV(static_cast<unsigned>(at)); }
  bool cut_v() const { return m_cut_v; }
  double min_v() const { return m_min_v; }
  double max_v() const { return m_max_v; }

 private:
  bool Cut(double lo, double hi) { m_cut_v = true; m_min_v = lo; m_max_v = hi; return true; }
};

/// Two axes: h2d and p2d.
template <bool PROFILE>
class b2 : public base_histo<2, PROFILE> {
  using base = base_histo<2, PROFILE>;

 public:
  using axis_t = typename base::axis_t;
  double mean_x() const { return this->Mean(0); }
  double mean_y() const { return this->Mean(1); }
  double rms_x() const { return this->Rms(0); }
  double rms_y() const { return this->Rms(1); }
  double Sxyw() const { return this->m_in_range_plane_Sxyw[0]; }
  int coord_to_index_x(double x) const { return axis_x().coord_to_index(x); }
  int coord_to_index_y(double y) const { return axis_y().coord_to_index(y); }
  unsigned bin_entries(int i, int j) const { const auto at = this->At(i, j); return at < 0 ? 0 : this->m_bin_entries[at]; }
  double bin_Sw(int i, int j) const { const auto at = this->At(i, j); return at < 0 ? 0 : this->m_bin_Sw[at]; }
  double bin_Sw2(int i, int j) const { const auto at = this->At(i, j); return at < 0 ? 0 : this->m_bin_Sw2[at]; }
  double bin_Sxw(int i, int j) const { const auto at = this->At(i, j); return at < 0 ? 0 : this->m_bin_Sxw[at][0]; }
  double bin_Sx2w(int i, int j) const { const auto at = this->At(i, j); return at < 0 ? 0 : this->m_bin_Sx2w[at][0]; }
  double bin_Syw(int i, int j) const { const auto at = this->At(i, j); return at < 0 ? 0 : this->m_bin_Sxw[at][1]; }
  double bin_Sy2w(int i, int j) const { const auto at = this->At(i, j); return at < 0 ? 0 : this->m_bin_Sx2w[at][1]; }
  double bin_height(int i, int j) const { const auto at = this->At(i, j); return at < 0 ? 0 : this->get_bin_height(static_cast<unsigned>(at)); }
  double bin_error(int i, int j) const { const auto at = this->At(i, j); return at < 0 ? 0 : this->Error(static_cast<unsigned>(at)); }
  double bin_center_x(int i) const { return axis_x().bin_center(i); }
  double bin_center_y(int j) const { return axis_y().bin_center(j); }
  double bin_mean_x(int i, int j) const { const double sw = bin_Sw(i, j); return sw == 0 ? 0 : bin_Sxw(i, j) / sw; }
  double bin_mean_y(int i, int j) const { const double sw = bin_Sw(i, j); return sw == 0 ? 0 : bin_Syw(i, j) / sw; }
  double bin_rms_x(int i, int j) const { const double sw = bin_Sw(i, j); return sw == 0 ? 0 : base::Spread(sw, bin_Sxw(i, j), bin_Sx2w(i, j)); }
  double bin_rms_y(int i, int j) const { const double sw = bin_Sw(i, j); return sw == 0 ? 0 : base::Spread(sw, bin_Syw(i, j), bin_Sy2w(i, j)); }
  unsigned bin_entries_x(int i) const { return this->template Along<unsigned>(0, i, [this](unsigned at) { return this->m_bin_entries[at]; }); }
  unsigned bin_entries_y(int j) const { return this->template Along<unsigned>(1, j, [this](unsigned at) { return this->m_bin_entries[at]; }); }
  double bin_height_x(int i) const { return this->template Along<double>(0, i, [this](unsigned at) { return this->get_bin_height(at); }); }
  double bin_height_y(int j) const { return this->template Along<double>(1, j, [this](unsigned at) { return this->get_bin_height(at); }); }
  const axis_t& axis_x() const { return this->m_axes[0]; }
  const axis_t& axis_y() const { return this->m_axes[1]; }
  axis_t& axis_x() { return this->m_axes[0]; }
  axis_t& axis_y() { return this->m_axes[1]; }

  bool configure(unsigned nx, double x0, double x1, unsigned ny, double y0, double y1) { return this->ConfigureFixed({nx, ny}, {x0, y0}, {x1, y1}); }
  bool configure(const std::vector<double>& x, const std::vector<double>& y) { return this->ConfigureEdges({&x, &y}); }
};

class h2d : public b2<false> {
 public:
  static const std::string& s_class() { static const std::string s("tools::histo::h2d"); return s; }
  const std::string& s_cls() const { return s_class(); }
  h2d() : h2d("", 10, 0, 1, 10, 0, 1) {}
  h2d(const std::string& title, unsigned nx, double x0, double x1, unsigned ny, double y0, double y1) { m_title = title; configure(nx, x0, x1, ny, y0, y1); }
  h2d(const std::string& title, const std::vector<double>& x, const std::vector<double>& y) { m_title = title; configure(x, y); }
  bool fill(double x, double y, double w = 1) { return FillAt({x, y}, w); }
  bool Fill(double x, double y, double w = 1) { return fill(x, y, w); }
  bool add(const h2d& o) { Add(o); return true; }
};

class p2d : public b2<true> {
 public:
  static const std::string& s_class() { static const std::string s("tools::histo::p2d"); return s; }
  const std::string& s_cls() const { return s_class(); }
  p2d() : p2d("", 10, 0, 1, 10, 0, 1) {}
  p2d(const std::string& title, unsigned nx, double x0, double x1, unsigned ny, double y0, double y1) { m_title = title; configure(nx, x0, x1, ny, y0, y1); }
  p2d(const std::string& title, unsigned nx, double x0, double x1, unsigned ny, double y0, double y1, double v0, double v1) {
    m_title = title;
    configure(nx, x0, x1, ny, y0, y1, v0, v1);
  }
  p2d(const std::string& title, const std::vector<double>& x, const std::vector<double>& y) { m_title = title; configure(x, y); }
  p2d(const std::string& title, const std::vector<double>& x, const std::vector<double>& y, double v0, double v1) { m_title = title; configure(x, y, v0, v1); }
  using b2<true>::configure;
  bool configure(unsigned nx, double x0, double x1, unsigned ny, double y0, double y1, double v0, double v1) {
    return configure(nx, x0, x1, ny, y0, y1) && Cut(v0, v1);
  }
  bool configure(const std::vector<double>& x, const std::vector<double>& y, double v0, double v1) { return configure(x, y) && Cut(v0, v1); }
  bool fill(double x, double y, double v, double w = 1) { return FillAt({x, y}, w, v); }
  bool add(const p2d& o) { Add(o); return true; }
  double bin_Svw(int i, int j) const { const auto at = At(i, j); return at < 0 ? 0 : m_bin_Svw[at]; }
  double bin_Sv2w(int i, int j) const { const auto at = At(i, j); return at < 0 ? 0 : m_bin_Sv2w[at]; }
  double bin_rms_value(int i, int j) const { const auto at = At(i, j); return at < 0 ? 0 : SpreadV(static_cast<unsigned>(at)); }
  bool cut_v() const { return m_cut_v; }
  double min_v() const { return m_min_v; }
  double max_v() const { return m_max_v; }

 private:
  bool Cut(double lo, double hi) { m_cut_v = true; m_min_v = lo; m_max_v = hi; return true; }
};

class h3d : public base_histo<3, false> {
 public:
  static const std::string& s_class() { static const std::string s("tools::histo::h3d"); return s; }
  const std::string& s_cls() const { return s_class(); }
  h3d() : h3d("", 10, 0, 1, 10, 0, 1, 10, 0, 1) {}
  h3d(const std::string& title, unsigned nx, double x0, double x1, unsigned ny, double y0, double y1, unsigned nz, double z0, double z1) {
    m_title = title;
    configure(nx, x0, x1, ny, y0, y1, nz, z0, z1);
  }
  h3d(const std::string& title, const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& z) { m_title = title; configure(x, y, z); }
  bool configure(unsigned nx, double x0, double x1, unsigned ny, double y0, double y1, unsigned nz, double z0, double z1) {
    return ConfigureFixed({nx, ny, nz}, {x0, y0, z0}, {x1, y1, z1});
  }
  bool configure(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& z) { return ConfigureEdges({&x, &y, &z}); }
  bool fill(double x, double y, double z, double w = 1) { return FillAt({x, y, z}, w); }
  bool Fill(double x, double y, double z, double w = 1) { return fill(x, y, z, w); }
  bool add(const h3d& o) { Add(o); return true; }

  double mean_x() const { return Mean(0); }
  double mean_y() const { return Mean(1); }
  double mean_z() const { return Mean(2); }
  double rms_x() const { return Rms(0); }
  double rms_y() const { return Rms(1); }
  double rms_z() const { return Rms(2); }
  double Sxyw() const { return m_in_range_plane_Sxyw[0]; }
  double Syzw() const { return m_in_range_plane_Sxyw[1]; }
  double Szxw() const { return m_in_range_plane_Sxyw[2]; }
  unsigned bin_entries(int i, int j, int k) const { const auto at = At(i, j, k); return at < 0 ? 0 : m_bin_entries[at]; }
  double bin_height(int i, int j, int k) const { const auto at = At(i, j, k); return at < 0 ? 0 : get_bin_height(static_cast<unsigned>(at)); }
  double bin_error(int i, int j, int k) const { const auto at = At(i, j, k); return at < 0 ? 0 : Error(static_cast<unsigned>(at)); }
  double bin_center_x(int i) const { return axis_x().bin_center(i); }
  double bin_center_y(int j) const { return axis_y().bin_center(j); }
  double bin_center_z(int k) const { return axis_z().bin_center(k); }
  const axis_t& axis_x() const { return m_axes[0]; }
  const axis_t& axis_y() const { return m_axes[1]; }
  const axis_t& axis_z() const { return m_axes[2]; }
};

}  // namespace histo
}  // namespace tools
