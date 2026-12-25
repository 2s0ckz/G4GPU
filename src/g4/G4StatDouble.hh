// The mean and scatter of numbers with weights, step for step as Geant4 11.1.1's G4StatDouble, whose rms is that of the numbers and not of their mean.
#pragma once
#include <algorithm>
#include <climits>
#include <cmath>
#include "g4/globals.hh"

class G4StatDouble {
 public:
  G4StatDouble() { reset(); }
  /// As there: the scale of a number made this way is 0, so its mean() is 0 until reset().
  G4StatDouble(G4double x) { fill(x); }
  virtual ~G4StatDouble() = default;
  G4StatDouble(const G4StatDouble&) = default;
  G4StatDouble& operator=(const G4StatDouble&) = default;
  G4StatDouble& operator=(const G4double& x) { reset(); fill(x); return *this; }
  G4StatDouble& operator+=(const G4double& x) { fill(x); return *this; }
  G4StatDouble& operator+=(const G4StatDouble& other) { add(&other); return *this; }

  void reset() { m_sum_wx = m_sum_wx2 = m_sum_w = m_sum_w2 = 0; m_n = 0; m_scale = 1; }
  void fill(G4double x, G4double weight = 1.) {
    m_sum_wx += x * weight;
    m_sum_wx2 += x * x * weight;
    if (m_n < INT_MAX) { ++m_n; }
    m_sum_w += weight;
    m_sum_w2 += weight * weight;
    if (weight <= 0.) { G4cout << "[G4StatDouble::fill] WARNING: weight<=0. " << weight << G4endl; }
  }
  void scale(G4double x) { m_scale = m_scale * x; }
  void add(const G4StatDouble* o) {
    m_n += o->m_n;
    m_sum_w += o->m_sum_w;
    m_sum_w2 += o->m_sum_w2;
    m_sum_wx += o->m_sum_wx;
    m_sum_wx2 += o->m_sum_wx2;
  }

  G4double mean() const { return m_scale * (m_sum_w > 0. ? m_sum_wx / m_sum_w : 0.); }
  G4double rms() { return rms(m_sum_wx, m_sum_wx2, m_sum_w, m_n); }
  /// The same for another sum of weights and number of entries, most of which left nothing here.
  G4double mean(G4double ext_sum_w) const {
    G4double factor = 0.;
    if (ext_sum_w > 0) { factor = m_sum_w; factor /= ext_sum_w; }
    return mean() * factor;
  }
  G4double rms(G4double ext_sum_w, G4int ext_n) { return rms(m_sum_wx, m_sum_wx2, ext_sum_w, ext_n); }

  G4int n() const { return m_n; }
  G4double sum_w() const { return m_sum_w; }
  G4double sum_w2() const { return m_sum_w2; }
  G4double sum_wx() const { return m_sum_wx; }
  G4double sum_wx2() const { return m_sum_wx2; }

 protected:
  G4double rms(G4double sum_wx, G4double sum_wx2, G4double sum_w, G4int n) {
    if (n <= 1) { return 0. * m_scale; }
    const G4double average = sum_wx / sum_w, xn = n;
    return std::sqrt((std::max)((xn / (xn - 1)) * ((sum_wx2 / sum_w) - (average * average)), 0.)) * m_scale;
  }

  G4double m_sum_wx = 0.0, m_sum_wx2 = 0.0;
  G4int m_n = 0;
  G4double m_sum_w = 0.0, m_sum_w2 = 0.0, m_scale = 0.0;
};
