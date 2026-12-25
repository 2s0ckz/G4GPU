// G4ThreeVector and G4RotationMatrix, the CLHEP types Geant4 uses for geometry.
//
// The names are CLHEP's, and so is the order of the operations: the same program gets the same bits (tests/test_small.cu). Left out: rapidity and eta, Euler angles read back
// out of a matrix, HepAxisAngle, HepEulerAngles, everything of four-vectors.
#pragma once
#include <cmath>
#include <cstdio>
#include <iosfwd>
#include "g4/G4Types.hh"

class G4RotationMatrix;

class G4ThreeVector {
 public:
  G4ThreeVector() : d_{0, 0, 0} {}
  explicit G4ThreeVector(G4double x) : d_{x, 0, 0} {}
  G4ThreeVector(G4double x, G4double y) : d_{x, y, 0} {}
  G4ThreeVector(G4double x, G4double y, G4double z) : d_{x, y, z} {}

  G4double x() const { return d_[0]; }
  G4double y() const { return d_[1]; }
  G4double z() const { return d_[2]; }
  G4double getX() const { return d_[0]; }
  G4double getY() const { return d_[1]; }
  G4double getZ() const { return d_[2]; }
  G4double operator[](G4int i) const { return d_[i]; }
  G4double& operator[](G4int i) { return d_[i]; }
  G4double operator()(G4int i) const { return d_[i]; }
  G4double& operator()(G4int i) { return d_[i]; }
  void setX(G4double v) { d_[0] = v; }
  void setY(G4double v) { d_[1] = v; }
  void setZ(G4double v) { d_[2] = v; }
  void set(G4double x, G4double y, G4double z) { d_[0] = x; d_[1] = y; d_[2] = z; }

  G4double mag2() const { return x() * x() + y() * y() + z() * z(); }
  G4double mag() const { return std::sqrt(mag2()); }
  G4double r() const { return mag(); }
  G4double getR() const { return mag(); }
  G4double perp2() const { return x() * x() + y() * y(); }
  G4double perp() const { return std::sqrt(perp2()); }
  G4double rho() const { return perp(); }
  G4double getRho() const { return perp(); }
  G4double theta() const { return x() == 0.0 && y() == 0.0 && z() == 0.0 ? 0.0 : std::atan2(perp(), z()); }
  G4double phi() const { return x() == 0.0 && y() == 0.0 ? 0.0 : std::atan2(y(), x()); }
  G4double getTheta() const { return theta(); }
  G4double getPhi() const { return phi(); }
  G4double cosTheta() const { const G4double t = mag(); return t == 0.0 ? 1.0 : z() / t; }
  G4double cos2Theta() const { const G4double t = mag2(); return t == 0.0 ? 1.0 : z() * z() / t; }

  void setMag(G4double to) {
    G4double factor = mag();
    if (factor == 0) { std::fprintf(stderr, "Hep3Vector::setMag() - zero vector can't be stretched\n"); return; }
    factor = to / factor;
    set(x() * factor, y() * factor, z() * factor);
  }
  void setR(G4double to) { setMag(to); }
  void setTheta(G4double th) {
    const G4double ma = mag(), ph = phi();
    set(ma * std::sin(th) * std::cos(ph), ma * std::sin(th) * std::sin(ph), ma * std::cos(th));
  }
  void setPhi(G4double ph) { const G4double xy = perp(); set(xy * std::cos(ph), xy * std::sin(ph), z()); }
  void setPerp(G4double to) { const G4double p = perp(); if (p != 0.0) { d_[0] *= to / p; d_[1] *= to / p; } }
  void setRho(G4double to) { setPerp(to); }
  void setRThetaPhi(G4double r, G4double theta, G4double phi) {
    const G4double rho = r * std::sin(theta);
    set(rho * std::cos(phi), rho * std::sin(phi), r * std::cos(theta));
  }
  void setRhoPhiZ(G4double rho, G4double phi, G4double z) { set(rho * std::cos(phi), rho * std::sin(phi), z); }

  G4double dot(const G4ThreeVector& v) const { return x() * v.x() + y() * v.y() + z() * v.z(); }
  G4ThreeVector cross(const G4ThreeVector& p) const {
    return {y() * p.z() - p.y() * z(), z() * p.x() - p.z() * x(), x() * p.y() - p.x() * y()};
  }
  G4ThreeVector unit() const {
    const G4double tot = mag2();
    G4ThreeVector p(*this);
    return tot > 0.0 ? p *= (1.0 / std::sqrt(tot)) : p;
  }
  G4ThreeVector orthogonal() const {
    const G4double xx = x() < 0.0 ? -x() : x(), yy = y() < 0.0 ? -y() : y(), zz = z() < 0.0 ? -z() : z();
    if (xx < yy) { return xx < zz ? G4ThreeVector(0, z(), -y()) : G4ThreeVector(y(), -x(), 0); }
    return yy < zz ? G4ThreeVector(-z(), 0, x()) : G4ThreeVector(y(), -x(), 0);
  }

  // ---- against another vector
  G4double perp2(const G4ThreeVector& p) const {
    const G4double tot = p.mag2(), ss = dot(p);
    return tot > 0.0 ? mag2() - ss * ss / tot : mag2();
  }
  G4double perp(const G4ThreeVector& p) const { return std::sqrt(perp2(p)); }
  G4double cosTheta(const G4ThreeVector& q) const {
    const G4double ptot2 = mag2() * q.mag2();
    if (ptot2 <= 0) { return 0.0; }
    const G4double arg = dot(q) / std::sqrt(ptot2);
    return arg > 1.0 ? 1.0 : arg < -1.0 ? -1.0 : arg;
  }
  G4double angle(const G4ThreeVector& q) const { return std::acos(cosTheta(q)); }
  G4double theta(const G4ThreeVector& q) const { return angle(q); }
  G4double angle() const { return theta(); }
  G4double deltaPhi(const G4ThreeVector& v2) const {
    constexpr G4double pi = 3.14159265358979323846;
    G4double dphi = v2.getPhi() - getPhi();
    if (dphi > pi) { dphi -= 2 * pi; } else if (dphi <= -pi) { dphi += 2 * pi; }
    return dphi;
  }
  G4double azimAngle(const G4ThreeVector& v2) const { return deltaPhi(v2); }
  G4ThreeVector project() const { return {0, 0, z()}; }
  G4ThreeVector perpPart() const { return {x(), y(), 0}; }
  G4ThreeVector project(const G4ThreeVector& v2) const;
  G4ThreeVector perpPart(const G4ThreeVector& v2) const { return *this - project(v2); }
  G4double diff2(const G4ThreeVector& p) const { return (*this - p).mag2(); }
  G4bool isNear(const G4ThreeVector& v, G4double epsilon = 100 * 2.22045e-16) const { return (*this - v).mag2() <= dot(v) * epsilon * epsilon; }
  G4double howNear(const G4ThreeVector& v) const {
    const G4double d = (*this - v).mag2(), vdv = dot(v);
    if (vdv > 0 && d < vdv) { return std::sqrt(d / vdv); }
    return vdv == 0 && d == 0 ? 0 : 1;
  }

  // ---- turned
  G4ThreeVector& rotateX(G4double a) {
    const G4double s = std::sin(a), c = std::cos(a);
    set(x(), y() * c - z() * s, z() * c + y() * s);
    return *this;
  }
  G4ThreeVector& rotateY(G4double a) {
    const G4double s = std::sin(a), c = std::cos(a);
    set(x() * c + z() * s, y(), z() * c - x() * s);
    return *this;
  }
  G4ThreeVector& rotateZ(G4double a) {
    const G4double s = std::sin(a), c = std::cos(a);
    set(x() * c - y() * s, y() * c + x() * s, z());
    return *this;
  }
  /// From a frame whose z axis is the unit vector @p to into the one in which @p to is given.
  G4ThreeVector& rotateUz(const G4ThreeVector& to) {
    const G4double u1 = to.x(), u2 = to.y(), u3 = to.z();
    G4double up = u1 * u1 + u2 * u2;
    if (up > 0) {
      up = std::sqrt(up);
      set((u1 * u3 * x() - u2 * y()) / up + u1 * z(), (u2 * u3 * x() + u1 * y()) / up + u2 * z(), -up * x() + u3 * z());
    } else if (u3 < 0.) {
      set(-x(), y(), -z());
    }
    return *this;
  }
  /// CLHEP has two of these, and they differ in the last digit: this one turns by a G4RotationMatrix, the next one does its own arithmetic.
  G4ThreeVector& rotate(G4double angle, const G4ThreeVector& axis);
  G4ThreeVector& rotate(const G4ThreeVector& axis, G4double angle);
  G4ThreeVector& operator*=(const G4RotationMatrix& m);
  G4ThreeVector& transform(const G4RotationMatrix& m);

  G4ThreeVector operator+(const G4ThreeVector& v) const { return {x() + v.x(), y() + v.y(), z() + v.z()}; }
  G4ThreeVector operator-(const G4ThreeVector& v) const { return {x() - v.x(), y() - v.y(), z() - v.z()}; }
  G4ThreeVector operator-() const { return {-x(), -y(), -z()}; }
  G4ThreeVector operator*(G4double a) const { return {a * x(), a * y(), a * z()}; }
  /// By way of 1/a, as in CLHEP.
  G4ThreeVector operator/(G4double a) const { return *this * (1.0 / a); }
  G4double operator*(const G4ThreeVector& v) const { return dot(v); }
  G4ThreeVector& operator+=(const G4ThreeVector& v) { d_[0] += v.x(); d_[1] += v.y(); d_[2] += v.z(); return *this; }
  G4ThreeVector& operator-=(const G4ThreeVector& v) { d_[0] -= v.x(); d_[1] -= v.y(); d_[2] -= v.z(); return *this; }
  G4ThreeVector& operator*=(G4double a) { d_[0] *= a; d_[1] *= a; d_[2] *= a; return *this; }
  G4ThreeVector& operator/=(G4double a) { return *this *= 1.0 / a; }
  G4bool operator==(const G4ThreeVector& v) const { return x() == v.x() && y() == v.y() && z() == v.z(); }
  G4bool operator!=(const G4ThreeVector& v) const { return !(*this == v); }
  /// By z, then y, then x.
  G4int compare(const G4ThreeVector& v) const {
    for (G4int i = 2; i >= 0; --i) { if (d_[i] > v.d_[i]) { return 1; } if (d_[i] < v.d_[i]) { return -1; } }
    return 0;
  }
  G4bool operator<(const G4ThreeVector& v) const { return compare(v) < 0; }
  G4bool operator>(const G4ThreeVector& v) const { return compare(v) > 0; }

 private:
  G4double d_[3];
};

inline G4ThreeVector operator*(G4double a, const G4ThreeVector& v) { return v * a; }
inline G4ThreeVector G4ThreeVector::project(const G4ThreeVector& v2) const {
  const G4double m = v2.mag2();
  if (m == 0) { std::fprintf(stderr, "Hep3Vector::project() - Attempt to take projection of vector against zero reference vector\n"); return project(); }
  return v2 * (dot(v2) / m);
}
template <typename Traits>
std::basic_ostream<char, Traits>& operator<<(std::basic_ostream<char, Traits>& os, const G4ThreeVector& v) {
  return os << "(" << v.x() << "," << v.y() << "," << v.z() << ")";
}

/// A 3x3 rotation, built the way CLHEP builds one: start from the identity and apply
/// rotateX/rotateY/rotateZ in turn.
///
/// Beware the convention, which this reproduces because Geant4 code depends on it: the matrix
/// handed to G4PVPlacement or a boolean solid is the *world to solid* map, so the solid ends
/// up rotated by its inverse. `rot->rotateY(35*deg)` tilts the frame by +35 degrees, which
/// tilts the object by -35. This is one of the oldest tripwires in Geant4 and it is
/// deliberately not "fixed" here - code moved from Geant4 would then place things differently.
class G4RotationMatrix {
 public:
  G4RotationMatrix() { setIdentity(); }

  /// From nine row-major elements.
  ///
  /// Not part of CLHEP's interface, and here only so that a matrix computed elsewhere - the
  /// anchor chain in builder/model.hh, which has no G4 types - can be handed over without
  /// being decomposed back into three Euler angles and rebuilt, which for a composed rotation
  /// is neither exact nor unique.
  explicit G4RotationMatrix(const G4double* row_major) { for (int i = 0; i < 9; ++i) { m_[i] = row_major[i]; } }
  G4RotationMatrix(const G4ThreeVector& axis, G4double delta) { set(axis, delta); }
  /// Euler angles in CLHEP's sense: this is the matrix of the frame, the inverse of what turns a body by them.
  G4RotationMatrix(G4double phi, G4double theta, G4double psi) { set(phi, theta, psi); }
  /// From three columns, which are made orthogonal and of length 1 first.
  G4RotationMatrix(const G4ThreeVector& x, const G4ThreeVector& y, const G4ThreeVector& z) { set(x, y, z); }

  void setIdentity() { for (int i = 0; i < 9; ++i) { m_[i] = (i % 4 == 0) ? 1.0 : 0.0; } }
  G4RotationMatrix& set(const G4ThreeVector& axis, G4double delta);
  G4RotationMatrix& set(G4double phi, G4double theta, G4double psi);
  G4RotationMatrix& set(const G4ThreeVector& x, const G4ThreeVector& y, const G4ThreeVector& z);
  G4RotationMatrix& setRows(const G4ThreeVector& x, const G4ThreeVector& y, const G4ThreeVector& z) { set(x, y, z); return invert(); }

  G4double xx() const { return m_[0]; }
  G4double xy() const { return m_[1]; }
  G4double xz() const { return m_[2]; }
  G4double yx() const { return m_[3]; }
  G4double yy() const { return m_[4]; }
  G4double yz() const { return m_[5]; }
  G4double zx() const { return m_[6]; }
  G4double zy() const { return m_[7]; }
  G4double zz() const { return m_[8]; }
  G4double operator()(G4int i, G4int j) const { return m_[3 * i + j]; }
  G4ThreeVector colX() const { return {m_[0], m_[3], m_[6]}; }
  G4ThreeVector colY() const { return {m_[1], m_[4], m_[7]}; }
  G4ThreeVector colZ() const { return {m_[2], m_[5], m_[8]}; }
  G4ThreeVector rowX() const { return {m_[0], m_[1], m_[2]}; }
  G4ThreeVector rowY() const { return {m_[3], m_[4], m_[5]}; }
  G4ThreeVector rowZ() const { return {m_[6], m_[7], m_[8]}; }
  G4double phiX() const { return colX().phi(); }
  G4double phiY() const { return colY().phi(); }
  G4double phiZ() const { return colZ().phi(); }
  G4double thetaX() const { return SafeAcos(m_[6]); }
  G4double thetaY() const { return SafeAcos(m_[7]); }
  G4double thetaZ() const { return SafeAcos(m_[8]); }
  void getAngleAxis(G4double& angle, G4ThreeVector& axis) const {
    const G4double cosa = 0.5 * (xx() + yy() + zz() - 1), cosa1 = 1 - cosa;
    if (cosa1 <= 0) { angle = 0; axis = {0, 0, 1}; return; }
    G4double x = 0, y = 0, z = 0;
    if (xx() > cosa) { x = std::sqrt((xx() - cosa) / cosa1); }
    if (yy() > cosa) { y = std::sqrt((yy() - cosa) / cosa1); }
    if (zz() > cosa) { z = std::sqrt((zz() - cosa) / cosa1); }
    if (zy() < yz()) { x = -x; }
    if (xz() < zx()) { y = -y; }
    if (yx() < xy()) { z = -z; }
    angle = (cosa < -1.) ? std::acos(-1.) : std::acos(cosa);
    axis = {x, y, z};
  }
  G4bool isIdentity() const { return *this == G4RotationMatrix(); }
  G4bool operator==(const G4RotationMatrix& o) const { for (int i = 0; i < 9; ++i) { if (m_[i] != o.m_[i]) { return false; } } return true; }
  G4bool operator!=(const G4RotationMatrix& o) const { return !(*this == o); }

  G4RotationMatrix& rotateX(G4double a) {
    const G4double c = std::cos(a), s = std::sin(a);
    const G4double r[9] = {1, 0, 0, 0, c, -s, 0, s, c};
    return preMultiply(r);
  }
  G4RotationMatrix& rotateY(G4double a) {
    const G4double c = std::cos(a), s = std::sin(a);
    const G4double r[9] = {c, 0, s, 0, 1, 0, -s, 0, c};
    return preMultiply(r);
  }
  G4RotationMatrix& rotateZ(G4double a) {
    const G4double c = std::cos(a), s = std::sin(a);
    const G4double r[9] = {c, -s, 0, s, c, 0, 0, 0, 1};
    return preMultiply(r);
  }
  G4RotationMatrix& rotate(G4double a, const G4ThreeVector& axis) {
    if (a == 0.0) { return *this; }
    const G4double l = axis.mag();
    if (l == 0.0) { std::fprintf(stderr, "HepRotation::rotate() - HepRotation: zero axis\n"); return *this; }
    const G4double sa = std::sin(a), ca = std::cos(a);
    const G4double dx = axis.x() / l, dy = axis.y() / l, dz = axis.z() / l;
    const G4double r[9] = {ca + (1 - ca) * dx * dx,      (1 - ca) * dx * dy - sa * dz, (1 - ca) * dx * dz + sa * dy,
                           (1 - ca) * dy * dx + sa * dz, ca + (1 - ca) * dy * dy,      (1 - ca) * dy * dz - sa * dx,
                           (1 - ca) * dz * dx - sa * dy, (1 - ca) * dz * dy + sa * dx, ca + (1 - ca) * dz * dz};
    return preMultiply(r);
  }
  G4RotationMatrix& rotate(G4double a, const G4ThreeVector* axis) { return rotate(a, *axis); }
  /// Turns the axes into these three. Refuses, as CLHEP does with these words, what is no right-handed set of unit vectors to 0.001: a reflection, for one.
  G4RotationMatrix& rotateAxes(const G4ThreeVector& x, const G4ThreeVector& y, const G4ThreeVector& z) {
    constexpr G4double del = 0.001;
    const G4ThreeVector w = x.cross(y);
    if (std::fabs(z.x() - w.x()) > del || std::fabs(z.y() - w.y()) > del || std::fabs(z.z() - w.z()) > del || std::fabs(x.mag2() - 1.) > del || std::fabs(y.mag2() - 1.) > del ||
        std::fabs(z.mag2() - 1.) > del || std::fabs(x.dot(y)) > del || std::fabs(y.dot(z)) > del || std::fabs(z.dot(x)) > del) {
      std::fprintf(stderr, "HepRotation::rotateAxes: bad axis vectors\n");
      return *this;
    }
    const G4double r[9] = {x.x(), y.x(), z.x(), x.y(), y.y(), z.y(), x.z(), y.z(), z.z()};
    return preMultiply(r);
  }

  G4RotationMatrix inverse() const {
    G4RotationMatrix r;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) { r.m_[3 * i + j] = m_[3 * j + i]; }
    }
    return r;
  }
  G4RotationMatrix& invert() { return *this = inverse(); }

  G4ThreeVector operator*(const G4ThreeVector& v) const {
    return {m_[0] * v.x() + m_[1] * v.y() + m_[2] * v.z(),
            m_[3] * v.x() + m_[4] * v.y() + m_[5] * v.z(),
            m_[6] * v.x() + m_[7] * v.y() + m_[8] * v.z()};
  }
  G4ThreeVector operator()(const G4ThreeVector& v) const { return *this * v; }

  /// Ordinary matrix product, so `(a * b) * v` is `a * (b * v)` as CLHEP's is.
  ///
  /// Needed to compose a chain of placements - a volume anchored to another, itself anchored
  /// to a third - into the single world-to-solid map G4PVPlacement takes.
  G4RotationMatrix operator*(const G4RotationMatrix& o) const { G4RotationMatrix r = o; return r.preMultiply(m_); }
  G4RotationMatrix& operator*=(const G4RotationMatrix& o) { return *this = *this * o; }
  /// From the left.
  G4RotationMatrix& transform(const G4RotationMatrix& o) { return preMultiply(o.m_); }

  /// Row-major access, for the flattener.
  const G4double* data() const { return m_; }

 private:
  static G4double SafeAcos(G4double x) { return std::fabs(x) <= 1.0 ? std::acos(x) : x > 0 ? 0 : 3.14159265358979323846; }
  G4RotationMatrix& preMultiply(const G4double* r) {
    G4double out[9];
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        out[3 * i + j] = r[3 * i + 0] * m_[0 * 3 + j] + r[3 * i + 1] * m_[1 * 3 + j]
                         + r[3 * i + 2] * m_[2 * 3 + j];
      }
    }
    for (int i = 0; i < 9; ++i) { m_[i] = out[i]; }
    return *this;
  }
  G4double m_[9];
};

inline G4RotationMatrix& G4RotationMatrix::set(const G4ThreeVector& axis, G4double delta) {
  const G4double s = std::sin(delta), c = std::cos(delta), v = 1 - c;
  const G4ThreeVector u = axis.unit();
  const G4double x = u.x(), y = u.y(), z = u.z();
  const G4double r[9] = {v * x * x + c, v * x * y - s * z, v * x * z + s * y, v * y * x + s * z, v * y * y + c, v * y * z - s * x, v * z * x - s * y, v * z * y + s * x, v * z * z + c};
  for (int i = 0; i < 9; ++i) { m_[i] = r[i]; }
  return *this;
}
inline G4RotationMatrix& G4RotationMatrix::set(G4double phi, G4double theta, G4double psi) {
  const G4double sf = std::sin(phi), cf = std::cos(phi), st = std::sin(theta), ct = std::cos(theta), sp = std::sin(psi), cp = std::cos(psi);
  const G4double r[9] = {cp * cf - ct * sf * sp, cp * sf + ct * cf * sp, sp * st, -sp * cf - ct * sf * cp, -sp * sf + ct * cf * cp, cp * st, st * sf, -st * cf, ct};
  for (int i = 0; i < 9; ++i) { m_[i] = r[i]; }
  return *this;
}
inline G4RotationMatrix& G4RotationMatrix::set(const G4ThreeVector& x, const G4ThreeVector& y, const G4ThreeVector& z) {
  constexpr G4double tolerance = 100 * 2.22045e-16;
  const G4ThreeVector u[3] = {x.unit(), y.unit(), z.unit()};
  const G4double f[3] = {std::fabs(u[0].dot(u[1])), std::fabs(u[1].dot(u[2])), std::fabs(u[0].dot(u[2]))};
  static constexpr const char* kPairs[3] = {"X and Y", "Y and Z", "X and Z"};
  for (const int i : {0, 2, 1}) { if (f[i] > tolerance) { std::fprintf(stderr, "HepRotation::set() - col's %s supplied for Rotation are not close to orthogonal\n", kPairs[i]); } }
  // The pair that is nearest to a right angle is kept: its first vector as it is, the second made orthogonal to it, the third their product.
  const int a = f[0] <= f[2] && f[0] <= f[1] ? 0 : f[2] <= f[1] ? 2 : 1, b = (a + 1) % 3, c = (a + 2) % 3;
  G4ThreeVector v[3];
  const G4double ab = u[a].dot(u[b]);
  if (1 - std::fabs(ab) <= tolerance) {
    std::fprintf(stderr, "HepRotation::setCols() - All three cols supplied for a Rotation are parallel --\n    an arbitrary rotation will be returned\n");
    v[a] = u[a].unit();
    v[b] = v[a].cross({0, 0, 1});
    v[b] = v[b].mag2() != 0 ? v[b].unit() : G4ThreeVector(1, 0, 0);
    v[c] = v[a].cross(v[b]);
  } else {
    v[a] = u[a];
    v[b] = (u[b] - ab * u[a]).unit();
    v[c] = v[a].cross(v[b]);
    if (v[c].dot(u[c]) < 0) { std::fprintf(stderr, "HepRotation::set() - the columns supplied form closer to a reflection than a Rotation; one of them is replaced\n"); }
  }
  for (int i = 0; i < 3; ++i) { m_[i] = v[i].x(); m_[3 + i] = v[i].y(); m_[6 + i] = v[i].z(); }
  return *this;
}

inline G4ThreeVector& G4ThreeVector::operator*=(const G4RotationMatrix& m) { return *this = m * (*this); }
inline G4ThreeVector& G4ThreeVector::transform(const G4RotationMatrix& m) { return *this = m * (*this); }
inline G4ThreeVector& G4ThreeVector::rotate(G4double angle, const G4ThreeVector& axis) {
  G4RotationMatrix trans;
  trans.rotate(angle, axis);
  return operator*=(trans);
}
inline G4ThreeVector& G4ThreeVector::rotate(const G4ThreeVector& axis, G4double angle) {
  const G4double r1 = axis.mag();
  if (r1 == 0) { std::fprintf(stderr, "Hep3Vector::rotate() - Attempt to rotate around a zero vector axis!\n"); return *this; }
  const G4double scale = 1.0 / r1, ux = scale * axis.x(), uy = scale * axis.y(), uz = scale * axis.z();
  const G4double cd = std::cos(angle), sd = std::sin(angle), ocd = 1 - cd, ox = ocd * ux, oy = ocd * uy, oz = ocd * uz;
  set(x() * (cd + ox * ux) + y() * (ox * uy - sd * uz) + z() * (ox * uz + sd * uy), y() * (cd + oy * uy) + z() * (oy * uz - sd * ux) + x() * (oy * ux + sd * uz),
      z() * (cd + oz * uz) + x() * (oz * ux - sd * uy) + y() * (oz * uy + sd * ux));
  return *this;
}
template <typename Traits>
std::basic_ostream<char, Traits>& operator<<(std::basic_ostream<char, Traits>& os, const G4RotationMatrix& r) {
  const auto row = [&os](const char* before, G4double a, G4double b, G4double c, const char* after) {
    os << before;
    for (int i = 0; i < 3; ++i) { os.width(11); os.precision(6); os << (i == 0 ? a : i == 1 ? b : c) << (i < 2 ? "   " : after); }
  };
  row("\n   [ ( ", r.xx(), r.xy(), r.xz(), ")\n");
  row("     ( ", r.yx(), r.yy(), r.yz(), ")\n");
  row("     ( ", r.zx(), r.zy(), r.zz(), ") ]\n");
  return os;
}
