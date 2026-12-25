// G4Transform3D and its simple forms: a rotation (or reflection) and then a shift, as HepGeom has them, with the same order of operations (tests/test_small.cu).
//
// Left out: transformations given by points, and scaling, which no placement takes.
#pragma once
#include "g4/G4ThreeVector.hh"

namespace HepGeom {
class Transform3D {
 public:
  Transform3D() : m_{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0} {}
  Transform3D(const G4RotationMatrix& r, const G4ThreeVector& v) : m_{r.xx(), r.xy(), r.xz(), v.x(), r.yx(), r.yy(), r.yz(), v.y(), r.zx(), r.zy(), r.zz(), v.z()} {}

  G4double xx() const { return m_[0]; }
  G4double xy() const { return m_[1]; }
  G4double xz() const { return m_[2]; }
  G4double dx() const { return m_[3]; }
  G4double yx() const { return m_[4]; }
  G4double yy() const { return m_[5]; }
  G4double yz() const { return m_[6]; }
  G4double dy() const { return m_[7]; }
  G4double zx() const { return m_[8]; }
  G4double zy() const { return m_[9]; }
  G4double zz() const { return m_[10]; }
  G4double dz() const { return m_[11]; }
  G4double operator()(G4int i, G4int j) const { return i < 3 ? m_[4 * i + j] : j == 3 ? 1.0 : 0.0; }
  void setIdentity() { *this = Transform3D(); }

  Transform3D operator*(const Transform3D& b) const {
    Transform3D r;
    for (int i = 0; i < 3; ++i) {
      const G4double* const a = m_ + 4 * i;
      for (int j = 0; j < 3; ++j) { r.m_[4 * i + j] = a[0] * b.m_[j] + a[1] * b.m_[4 + j] + a[2] * b.m_[8 + j]; }
      r.m_[4 * i + 3] = a[0] * b.m_[3] + a[1] * b.m_[7] + a[2] * b.m_[11] + a[3];
    }
    return r;
  }
  Transform3D inverse() const {
    G4double a = yy() * zz() - yz() * zy(), b = yx() * zz() - yz() * zx(), c = yx() * zy() - yy() * zx();
    G4double det = xx() * a - xy() * b + xz() * c;
    if (det == 0) { std::fprintf(stderr, "Transform3D::inverse error: zero determinant\n"); return {}; }
    det = 1. / det; a *= det; b *= det; c *= det;
    const G4double d = (xy() * zz() - xz() * zy()) * det, e = (xx() * zz() - xz() * zx()) * det, f = (xx() * zy() - xy() * zx()) * det;
    const G4double g = (xy() * yz() - xz() * yy()) * det, h = (xx() * yz() - xz() * yx()) * det, k = (xx() * yy() - xy() * yx()) * det;
    return {a, -d, g, -a * dx() + d * dy() - g * dz(), -b, e, -h, b * dx() - e * dy() + h * dz(), c, -f, k, -c * dx() + f * dy() - k * dz()};
  }
  /// The identity for a reflection, with CLHEP's words.
  G4RotationMatrix getRotation() const { G4RotationMatrix r; return r.rotateAxes({xx(), yx(), zx()}, {xy(), yy(), zy()}, {xz(), yz(), zz()}); }
  G4ThreeVector getTranslation() const { return {dx(), dy(), dz()}; }
  G4bool operator==(const Transform3D& o) const { for (int i = 0; i < 12; ++i) { if (m_[i] != o.m_[i]) { return false; } } return true; }
  G4bool operator!=(const Transform3D& o) const { return !(*this == o); }
  G4bool isNear(const Transform3D& o, G4double tolerance = 2.2E-14) const { for (int i = 0; i < 12; ++i) { if (!(std::fabs(m_[i] - o.m_[i]) <= tolerance)) { return false; } } return true; }

 protected:
  Transform3D(G4double a, G4double b, G4double c, G4double d, G4double e, G4double f, G4double g, G4double h, G4double i, G4double j, G4double k, G4double l)
      : m_{a, b, c, d, e, f, g, h, i, j, k, l} {}
  G4double m_[12];
};

class Rotate3D : public Transform3D {
 public:
  Rotate3D() = default;
  Rotate3D(const G4RotationMatrix& r) : Transform3D(r, {}) {}
  Rotate3D(G4double a, const G4ThreeVector& axis) {
    const G4double l = axis.mag();
    if (a == 0) { return; }
    if (l == 0) { std::fprintf(stderr, "Rotate3D: zero axis\n"); return; }
    const G4double c = std::cos(a), s = std::sin(a), x = axis.x() / l, y = axis.y() / l, z = axis.z() / l;
    static_cast<Transform3D&>(*this) = Rotate3D(c + (1 - c) * x * x, (1 - c) * x * y - s * z, (1 - c) * x * z + s * y, (1 - c) * y * x + s * z, c + (1 - c) * y * y,
                                                (1 - c) * y * z - s * x, (1 - c) * z * x - s * y, (1 - c) * z * y + s * x, c + (1 - c) * z * z);
  }

 protected:
  Rotate3D(G4double a, G4double b, G4double c, G4double d, G4double e, G4double f, G4double g, G4double h, G4double i) : Transform3D(a, b, c, 0, d, e, f, 0, g, h, i, 0) {}
};
class RotateX3D : public Rotate3D {
 public:
  RotateX3D() = default;
  RotateX3D(G4double a) : Rotate3D(1, 0, 0, 0, std::cos(a), -std::sin(a), 0, std::sin(a), std::cos(a)) {}
};
class RotateY3D : public Rotate3D {
 public:
  RotateY3D() = default;
  RotateY3D(G4double a) : Rotate3D(std::cos(a), 0, std::sin(a), 0, 1, 0, -std::sin(a), 0, std::cos(a)) {}
};
class RotateZ3D : public Rotate3D {
 public:
  RotateZ3D() = default;
  RotateZ3D(G4double a) : Rotate3D(std::cos(a), -std::sin(a), 0, std::sin(a), std::cos(a), 0, 0, 0, 1) {}
};

class Translate3D : public Transform3D {
 public:
  Translate3D() = default;
  Translate3D(const G4ThreeVector& v) : Transform3D({}, v) {}
  Translate3D(G4double x, G4double y, G4double z) : Transform3D({}, {x, y, z}) {}
};
class TranslateX3D : public Translate3D { public: TranslateX3D(G4double x = 0) : Translate3D(x, 0, 0) {} };
class TranslateY3D : public Translate3D { public: TranslateY3D(G4double y = 0) : Translate3D(0, y, 0) {} };
class TranslateZ3D : public Translate3D { public: TranslateZ3D(G4double z = 0) : Translate3D(0, 0, z) {} };

class Reflect3D : public Transform3D {
 public:
  Reflect3D() = default;

 protected:
  using Transform3D::Transform3D;
};
class ReflectX3D : public Reflect3D { public: ReflectX3D(G4double x = 0) : Reflect3D(-1, 0, 0, x + x, 0, 1, 0, 0, 0, 0, 1, 0) {} };
class ReflectY3D : public Reflect3D { public: ReflectY3D(G4double y = 0) : Reflect3D(1, 0, 0, 0, 0, -1, 0, y + y, 0, 0, 1, 0) {} };
class ReflectZ3D : public Reflect3D { public: ReflectZ3D(G4double z = 0) : Reflect3D(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, z + z) {} };
}  // namespace HepGeom

using G4Transform3D = HepGeom::Transform3D;
using G4Rotate3D = HepGeom::Rotate3D;
using G4RotateX3D = HepGeom::RotateX3D;
using G4RotateY3D = HepGeom::RotateY3D;
using G4RotateZ3D = HepGeom::RotateZ3D;
using G4Translate3D = HepGeom::Translate3D;
using G4TranslateX3D = HepGeom::TranslateX3D;
using G4TranslateY3D = HepGeom::TranslateY3D;
using G4TranslateZ3D = HepGeom::TranslateZ3D;
using G4Reflect3D = HepGeom::Reflect3D;
using G4ReflectX3D = HepGeom::ReflectX3D;
using G4ReflectY3D = HepGeom::ReflectY3D;
using G4ReflectZ3D = HepGeom::ReflectZ3D;
