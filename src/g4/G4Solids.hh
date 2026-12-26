// Every concrete solid, with Geant4's constructor signatures.
//
// Include this, or one of the per-solid forwarding headers (G4Box.hh, G4Tubs.hh, ...) that
// exist so that `#include "G4Box.hh"` works the way it does in Geant4.
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "g4/G4Exception.hh"
#include "g4/geomdefs.hh"
#include "g4/G4Material.hh"   // G4VoxelGrid translates its cells through G4Material::device_index
#include "g4/G4VSolid.hh"

// ---------------------------------------------------------------- flat-faced

class G4Box : public G4VSolid {
 public:
  G4Box(const G4String& name, G4double pX, G4double pY, G4double pZ)
      : G4VSolid(name), dx_(pX), dy_(pY), dz_(pZ) {}
  G4String Refusal() const override { return AsGeant4(dx_ >= kThin && dy_ >= kThin && dz_ >= kThin, "a half length of zero or less"); }
  G4int Build(g4gpu::g4::SolidPool& pool) const override {
    EndIfRefused();
    return pool.add_solid(make(g4gpu::geom::SolidType::kBox, {dx_, dy_, dz_}));
  }
  G4double Extent() const override { return std::sqrt(dx_ * dx_ + dy_ * dy_ + dz_ * dz_); }

  void Limits(P3& lo, P3& hi) const override { lo = {-dx_, -dy_, -dz_}; hi = {dx_, dy_, dz_}; }

  G4String GetEntityType() const override { return "G4Box"; }
  G4double GetXHalfLength() const { return dx_; }
  void SetXHalfLength(G4double v) { dx_ = v; Changed(); }
  G4double GetYHalfLength() const { return dy_; }
  void SetYHalfLength(G4double v) { dy_ = v; Changed(); }
  G4double GetZHalfLength() const { return dz_; }
  void SetZHalfLength(G4double v) { dz_ = v; Changed(); }

 private:
  G4double dx_, dy_, dz_;
};

class G4Trd : public G4VSolid {
 public:
  G4Trd(const G4String& name, G4double dx1, G4double dx2, G4double dy1, G4double dy2,
        G4double dz)
      : G4VSolid(name), dx1_(dx1), dx2_(dx2), dy1_(dy1), dy2_(dy2), dz_(dz) {}
  G4String Refusal() const override { return AsGeant4(dx1_ >= 0 && dx2_ >= 0 && dy1_ >= 0 && dy2_ >= 0 && dz_ >= kThin && std::max(dx1_, dx2_) >= kThin && std::max(dy1_, dy2_) >= kThin, "a half length below zero, or zero in z or at both ends"); }
  G4int Build(g4gpu::g4::SolidPool& pool) const override {
    EndIfRefused();
    return pool.add_solid(make(g4gpu::geom::SolidType::kTrd, {dx1_, dx2_, dy1_, dy2_, dz_}));
  }
  G4double Extent() const override {
    const G4double r = std::max(std::max(dx1_, dx2_), std::max(dy1_, dy2_));
    return std::sqrt(2 * r * r + dz_ * dz_);
  }

  void Limits(P3& lo, P3& hi) const override {
    const G4double x = std::max(dx1_, dx2_), y = std::max(dy1_, dy2_);
    lo = {-x, -y, -dz_};
    hi = {x, y, dz_};
  }
  G4bool CalculateExtent(int axis, const Bounds& l, const Move& f, G4double& low, G4double& high) const override {
    P3 lo, hi;
    Limits(lo, hi);
    return g4gpu::g4::extent::prism(axis, l, f, low, high, lo, hi, {{-dx1_, -dy1_, -dz_}, {dx1_, -dy1_, -dz_}, {dx1_, dy1_, -dz_}, {-dx1_, dy1_, -dz_}},
                                    {{-dx2_, -dy2_, dz_}, {dx2_, -dy2_, dz_}, {dx2_, dy2_, dz_}, {-dx2_, dy2_, dz_}});
  }

  G4String GetEntityType() const override { return "G4Trd"; }
  G4double GetXHalfLength1() const { return dx1_; }
  void SetXHalfLength1(G4double v) { dx1_ = v; Changed(); }
  G4double GetXHalfLength2() const { return dx2_; }
  void SetXHalfLength2(G4double v) { dx2_ = v; Changed(); }
  G4double GetYHalfLength1() const { return dy1_; }
  void SetYHalfLength1(G4double v) { dy1_ = v; Changed(); }
  G4double GetYHalfLength2() const { return dy2_; }
  void SetYHalfLength2(G4double v) { dy2_ = v; Changed(); }
  G4double GetZHalfLength() const { return dz_; }
  void SetZHalfLength(G4double v) { dz_ = v; Changed(); }
  void SetAllParameters(G4double dx1, G4double dx2, G4double dy1, G4double dy2, G4double dz) { dx1_ = dx1; dx2_ = dx2; dy1_ = dy1; dy2_ = dy2; dz_ = dz; Changed(); }

 private:
  G4double dx1_, dx2_, dy1_, dy2_, dz_;
};

class G4Para : public G4VSolid {
 public:
  G4Para(const G4String& name, G4double dx, G4double dy, G4double dz, G4double alpha,
         G4double theta, G4double phi)
      : G4VSolid(name), dx_(dx), dy_(dy), dz_(dz), alpha_(alpha), theta_(theta), phi_(phi) {}
  G4String Refusal() const override { return AsGeant4(dx_ >= kThin && dy_ >= kThin && dz_ >= kThin, "a half length of zero or less"); }
  G4int Build(g4gpu::g4::SolidPool& pool) const override {
    EndIfRefused();
    return pool.add_solid(make(g4gpu::geom::SolidType::kPara,
                               {dx_, dy_, dz_, std::tan(alpha_),
                                std::tan(theta_) * std::cos(phi_),
                                std::tan(theta_) * std::sin(phi_)}));
  }
  G4double Extent() const override {
    return (dx_ + dy_ + dz_) * (1.0 + std::fabs(std::tan(theta_)) + std::fabs(std::tan(alpha_)));
  }

  void Limits(P3& lo, P3& hi) const override {
    const G4double x0 = dz_ * (std::tan(theta_) * std::cos(phi_)), x1 = dy_ * std::tan(alpha_), y0 = dz_ * (std::tan(theta_) * std::sin(phi_));
    lo = {std::min(std::min(std::min(-x0 - x1 - dx_, -x0 + x1 - dx_), x0 - x1 - dx_), x0 + x1 - dx_), std::min(-y0 - dy_, y0 - dy_), -dz_};
    hi = {std::max(std::max(std::max(-x0 - x1 + dx_, -x0 + x1 + dx_), x0 - x1 + dx_), x0 + x1 + dx_), std::max(-y0 + dy_, y0 + dy_), dz_};
  }
  G4bool CalculateExtent(int axis, const Bounds& l, const Move& f, G4double& low, G4double& high) const override {
    const G4double x0 = dz_ * (std::tan(theta_) * std::cos(phi_)), x1 = dy_ * std::tan(alpha_), y0 = dz_ * (std::tan(theta_) * std::sin(phi_));
    P3 lo, hi;
    Limits(lo, hi);
    return g4gpu::g4::extent::prism(
        axis, l, f, low, high, lo, hi,
        {{-x0 - x1 - dx_, -y0 - dy_, -dz_}, {-x0 - x1 + dx_, -y0 - dy_, -dz_}, {-x0 + x1 + dx_, -y0 + dy_, -dz_}, {-x0 + x1 - dx_, -y0 + dy_, -dz_}},
        {{+x0 - x1 - dx_, y0 - dy_, dz_}, {+x0 - x1 + dx_, y0 - dy_, dz_}, {+x0 + x1 + dx_, y0 + dy_, dz_}, {+x0 + x1 - dx_, y0 + dy_, dz_}});
  }

  G4String GetEntityType() const override { return "G4Para"; }
  G4double GetXHalfLength() const { return dx_; }
  void SetXHalfLength(G4double v) { dx_ = v; Changed(); }
  G4double GetYHalfLength() const { return dy_; }
  void SetYHalfLength(G4double v) { dy_ = v; Changed(); }
  G4double GetZHalfLength() const { return dz_; }
  void SetZHalfLength(G4double v) { dz_ = v; Changed(); }
  G4double GetAlpha() const { return alpha_; }
  void SetAlpha(G4double v) { alpha_ = v; Changed(); }
  G4double GetTanAlpha() const { return std::tan(alpha_); }
  G4double GetTheta() const { return theta_; }
  G4double GetPhi() const { return phi_; }
  void SetThetaAndPhi(G4double theta, G4double phi) { theta_ = theta; phi_ = phi; Changed(); }
  void SetAllParameters(G4double dx, G4double dy, G4double dz, G4double alpha, G4double theta, G4double phi) { dx_ = dx; dy_ = dy; dz_ = dz; alpha_ = alpha; SetThetaAndPhi(theta, phi); }

 private:
  G4double dx_, dy_, dz_, alpha_, theta_, phi_;
};

/// A general trapezoid. Its six faces are computed from the eight corners at construction and
/// stored as planes, which is what the device engine consumes.
///
/// Geant4 requires the side faces to be planar and raises a fatal exception when they are not;
/// the same condition is checked here (a non-planar G4Trap is a specification error, not a
/// shape), but it is reported rather than fatal, and the planes are fitted through three
/// corners regardless so that the caller sees something sensible.
class G4Trap : public G4VSolid {
 public:
  G4Trap(const G4String& name, G4double dz, G4double theta, G4double phi, G4double dy1,
         G4double dx1, G4double dx2, G4double alp1, G4double dy2, G4double dx3, G4double dx4,
         G4double alp2)
      : G4VSolid(name), dz_(dz), theta_(theta), phi_(phi), dy1_(dy1), dx1_(dx1), dx2_(dx2),
        alp1_(alp1), dy2_(dy2), dx3_(dx3), dx4_(dx4), alp2_(alp2) { CheckSides(); }

  /// Geant4 takes a side face for a plane if no corner is further off it than this (G4Trap::MakePlane: 1000 * kCarTolerance).
  static constexpr G4double kPlanar = 1e-6 * mm;
  /// How far the corners of a side face are off the plane through their centre, with the sign of the furthest: G4Trap::MakePlanes and MakePlane.
  /// @param p     the constructor's eleven numbers in its order
  /// @param side  -Y, +Y, -X, +X
  static G4double SideOffPlane(const G4double (&p)[11], int side) {
    const G4double tx = p[0] * std::tan(p[1]) * std::cos(p[2]), ty = p[0] * std::tan(p[1]) * std::sin(p[2]);
    const G4double s1 = p[3] * std::tan(p[6]), s2 = p[7] * std::tan(p[10]);
    const G4ThreeVector pt[8] = {{-tx - s1 - p[4], -ty - p[3], -p[0]}, {-tx - s1 + p[4], -ty - p[3], -p[0]}, {-tx + s1 - p[5], -ty + p[3], -p[0]},
                                 {-tx + s1 + p[5], -ty + p[3], -p[0]}, {tx - s2 - p[8], ty - p[7], p[0]},    {tx - s2 + p[8], ty - p[7], p[0]},
                                 {tx + s2 - p[9], ty + p[7], p[0]},    {tx + s2 + p[9], ty + p[7], p[0]}};
    constexpr int kFace[4][4] = {{0, 4, 5, 1}, {2, 3, 7, 6}, {0, 2, 6, 4}, {1, 5, 7, 3}};
    const auto corner = [&](int k) { return pt[kFace[side][k]]; };
    const G4ThreeVector n = (corner(3) - corner(1)).cross(corner(2) - corner(0)).unit();
    const G4double d = -n.dot((corner(0) + corner(1) + corner(2) + corner(3)) * 0.25);
    G4double off = 0;
    for (int k = 0; k < 4; ++k) {
      const G4double dist = n.dot(corner(k)) + d;
      if (std::fabs(dist) > std::fabs(off)) { off = dist; }
    }
    return off;
  }

  /// The simple constructor: a right trapezoid, no tilts.
  G4Trap(const G4String& name, G4double dz, G4double dy1, G4double dx1, G4double dx2,
         G4double dy2, G4double dx3, G4double dx4)
      : G4Trap(name, dz, 0, 0, dy1, dx1, dx2, 0, dy2, dx3, dx4, 0) {}

  G4String Refusal() const override { return AsGeant4(dz_ > 0 && dy1_ > 0 && dx1_ > 0 && dx2_ > 0 && dy2_ > 0 && dx3_ > 0 && dx4_ > 0, "a half length of zero or less"); }
  G4int Build(g4gpu::g4::SolidPool& pool) const override {
    EndIfRefused();
    G4double planes[24];
    Planes(planes);
    g4gpu::g4::Sol s = make(g4gpu::geom::SolidType::kTrap, {});
    s.a = pool.add_aux(planes, 24);
    s.b = 6;
    return pool.add_solid(s);
  }
  G4double Extent() const override {
    const G4double r = std::max(std::max(dx1_, dx2_), std::max(dx3_, dx4_));
    const G4double q = std::max(dy1_, dy2_);
    return std::sqrt(r * r + q * q + dz_ * dz_)
           + dz_ * std::fabs(std::tan(theta_));
  }

  /// The six face planes, as (nx, ny, nz, d) with the interior at n.x <= d.
  void Planes(G4double* out) const {
    const G4double tthx = std::tan(theta_) * std::cos(phi_);
    const G4double tthy = std::tan(theta_) * std::sin(phi_);
    const G4double ta1 = std::tan(alp1_), ta2 = std::tan(alp2_);
    G4ThreeVector c[8];
    for (int iz = 0; iz < 2; ++iz) {
      const G4double z = iz ? dz_ : -dz_;
      const G4double dy = iz ? dy2_ : dy1_;
      const G4double ta = iz ? ta2 : ta1;
      const G4double xm = iz ? dx3_ : dx1_;
      const G4double xp = iz ? dx4_ : dx2_;
      for (int iy = 0; iy < 2; ++iy) {
        const G4double y = iy ? dy : -dy;
        const G4double hx = iy ? xp : xm;
        for (int ix = 0; ix < 2; ++ix) {
          c[iz + 2 * iy + 4 * ix] =
              G4ThreeVector((ix ? hx : -hx) + ta * y + tthx * z, y + tthy * z, z);
        }
      }
    }
    const int faces[6][3] = {{0, 2, 6}, {1, 5, 7}, {0, 4, 5}, {2, 3, 7}, {0, 1, 3}, {4, 6, 7}};
    for (int f = 0; f < 6; ++f) {
      const G4ThreeVector& a = c[faces[f][0]];
      const G4ThreeVector& b = c[faces[f][1]];
      const G4ThreeVector& d = c[faces[f][2]];
      G4ThreeVector n = (b - a).cross(d - a).unit();
      G4double off = n.dot(a);
      if (-off > 0) { n = -n; off = -off; }  // centre must satisfy n.x <= d
      out[4 * f + 0] = n.x();
      out[4 * f + 1] = n.y();
      out[4 * f + 2] = n.z();
      out[4 * f + 3] = off;
    }
  }

  void Limits(P3& lo, P3& hi) const override {
    P3 c[8];
    Corners(c);
    lo = {kInfinity, kInfinity, -dz_};
    hi = {-kInfinity, -kInfinity, dz_};
    for (const P3& p : c) {
      lo.x = std::min(lo.x, p.x);
      hi.x = std::max(hi.x, p.x);
      lo.y = std::min(lo.y, p.y);
      hi.y = std::max(hi.y, p.y);
    }
  }
  G4bool CalculateExtent(int axis, const Bounds& l, const Move& f, G4double& low, G4double& high) const override {
    P3 lo, hi, c[8];
    Limits(lo, hi);
    Corners(c);
    return g4gpu::g4::extent::prism(axis, l, f, low, high, lo, hi, {c[0], c[1], c[3], c[2]}, {c[4], c[5], c[7], c[6]});
  }

  G4String GetEntityType() const override { return "G4Trap"; }
  G4double GetZHalfLength() const { return dz_; }
  G4double GetYHalfLength1() const { return dy1_; }
  G4double GetXHalfLength1() const { return dx1_; }
  G4double GetXHalfLength2() const { return dx2_; }
  G4double GetYHalfLength2() const { return dy2_; }
  G4double GetXHalfLength3() const { return dx3_; }
  G4double GetXHalfLength4() const { return dx4_; }
  G4double GetTheta() const { return theta_; }
  G4double GetPhi() const { return phi_; }
  G4double GetAlpha1() const { return alp1_; }
  G4double GetAlpha2() const { return alp2_; }
  void SetAllParameters(G4double dz, G4double theta, G4double phi, G4double dy1, G4double dx1, G4double dx2, G4double alp1, G4double dy2, G4double dx3, G4double dx4, G4double alp2) {
    dz_ = dz; theta_ = theta; phi_ = phi; dy1_ = dy1; dx1_ = dx1; dx2_ = dx2; alp1_ = alp1; dy2_ = dy2; dx3_ = dx3; dx4_ = dx4; alp2_ = alp2; CheckSides(); Changed();
  }

 private:
  /// G4Trap::GetVertices: where the planes of the sides cross, which is not to the last bit where the constructor put the corners.
  void Corners(P3 (&out)[8]) const {
    const G4double tx = dz_ * (std::tan(theta_) * std::cos(phi_)), ty = dz_ * (std::tan(theta_) * std::sin(phi_));
    const G4double s1 = dy1_ * std::tan(alp1_), s2 = dy2_ * std::tan(alp2_);
    const G4ThreeVector pt[8] = {{-tx - s1 - dx1_, -ty - dy1_, -dz_}, {-tx - s1 + dx1_, -ty - dy1_, -dz_}, {-tx + s1 - dx2_, -ty + dy1_, -dz_},
                                 {-tx + s1 + dx2_, -ty + dy1_, -dz_}, {tx - s2 - dx3_, ty - dy2_, dz_},    {tx - s2 + dx3_, ty - dy2_, dz_},
                                 {tx + s2 - dx4_, ty + dy2_, dz_},    {tx + s2 + dx4_, ty + dy2_, dz_}};
    constexpr int kFace[4][4] = {{0, 4, 5, 1}, {2, 3, 7, 6}, {0, 2, 6, 4}, {1, 5, 7, 3}};
    G4double q[4][4];
    for (int i = 0; i < 4; ++i) {  // MakePlane
      const G4ThreeVector &p1 = pt[kFace[i][0]], &p2 = pt[kFace[i][1]], &p3 = pt[kFace[i][2]], &p4 = pt[kFace[i][3]];
      const G4ThreeVector n = (p4 - p2).cross(p3 - p1).unit();
      const auto rounded = [](G4double a) { return std::fabs(a) < DBL_EPSILON ? 0 : a; };
      const G4ThreeVector m = G4ThreeVector(rounded(n.x()), rounded(n.y()), rounded(n.z())).unit();
      q[i][0] = m.x();
      q[i][1] = m.y();
      q[i][2] = m.z();
      q[i][3] = -m.dot((p1 + p2 + p3 + p4) * 0.25);
    }
    const auto zero = [](G4double a) { return std::fabs(a) < DBL_EPSILON; };
    if (q[0][1] == -1 && q[1][1] == 1 && zero(q[0][0]) && zero(q[0][2]) && zero(q[1][0]) && zero(q[1][2])) {  // SetCachedValues
      if (zero(q[2][0] + q[3][0]) && zero(q[2][2] - q[3][2]) && q[2][1] == 0 && q[3][1] == 0) { q[2][0] = -q[3][0]; q[2][2] = q[3][2]; }
      if (zero(q[2][0] + q[3][0]) && zero(q[2][1] - q[3][1]) && q[2][2] == 0 && q[3][2] == 0) { q[2][0] = -q[3][0]; q[2][1] = q[3][1]; }
    }
    for (int i = 0; i < 8; ++i) {
      const G4double* const y = q[(i & 2) ? 1 : 0];
      const G4double* const x = q[(i & 1) ? 3 : 2];
      out[i].z = i < 4 ? -dz_ : dz_;
      out[i].y = -(y[2] * out[i].z + y[3]) / y[1];
      out[i].x = -(x[1] * out[i].y + x[2] * out[i].z + x[3]) / x[0];
    }
  }

  /// The transport has six planes, each through three corners: with a side that is none the volume would be another one than the program describes (V1211).
  void CheckSides() const {
    static const char* const kSide[4] = {"~-Y", "~+Y", "~-X", "~+X"};
    const G4double p[11] = {dz_, theta_, phi_, dy1_, dx1_, dx2_, alp1_, dy2_, dx3_, dx4_, alp2_};
    for (int side = 0; side < 4; ++side) {
      const G4double off = SideOffPlane(p, side);
      if (std::fabs(off) <= kPlanar) { continue; }
      G4ExceptionDescription what;
      what << "Side face " << kSide[side] << " is not planar for solid: " << GetName() << "\nDiscrepancy: " << off / mm << " mm\n";
      G4Exception("G4Trap::MakePlanes()", "GeomSolids0002", FatalException, what);
    }
  }

  G4double dz_, theta_, phi_, dy1_, dx1_, dx2_, alp1_, dy2_, dx3_, dx4_, alp2_;
};

class G4Tet : public G4VSolid {
 public:
  G4Tet(const G4String& name, const G4ThreeVector& p0, const G4ThreeVector& p1,
        const G4ThreeVector& p2, const G4ThreeVector& p3)
      : G4VSolid(name), p0_(p0), p1_(p1), p2_(p2), p3_(p3) {}
  G4String Refusal() const override { return AsGeant4(!Flat(), "four corners in one plane"); }
  G4int Build(g4gpu::g4::SolidPool& pool) const override {
    EndIfRefused();
    const G4ThreeVector tri[4][3] = {{p0_, p1_, p2_}, {p0_, p1_, p3_}, {p0_, p2_, p3_},
                                     {p1_, p2_, p3_}};
    const G4ThreeVector opp[4] = {p3_, p2_, p1_, p0_};
    G4double planes[16];
    for (int f = 0; f < 4; ++f) {
      G4ThreeVector n = (tri[f][1] - tri[f][0]).cross(tri[f][2] - tri[f][0]).unit();
      G4double off = n.dot(tri[f][0]);
      if (n.dot(opp[f]) - off > 0) { n = -n; off = -off; }
      planes[4 * f + 0] = n.x();
      planes[4 * f + 1] = n.y();
      planes[4 * f + 2] = n.z();
      planes[4 * f + 3] = off;
    }
    g4gpu::g4::Sol s = make(g4gpu::geom::SolidType::kTet, {});
    s.a = pool.add_aux(planes, 16);
    s.b = 4;
    return pool.add_solid(s);
  }
  G4double Extent() const override {
    return std::max(std::max(p0_.mag(), p1_.mag()), std::max(p2_.mag(), p3_.mag()));
  }

  void Limits(P3& lo, P3& hi) const override {
    const auto of = [&](int k, bool most) {
      const G4double a = p0_[k], b = p1_[k], c = p2_[k], d = p3_[k];
      return most ? std::max(std::max(std::max(a, b), c), d) : std::min(std::min(std::min(a, b), c), d);
    };
    lo = {of(0, false), of(1, false), of(2, false)};
    hi = {of(0, true), of(1, true), of(2, true)};
  }

  G4String GetEntityType() const override { return "G4Tet"; }

 private:
  /// G4Tet::CheckDegeneracy: is it thinner than 4e-9 mm over its largest face?
  G4bool Flat() const {
    const G4ThreeVector a = p1_ - p0_, b = p2_ - p0_, c = p3_ - p0_;
    const G4double volume = a.cross(b).dot(c), face = std::max(std::max(a.cross(b).mag2(), b.cross(c).mag2()), std::max(c.cross(a).mag2(), (p2_ - p1_).cross(p3_ - p1_).mag2()));
    return !(volume * volume > face * 4 * kThin * kThin);
  }
  G4ThreeVector p0_, p1_, p2_, p3_;
};

// ---------------------------------------------------------------- curved

class G4Tubs : public G4VSolid {
 public:
  G4Tubs(const G4String& name, G4double rmin, G4double rmax, G4double dz, G4double sphi,
         G4double dphi)
      : G4VSolid(name), rmin_(rmin), rmax_(rmax), dz_(dz), sphi_(sphi), dphi_(dphi) {}
  G4String Refusal() const override {
    if (!(dz_ > 0)) { return AsGeant4(false, "a half length in z of zero or less"); }
    if (!(rmin_ >= 0 && rmin_ < rmax_)) { return AsGeant4(false, "an inner radius below zero or not below the outer one"); }
    if (!(dphi_ > 0)) { return AsGeant4(false, "a delta phi of zero or less"); }
    return {};
  }
  G4int Build(g4gpu::g4::SolidPool& pool) const override {
    EndIfRefused();
    return pool.add_solid(
        make(g4gpu::geom::SolidType::kTubs, {rmin_, rmax_, dz_, sphi_, dphi_}));
  }
  G4double Extent() const override { return std::sqrt(rmax_ * rmax_ + dz_ * dz_); }

  void Limits(P3& lo, P3& hi) const override { g4gpu::g4::extent::cone_box(rmin_, rmax_, rmin_, rmax_, dz_, PhiOf(sphi_, dphi_), lo, hi); }
  G4bool CalculateExtent(int axis, const Bounds& l, const Move& f, G4double& low, G4double& high) const override {
    return g4gpu::g4::extent::cone(axis, l, f, low, high, rmin_, rmax_, rmin_, rmax_, dz_, PhiOf(sphi_, dphi_));
  }

  G4String GetEntityType() const override { return "G4Tubs"; }
  G4double GetInnerRadius() const { return rmin_; }
  void SetInnerRadius(G4double v) { rmin_ = v; Changed(); }
  G4double GetOuterRadius() const { return rmax_; }
  void SetOuterRadius(G4double v) { rmax_ = v; Changed(); }
  G4double GetZHalfLength() const { return dz_; }
  void SetZHalfLength(G4double v) { dz_ = v; Changed(); }
  G4double GetStartPhiAngle() const { return StartPhi(sphi_, dphi_); }
  G4double GetDeltaPhiAngle() const { return DeltaPhi(dphi_); }
  void SetStartPhiAngle(G4double v, G4bool = true) { sphi_ = v; Changed(); }
  void SetDeltaPhiAngle(G4double v) { sphi_ = GetStartPhiAngle(); dphi_ = v; Changed(); }

 private:
  G4double rmin_, rmax_, dz_, sphi_, dphi_;
};

class G4Cons : public G4VSolid {
 public:
  G4Cons(const G4String& name, G4double rmin1, G4double rmax1, G4double rmin2, G4double rmax2,
         G4double dz, G4double sphi, G4double dphi)
      : G4VSolid(name), rmin1_(rmin1), rmax1_(rmax1), rmin2_(rmin2), rmax2_(rmax2), dz_(dz),
        sphi_(sphi), dphi_(dphi) {}
  G4String Refusal() const override {
    if (!(dz_ >= 0)) { return AsGeant4(false, "a half length in z below zero"); }
    if ((rmin1_ >= rmax1_ || rmin2_ >= rmax2_ || rmin1_ < 0) && rmin2_ < 0) { return AsGeant4(false, "an inner radius below zero"); }
    if (!(dphi_ > 0)) { return AsGeant4(false, "a delta phi of zero or less"); }
    return {};
  }
  G4int Build(g4gpu::g4::SolidPool& pool) const override {
    EndIfRefused();
    // The B1-validated closed form covers exactly the solid cone with a full phi sweep; use it
    // where it applies, both because it is the faster path and because it is the one the dose
    // comparison exercises.
    const G4bool simple = (rmin1_ == 0 && rmin2_ == 0
                           && dphi_ >= 2 * 3.14159265358979323846 - 1e-12 && sphi_ == 0);
    if (simple) {
      return pool.add_solid(make(g4gpu::geom::SolidType::kCons, {rmax1_, rmax2_, dz_}));
    }
    return pool.add_solid(make(g4gpu::geom::SolidType::kConeSection,
                               {rmin1_, rmax1_, rmin2_, rmax2_, dz_, sphi_, dphi_}));
  }
  G4double Extent() const override {
    const G4double r = std::max(rmax1_, rmax2_);
    return std::sqrt(r * r + dz_ * dz_);
  }

  void Limits(P3& lo, P3& hi) const override { g4gpu::g4::extent::cone_box(Open(rmin1_, rmin2_), rmax1_, Open(rmin2_, rmin1_), rmax2_, dz_, PhiOf(sphi_, dphi_), lo, hi); }
  G4bool CalculateExtent(int axis, const Bounds& l, const Move& f, G4double& low, G4double& high) const override {
    return g4gpu::g4::extent::cone(axis, l, f, low, high, Open(rmin1_, rmin2_), rmax1_, Open(rmin2_, rmin1_), rmax2_, dz_, PhiOf(sphi_, dphi_));
  }

  G4String GetEntityType() const override { return "G4Cons"; }
  G4double GetInnerRadiusMinusZ() const { return rmin1_; }
  void SetInnerRadiusMinusZ(G4double v) { rmin1_ = v; Changed(); }
  G4double GetOuterRadiusMinusZ() const { return rmax1_; }
  void SetOuterRadiusMinusZ(G4double v) { rmax1_ = v; Changed(); }
  G4double GetInnerRadiusPlusZ() const { return rmin2_; }
  void SetInnerRadiusPlusZ(G4double v) { rmin2_ = v; Changed(); }
  G4double GetOuterRadiusPlusZ() const { return rmax2_; }
  void SetOuterRadiusPlusZ(G4double v) { rmax2_ = v; Changed(); }
  G4double GetZHalfLength() const { return dz_; }
  void SetZHalfLength(G4double v) { dz_ = v; Changed(); }
  G4double GetStartPhiAngle() const { return StartPhi(sphi_, dphi_); }
  G4double GetDeltaPhiAngle() const { return DeltaPhi(dphi_); }
  void SetStartPhiAngle(G4double v, G4bool = true) { sphi_ = v; Changed(); }
  void SetDeltaPhiAngle(G4double v) { sphi_ = GetStartPhiAngle(); dphi_ = v; Changed(); }

 private:
  /// A hole that closes at one end is left open there by this much (G4Cons::G4Cons).
  static G4double Open(G4double r, G4double other) { return r == 0 && other > 0 ? 1e3 * g4gpu::g4::extent::kCarTol : r; }
  G4double rmin1_, rmax1_, rmin2_, rmax2_, dz_, sphi_, dphi_;
};

class G4Orb : public G4VSolid {
 public:
  G4Orb(const G4String& name, G4double r) : G4VSolid(name), r_(r) {}
  G4String Refusal() const override { return AsGeant4(r_ >= 5 * kThin, "a radius of zero or less"); }
  G4int Build(g4gpu::g4::SolidPool& pool) const override {
    EndIfRefused();
    return pool.add_solid(make(g4gpu::geom::SolidType::kOrb, {r_}));
  }
  G4double Extent() const override { return r_; }

  void Limits(P3& lo, P3& hi) const override { lo = {-r_, -r_, -r_}; hi = {r_, r_, r_}; }
  G4bool CalculateExtent(int axis, const Bounds& l, const Move& f, G4double& low, G4double& high) const override { return g4gpu::g4::extent::orb(axis, l, f, low, high, r_); }

  G4String GetEntityType() const override { return "G4Orb"; }
  G4double GetRadius() const { return r_; }
  void SetRadius(G4double v) { r_ = v; Changed(); }

 private:
  G4double r_;
};

namespace g4gpu::g4 {
/// Whether the flat face of a half sphere is met by every ray, or as Geant4 has it, all versions up to 11.5.0: a G4Sphere with a theta edge at exactly 90 degrees lets 35% of
/// the rays through it (docs/RISK.md V1274). Read once from the environment; a test sets it.
enum class HalfSpheres : int { kRepaired, k11_1_1 };
inline HalfSpheres& half_spheres_choice() {
  static HalfSpheres choice = [] {
    const char* v = std::getenv("G4GPU_HALF_SPHERES");
    if (v == nullptr || *v == 0 || std::strcmp(v, "repaired") == 0) { return HalfSpheres::kRepaired; }
    if (std::strcmp(v, "11.1.1") == 0) { return HalfSpheres::k11_1_1; }
    std::printf("FATAL: G4GPU_HALF_SPHERES=%s: it is 11.1.1 or repaired (docs/RISK.md V1274)\n", v);
    std::exit(2);
  }();
  return choice;
}
}  // namespace g4gpu::g4

class G4Sphere : public G4VSolid {
 public:
  G4Sphere(const G4String& name, G4double rmin, G4double rmax, G4double sphi, G4double dphi,
           G4double stheta, G4double dtheta)
      : G4VSolid(name), rmin_(rmin), rmax_(rmax), sphi_(sphi), dphi_(dphi), stheta_(stheta),
        dtheta_(UpTo180(stheta, dtheta)) {}
  G4String Refusal() const override {
    if (!(rmin_ >= 0 && rmin_ < rmax_ && rmax_ >= 0.55 * kThin)) { return AsGeant4(false, "an inner radius below zero or not below the outer one"); }
    if (!(stheta_ >= 0 && stheta_ <= kTurn / 2)) { return AsGeant4(false, "a start theta outside 0 to 180 degrees"); }
    if (!(dtheta_ > 0)) { return AsGeant4(false, "a delta theta of zero or less"); }
    if (!(dphi_ > 0)) { return AsGeant4(false, "a delta phi of zero or less"); }
    return {};
  }
  G4int Build(g4gpu::g4::SolidPool& pool) const override {
    EndIfRefused();
    return pool.add_solid(make(g4gpu::geom::SolidType::kSphere,
                               {rmin_, rmax_, sphi_, dphi_, stheta_, dtheta_,
                                g4gpu::g4::half_spheres_choice() == g4gpu::g4::HalfSpheres::k11_1_1 ? 1.0 : 0.0}));
  }
  G4double Extent() const override { return rmax_; }

  void Limits(P3& lo, P3& hi) const override {
    constexpr G4double kHalfTurn = kTurn / 2;
    const G4double dtheta = stheta_ + dtheta_ >= kHalfTurn ? kHalfTurn - stheta_ : dtheta_;
    const auto phi = PhiOf(sphi_, dphi_);
    lo = {-rmax_, -rmax_, -rmax_};
    hi = {rmax_, rmax_, rmax_};
    if (dtheta >= kHalfTurn && phi.delta >= kTurn) { return; }
    const G4double etheta = stheta_ + dtheta, s0 = std::sin(stheta_), c0 = std::cos(stheta_), s1 = std::sin(etheta), c1 = std::cos(etheta);
    G4double rho = rmax_;
    if (stheta_ > kHalfTurn / 2) { rho = rmax_ * s0; }
    if (etheta < kHalfTurn / 2) { rho = rmax_ * s1; }
    g4gpu::g4::extent::P2 a, b;
    g4gpu::g4::extent::disk_extent(rmin_ * std::min(s0, s1), rho, phi.sin_start, phi.cos_start, phi.sin_end, phi.cos_end, a, b);
    lo = {a.x, a.y, std::min(rmin_ * c1, rmax_ * c1)};
    hi = {b.x, b.y, std::max(rmin_ * c0, rmax_ * c0)};
  }

  G4String GetEntityType() const override { return "G4Sphere"; }
  G4double GetInnerRadius() const { return rmin_; }
  void SetInnerRadius(G4double v) { rmin_ = v; Changed(); }
  G4double GetOuterRadius() const { return rmax_; }
  void SetOuterRadius(G4double v) { rmax_ = v; Changed(); }
  G4double GetStartThetaAngle() const { return stheta_; }
  void SetStartThetaAngle(G4double v) { stheta_ = v; dtheta_ = UpTo180(v, dtheta_); Changed(); }
  G4double GetDeltaThetaAngle() const { return dtheta_; }
  void SetDeltaThetaAngle(G4double v) { dtheta_ = UpTo180(stheta_, v); Changed(); }
  G4double GetStartPhiAngle() const { return StartPhi(sphi_, dphi_); }
  G4double GetDeltaPhiAngle() const { return DeltaPhi(dphi_); }
  void SetStartPhiAngle(G4double v, G4bool = true) { sphi_ = v; Changed(); }
  void SetDeltaPhiAngle(G4double v) { sphi_ = GetStartPhiAngle(); dphi_ = v; Changed(); }

 private:
  /// Theta ends at 180 degrees, whatever is asked for (G4Sphere::CheckThetaAngles). A sphere "from 90 over 180 degrees" is the lower half; without this cut its far cone, taken at 270
  /// degrees, left nothing of it (docs/RISK.md V1273).
  static G4double UpTo180(G4double start, G4double delta) { return start + delta >= kTurn / 2 ? kTurn / 2 - start : delta; }
  G4double rmin_, rmax_, sphi_, dphi_, stheta_, dtheta_;
};

class G4Torus : public G4VSolid {
 public:
  G4Torus(const G4String& name, G4double rmin, G4double rmax, G4double rtor, G4double sphi,
          G4double dphi)
      : G4VSolid(name), rmin_(rmin), rmax_(rmax), rtor_(rtor), sphi_(sphi), dphi_(dphi) {}
  G4String Refusal() const override {
    if (!(rtor_ >= rmax_ + 500 * kThin)) { return AsGeant4(false, "a swept radius not above the outer one: it would cross itself"); }
    if (!(rmin_ >= 0 && rmin_ < rmax_ - 50 * kThin)) { return AsGeant4(false, "an inner radius below zero or not below the outer one"); }
    if (!(dphi_ > 0)) { return AsGeant4(false, "a delta phi of zero or less"); }
    return {};
  }
  G4int Build(g4gpu::g4::SolidPool& pool) const override {
    EndIfRefused();
    return pool.add_solid(
        make(g4gpu::geom::SolidType::kTorus, {rmin_, rmax_, rtor_, sphi_, std::min(dphi_, kTurn)}));
  }
  G4double Extent() const override { return rtor_ + rmax_; }

  void Limits(P3& lo, P3& hi) const override { g4gpu::g4::extent::torus_box(rmax_, rtor_, Turn(), lo, hi); }
  G4bool CalculateExtent(int axis, const Bounds& l, const Move& f, G4double& low, G4double& high) const override {
    return g4gpu::g4::extent::torus(axis, l, f, low, high, rmin_ >= 1e-7 ? rmin_ : 0, rmax_, rtor_, Turn());
  }

  G4bool NeverInside() const override { return dphi_ < kTurn && StartPhi(sphi_, dphi_) < 0; }

  G4String GetEntityType() const override { return "G4Torus"; }
  G4double GetRmin() const { return rmin_; }
  G4double GetRmax() const { return rmax_; }
  G4double GetRtor() const { return rtor_; }
  G4double GetSPhi() const { return StartPhi(sphi_, dphi_); }
  G4double GetDPhi() const { return DeltaPhi(dphi_); }
  void SetAllParameters(G4double rmin, G4double rmax, G4double rtor, G4double sphi, G4double dphi) { rmin_ = rmin; rmax_ = rmax; rtor_ = rtor; sphi_ = sphi; dphi_ = dphi; Changed(); }

 private:
  /// Here the start stays what the program gave also for a full turn (G4Torus::SetAllParameters).
  g4gpu::g4::extent::Phi Turn() const {
    const G4double delta = std::min(dphi_, kTurn);
    G4double from = sphi_ < 0 ? kTurn - std::fmod(std::fabs(sphi_), kTurn) : std::fmod(sphi_, kTurn);
    if (from + delta > kTurn) { from -= kTurn; }
    return Directions(from, from + delta, delta);
  }
  G4double rmin_, rmax_, rtor_, sphi_, dphi_;
};

class G4EllipticalTube : public G4VSolid {
 public:
  G4EllipticalTube(const G4String& name, G4double dx, G4double dy, G4double dz)
      : G4VSolid(name), dx_(dx), dy_(dy), dz_(dz) {}
  G4String Refusal() const override { return AsGeant4(dx_ >= kThin && dy_ >= kThin && dz_ >= kThin, "a half length of zero or less"); }
  G4int Build(g4gpu::g4::SolidPool& pool) const override {
    EndIfRefused();
    return pool.add_solid(make(g4gpu::geom::SolidType::kEllipticalTube, {dx_, dy_, dz_}));
  }
  G4double Extent() const override {
    const G4double r = std::max(dx_, dy_);
    return std::sqrt(r * r + dz_ * dz_);
  }

  void Limits(P3& lo, P3& hi) const override { lo = {-dx_, -dy_, -dz_}; hi = {dx_, dy_, dz_}; }
  G4bool CalculateExtent(int axis, const Bounds& l, const Move& f, G4double& low, G4double& high) const override {
    return g4gpu::g4::extent::ellipses(axis, l, f, low, high, {-dx_, -dy_, -dz_}, {dx_, dy_, dz_}, 24, dx_, dy_, dx_, dy_);
  }

  G4String GetEntityType() const override { return "G4EllipticalTube"; }
  G4double GetDx() const { return dx_; }
  G4double GetDy() const { return dy_; }
  G4double GetDz() const { return dz_; }
  void SetDx(G4double v) { dx_ = v; Changed(); }
  void SetDy(G4double v) { dy_ = v; Changed(); }
  void SetDz(G4double v) { dz_ = v; Changed(); }

 private:
  G4double dx_, dy_, dz_;
};

class G4Ellipsoid : public G4VSolid {
 public:
  G4Ellipsoid(const G4String& name, G4double ax, G4double by, G4double cz,
              G4double zcut1 = 0, G4double zcut2 = 0)
      : G4VSolid(name), ax_(ax), by_(by), cz_(cz),
        z1_((zcut1 == 0 && zcut2 == 0) ? -cz : zcut1),
        z2_((zcut1 == 0 && zcut2 == 0) ? cz : zcut2) {}
  G4String Refusal() const override {
    if (!(ax_ >= kThin && by_ >= kThin && cz_ >= kThin)) { return AsGeant4(false, "a semi-axis of zero or less"); }
    if (!(z1_ < cz_ && z2_ > -cz_ && z1_ < z2_)) { return AsGeant4(false, "cuts in z that leave nothing of it"); }
    return {};
  }
  G4int Build(g4gpu::g4::SolidPool& pool) const override {
    EndIfRefused();
    return pool.add_solid(make(g4gpu::geom::SolidType::kEllipsoid, {ax_, by_, cz_, z1_, z2_}));
  }
  G4double Extent() const override { return std::max(ax_, std::max(by_, cz_)); }

  void Limits(P3& lo, P3& hi) const override {
    lo = {-ax_, -by_, std::max(z1_, -cz_)};
    hi = {ax_, by_, std::min(z2_, cz_)};
    for (const G4double cut : {lo.z > 0. ? lo.z : 0., hi.z < 0. ? hi.z : 0.}) {
      if (cut == 0.) { continue; }
      const G4double ratio = cut / cz_, scale = std::sqrt((1. - ratio) * (1 + ratio));
      hi.x *= scale;
      hi.y *= scale;
    }
    lo.x = -hi.x;
    lo.y = -hi.y;
  }

  G4String GetEntityType() const override { return "G4Ellipsoid"; }
  G4double GetDx() const { return ax_; }
  G4double GetDy() const { return by_; }
  G4double GetDz() const { return cz_; }
  G4double GetSemiAxisMax(G4int i) const { return i == 0 ? ax_ : i == 1 ? by_ : cz_; }
  G4double GetZBottomCut() const { return z1_; }
  G4double GetZTopCut() const { return z2_; }

 private:
  G4double ax_, by_, cz_, z1_, z2_;
};

class G4EllipticalCone : public G4VSolid {
 public:
  G4EllipticalCone(const G4String& name, G4double xSemiAxis, G4double ySemiAxis, G4double zMax,
                   G4double zTopCut)
      : G4VSolid(name), ax_(xSemiAxis), ay_(ySemiAxis), zmax_(zMax), zcut_(std::min(zTopCut, zMax)) {}  // at the tip at the latest (G4EllipticalCone::SetZCut)
  G4String Refusal() const override { return AsGeant4(ax_ > 0 && ay_ > 0 && zmax_ > 0 && zcut_ > 0, "a semi-axis, a height or a cut in z of zero or less"); }
  G4int Build(g4gpu::g4::SolidPool& pool) const override {
    EndIfRefused();
    return pool.add_solid(
        make(g4gpu::geom::SolidType::kEllipticalCone, {ax_, ay_, zmax_, zcut_}));
  }
  G4double Extent() const override {
    const G4double r = std::max(ax_, ay_) * (zmax_ + zcut_);
    return std::sqrt(r * r + zcut_ * zcut_);
  }

  void Limits(P3& lo, P3& hi) const override {
    const G4double cut = std::min(zcut_, zmax_);
    hi = {ax_ * (zmax_ + cut), ay_ * (zmax_ + cut), cut};
    lo = {-hi.x, -hi.y, -cut};
  }
  G4bool CalculateExtent(int axis, const Bounds& l, const Move& f, G4double& low, G4double& high) const override {
    P3 lo, hi;
    Limits(lo, hi);
    return g4gpu::g4::extent::ellipses(axis, l, f, low, high, lo, hi, 48, hi.x, hi.y, ax_ * (zmax_ - hi.z), ay_ * (zmax_ - hi.z));
  }

  G4String GetEntityType() const override { return "G4EllipticalCone"; }

 private:
  G4double ax_, ay_, zmax_, zcut_;
};

class G4Paraboloid : public G4VSolid {
 public:
  G4Paraboloid(const G4String& name, G4double dz, G4double rlo, G4double rhi)
      : G4VSolid(name), dz_(dz), rlo_(rlo), rhi_(rhi) {}
  G4String Refusal() const override { return AsGeant4(dz_ > 0 && rlo_ >= 0 && rhi_ > rlo_, "a half length in z of zero or less, a radius below zero, or one at +z that is not above the one at -z"); }
  G4int Build(g4gpu::g4::SolidPool& pool) const override {
    EndIfRefused();
    return pool.add_solid(make(g4gpu::geom::SolidType::kParaboloid, {dz_, rlo_, rhi_}));
  }
  G4double Extent() const override {
    const G4double r = std::max(rlo_, rhi_);
    return std::sqrt(r * r + dz_ * dz_);
  }

  void Limits(P3& lo, P3& hi) const override { lo = {-rhi_, -rhi_, -dz_}; hi = {rhi_, rhi_, dz_}; }

  G4String GetEntityType() const override { return "G4Paraboloid"; }
  G4double GetZHalfLength() const { return dz_; }
  G4double GetRadiusMinusZ() const { return rlo_; }
  G4double GetRadiusPlusZ() const { return rhi_; }

 private:
  G4double dz_, rlo_, rhi_;
};

class G4Hype : public G4VSolid {
 public:
  G4Hype(const G4String& name, G4double rmin, G4double rmax, G4double stIn, G4double stOut,
         G4double halfLenZ)
      : G4VSolid(name), rmin_(rmin), rmax_(rmax), stin_(stIn), stout_(stOut), dz_(halfLenZ) {}
  G4String Refusal() const override {
    if (!(dz_ > 0)) { return AsGeant4(false, "a half length in z of zero or less"); }
    if (!(rmin_ >= 0 && rmin_ < rmax_)) { return AsGeant4(false, "an inner radius below zero or not below the outer one"); }
    return {};
  }
  G4int Build(g4gpu::g4::SolidPool& pool) const override {
    EndIfRefused();
    return pool.add_solid(make(g4gpu::geom::SolidType::kHype,
                               {rmin_, rmax_, std::tan(stin_), std::tan(stout_), dz_}));
  }
  G4double Extent() const override {
    const G4double r = rmax_ + std::fabs(std::tan(stout_)) * dz_;
    return std::sqrt(r * r + dz_ * dz_);
  }

  void Limits(P3& lo, P3& hi) const override {
    const G4double t = std::tan(stout_), r = std::sqrt(t * t * dz_ * dz_ + rmax_ * rmax_);
    lo = {-r, -r, -dz_};
    hi = {r, r, dz_};
  }

  G4String GetEntityType() const override { return "G4Hype"; }
  G4double GetInnerRadius() const { return rmin_; }
  void SetInnerRadius(G4double v) { rmin_ = v; Changed(); }
  G4double GetOuterRadius() const { return rmax_; }
  void SetOuterRadius(G4double v) { rmax_ = v; Changed(); }
  G4double GetZHalfLength() const { return dz_; }
  void SetZHalfLength(G4double v) { dz_ = v; Changed(); }
  G4double GetInnerStereo() const { return stin_; }
  void SetInnerStereo(G4double v) { stin_ = v; Changed(); }
  G4double GetOuterStereo() const { return stout_; }
  void SetOuterStereo(G4double v) { stout_ = v; Changed(); }

 private:
  G4double rmin_, rmax_, stin_, stout_, dz_;
};

// ---------------------------------------------------------------- swept
/// How a G4Polycone and a G4Polyhedra read their angles (their Create).
struct G4SweptTurn {
  static constexpr G4double kFull = 2 * 3.14159265358979323846;
  G4double start, end, delta;
  G4bool open;
  G4SweptTurn(G4double sphi, G4double dphi) : start(sphi), open(!(dphi <= 0 || dphi > kFull * (1 - DBL_EPSILON))) {
    while (start < 0) { start += kFull; }
    end = start + (open ? dphi : kFull);
    delta = open ? end - start : kFull;
  }
};

namespace g4gpu::g4 {
inline std::vector<G4double> planes_as_given(G4int n, const G4double* z, const G4double* rInner, const G4double* rOuter) {
  std::vector<G4double> sec;
  for (G4int k = 0; k < n; ++k) { sec.insert(sec.end(), {z[k], rInner[k], rOuter[k]}); }
  return sec;
}
/// The planes of a polycone or a polyhedra as (z, rInner, rOuter), from below to above. Geant4 takes them in either order and makes the same solid; the routines look for a point
/// between a plane and the next one UP, and a solid written from above was not there at all until 25 December 2026 (docs/RISK.md V1272).
inline std::vector<G4double> rising_planes(G4int n, const G4double* z, const G4double* rInner, const G4double* rOuter) {
  std::vector<G4double> sec;
  const G4bool falls = n > 1 && z[0] > z[n - 1];
  for (G4int k = 0; k < n; ++k) {
    const G4int i = falls ? n - 1 - k : k;
    sec.push_back(z[i]);
    sec.push_back(rInner[i]);
    sec.push_back(rOuter[i]);
  }
  return sec;
}
/// Outlines that Geant4 ends the program for (G4Polycone and G4Polyhedra::Create, "GeomSolids0002"): without an area, or with an inner radius below 0 or over the outer one. A G4Polyhedra whose
/// inner radii are over the outer ones on every plane is taken there, the two exchanged; not here.
inline G4String empty_outline(const std::vector<G4double>& sec) {
  G4double area = 0;
  for (std::size_t i = 0; i < sec.size(); i += 3) {
    if (!(sec[i + 1] >= 0 && sec[i + 1] <= sec[i + 2])) { return "at z = " + std::to_string(sec[i]) + " mm its inner radius is below zero or over the outer one (docs/RISK.md V1275)"; }
    if (i > 0 && sec[i] == sec[i - 3] && (sec[i - 2] > sec[i + 2] || sec[i + 1] > sec[i - 1])) {
      return "at z = " + std::to_string(sec[i]) + " mm its two rings do not touch, as Geant4 does not take it either (docs/RISK.md V1275)";
    }
    if (i > 0) { area += 0.5 * std::fabs(sec[i] - sec[i - 3]) * (sec[i + 2] - sec[i + 1] + sec[i - 1] - sec[i - 2]); }
  }
  return area >= 1e-9 ? G4String() : G4String("it has no thickness, as Geant4 does not take it either (docs/RISK.md V1275)");
}
/// Planes that go up and down again: Geant4 takes them where the outline does not cross itself, a cup for example. Here the pieces would lie over one another.
inline G4String turning_planes(const std::vector<G4double>& sec) {
  if (const G4String empty = empty_outline(sec); !empty.empty()) { return empty; }
  for (std::size_t i = 3; i < sec.size(); i += 3) {
    if (sec[i] < sec[i - 3]) {
      return "its z planes go up and down (" + std::to_string(sec[i - 3]) + " mm, then " + std::to_string(sec[i]) + " mm), and the engine has them only in one direction (docs/RISK.md V1272).\n"
             "  Put the solid together of two, each with planes in one direction.";
    }
  }
  return {};
}
}  // namespace g4gpu::g4

/// z-sections given as (z, rInner, rOuter) triples, exactly as G4Polycone takes them.
class G4Polycone : public G4VSolid {
 public:
  G4Polycone(const G4String& name, G4double sphi, G4double dphi, G4int numZPlanes,
             const G4double* z, const G4double* rInner, const G4double* rOuter)
      : G4VSolid(name), sphi_(sphi), dphi_(dphi), given_(g4gpu::g4::planes_as_given(numZPlanes, z, rInner, rOuter)) {
    sec_ = g4gpu::g4::rising_planes(numZPlanes, z, rInner, rOuter);
  }
  G4int Build(g4gpu::g4::SolidPool& pool) const override {
    EndIfRefused();
    g4gpu::g4::Sol s = make(g4gpu::geom::SolidType::kPolycone, {sphi_, G4SweptTurn(sphi_, dphi_).delta});  // 0 or less is the full circle
    s.a = pool.add_aux(sec_.data(), static_cast<int>(sec_.size()));
    s.b = static_cast<int>(sec_.size() / 3) - 1;
    return pool.add_solid(s);
  }
  G4double Extent() const override {
    G4double e = 0;
    for (std::size_t i = 0; i + 2 < sec_.size(); i += 3) {
      e = std::max(e, std::sqrt(sec_[i] * sec_[i] + sec_[i + 2] * sec_[i + 2]));
    }
    return e;
  }

  void Limits(P3& lo, P3& hi) const override { g4gpu::g4::extent::polycone_box(g4gpu::g4::extent::rz_corners(given_, 1), Turn(), lo, hi); }
  G4bool CalculateExtent(int axis, const Bounds& l, const Move& f, G4double& low, G4double& high) const override {
    return g4gpu::g4::extent::polycone(axis, l, f, low, high, g4gpu::g4::extent::rz_corners(given_, 1), Turn());
  }

  G4String Refusal() const override { return g4gpu::g4::turning_planes(sec_); }
  G4String GetEntityType() const override { return "G4Polycone"; }

 private:
  g4gpu::g4::extent::Phi Turn() const {
    const G4SweptTurn t(sphi_, dphi_);
    if (!t.open) { return {0., 1., 0., 1., kTurn, true}; }
    return Directions(t.start, t.end, t.delta);
  }
  G4double sphi_, dphi_;
  std::vector<G4double> sec_, given_;  ///< given_: in the order of the list, for the slices alone. Geant4 cuts the outline in triangles from its first corner on (docs/RISK.md V1270)
};

class G4Polyhedra : public G4VSolid {
 public:
  G4Polyhedra(const G4String& name, G4double sphi, G4double dphi, G4int numSide,
              G4int numZPlanes, const G4double* z, const G4double* rInner,
              const G4double* rOuter)
      : G4VSolid(name), sphi_(sphi), dphi_(dphi), sides_(numSide), given_(g4gpu::g4::planes_as_given(numZPlanes, z, rInner, rOuter)) {
    sec_ = g4gpu::g4::rising_planes(numZPlanes, z, rInner, rOuter);
  }
  G4int Build(g4gpu::g4::SolidPool& pool) const override {
    EndIfRefused();
    g4gpu::g4::Sol s =
        make(g4gpu::geom::SolidType::kPolyhedra, {sphi_, G4SweptTurn(sphi_, dphi_).delta, static_cast<G4double>(sides_)});
    s.a = pool.add_aux(sec_.data(), static_cast<int>(sec_.size()));
    s.b = static_cast<int>(sec_.size() / 3) - 1;
    return pool.add_solid(s);
  }
  G4double Extent() const override {
    G4double e = 0;
    for (std::size_t i = 0; i + 2 < sec_.size(); i += 3) {
      e = std::max(e, std::sqrt(sec_[i] * sec_[i] + sec_[i + 2] * sec_[i + 2]));
    }
    return e / std::cos(3.14159265358979323846 / std::max(3, sides_));
  }

  /// Both kinds went through without a word until 25 December 2026, and were wrong: of the 13th face and those after it a particle saw nothing, with 17
  /// sides nothing at all, and a segment had its faces where those of the full circle are (docs/RISK.md V1261, against 11.1.1's G4Polyhedra).
  G4String Refusal() const override {
    if (const G4String turns = g4gpu::g4::turning_planes(sec_); !turns.empty()) { return turns; }
    if (sides_ >= 3 && sides_ <= g4gpu::geom::kMaxCandidates && (dphi_ <= 0 || g4gpu::geom::phi_is_full(dphi_))) { return {}; }
    char why[512];
    std::snprintf(why, sizeof why, "a G4Polyhedra of %d sides over %g degrees, and the engine has them with 3 to %d sides over the full circle only (docs/RISK.md V1261).\n"
                  "  For more sides, a G4Polycone of the same area is close; a segment can be put together of G4Trap pieces placed side by side.",
                  sides_, dphi_ / deg, g4gpu::geom::kMaxCandidates);
    return why;
  }

  void Limits(P3& lo, P3& hi) const override {
    const G4SweptTurn t(sphi_, dphi_);
    g4gpu::g4::extent::polyhedra_box(Corners(), std::sin(t.start), std::cos(t.start), t.delta, t.open, sides_, lo, hi);
  }
  G4bool CalculateExtent(int axis, const Bounds& l, const Move& f, G4double& low, G4double& high) const override {
    const G4SweptTurn t(sphi_, dphi_);
    return g4gpu::g4::extent::polyhedra(axis, l, f, low, high, Corners(), std::sin(t.start), std::cos(t.start), t.delta, t.open, sides_);
  }

  G4String GetEntityType() const override { return "G4Polyhedra"; }
  G4int GetNumSide() const { return sides_; }

 private:
  g4gpu::g4::extent::Contour Corners() const {
    const G4double turn = dphi_ <= 0 || dphi_ >= kTurn * (1 - DBL_EPSILON) ? kTurn : dphi_;
    return g4gpu::g4::extent::rz_corners(given_, 1 / std::cos(0.5 * turn / sides_));
  }
  G4double sphi_, dphi_;
  G4int sides_;
  std::vector<G4double> sec_, given_;  ///< given_: in the order of the list, for the slices alone. Geant4 cuts the outline in triangles from its first corner on (docs/RISK.md V1270)
};

// ---------------------------------------------------------------- booleans

/// Common base for the three boolean solids. The transform is Geant4's: the rotation given is
/// the world-to-solid map, so the second operand ends up rotated by its inverse.
class G4BooleanSolid : public G4VSolid {
 public:
  G4BooleanSolid(const G4String& name, G4VSolid* a, G4VSolid* b, G4RotationMatrix* rot,
                 const G4ThreeVector& trans)
      : G4VSolid(name), a_(a), b_(b), trans_(trans), has_rot_(rot != nullptr) {
    if (rot != nullptr) {
      const G4double* m = rot->data();
      for (int i = 0; i < 9; ++i) { rot_[i] = m[i]; }
    }
  }

  G4double Extent() const override {
    return std::max(a_->Extent(), b_->Extent() + trans_.mag());
  }
  std::uint64_t Version() const override { return a_->Version() + b_->Version(); }
  G4int BooleanLevels() const override { return 1 + std::max(a_->BooleanLevels(), b_->BooleanLevels()); }
  G4int MostCrossings() const override { return a_->MostCrossings() + b_->MostCrossings(); }
  G4String Refusal() const override {
    using namespace g4gpu::geom;
    char why[1024];
    if (const G4int levels = BooleanLevels(); levels > kMaxBooleanDepth) {
      std::snprintf(why, sizeof why,
                    "%d boolean operations deep, and the engine follows %d. Deeper surfaces would not be there for a particle, without a word: a plate\n"
                    "  with five holes subtracted one after the other let the whole beam pass (docs/RISK.md V1260). Place the holes as daughter volumes of\n"
                    "  the plate, filled with what is around it. Or build a tree in place of the chain: unite the holes in pairs, the pairs in pairs, and\n"
                    "  subtract that union once; %d levels hold %d holes.", levels, kMaxBooleanDepth, kMaxBooleanDepth, 1 << (kMaxBooleanDepth - 1));
      return why;
    }
    for (const G4VSolid* s : {a_, b_}) {
      if (const G4String of = s->Refusal(); !of.empty()) { return "its operand \"" + s->GetName() + "\": " + of; }
    }
    if (const G4int n = MostCrossings(); n > kMaxBooleanCrossings) {
      std::snprintf(why, sizeof why,
                    "a line can cross its operands up to %d times, and the engine follows %d crossings. What lies beyond would not be there for a\n"
                    "  particle, without a word (docs/RISK.md V1260). A polycone has two for each of its sections, four if it is hollow: place it as a\n"
                    "  daughter volume, or take fewer sections.", n, kMaxBooleanCrossings);
      return why;
    }
    return {};
  }

 protected:
  const G4VSolid* A() const { return a_; }
  const G4VSolid* B() const { return b_; }
  /// The second operand is a G4DisplacedSolid in Geant4; these are its two questions.
  G4bool ExtentOfB(int axis, const Bounds& l, const Move& f, G4double& low, G4double& high) const { return b_->CalculateExtent(axis, l, product(Moved(), f), low, high); }
  void LimitsOfB(P3& lo, P3& hi) const {
    const Move m = Moved();
    if (!m.rotated()) {
      b_->Limits(lo, hi);
      lo = lo + P3{m.t[0], m.t[1], m.t[2]};
      hi = hi + P3{m.t[0], m.t[1], m.t[2]};
      return;
    }
    b_->CalculateExtent(0, {}, m, lo.x, hi.x);
    b_->CalculateExtent(1, {}, m, lo.y, hi.y);
    b_->CalculateExtent(2, {}, m, lo.z, hi.z);
  }
  G4int BuildWith(g4gpu::geom::SolidType op, g4gpu::g4::SolidPool& pool) const {
    EndIfRefused();
    const G4int ia = a_->Build(pool);
    const G4int ib = b_->Build(pool);
    // A mesh operand is refused here rather than produced wrong. The boolean engine decides
    // which intervals along a ray are inside from the list of surface crossings its operands
    // report, and geom::surface_candidates has a fixed capacity that a mesh can exceed - so
    // the result would be a solid of quietly the wrong shape, with nothing to indicate it.
    // Build time is the right place to say so: it is /run/initialize, before any physics.
    for (const G4int child : {ia, ib}) {
      if (pool.solids[child].type != g4gpu::geom::SolidType::kMesh) { continue; }
      std::printf(
          "\nFATAL: \"%s\" uses a tessellated solid as a boolean operand.\n"
          "  A mesh may be placed, and it is transported against its triangles, but it cannot\n"
          "  be unioned, subtracted or intersected here: the boolean engine works from a\n"
          "  bounded list of surface crossings and a mesh can have more of them than fits.\n"
          "  Do the boolean in the CAD tool and import the result, or approximate the mesh\n"
          "  with primitives.\n",
          GetName().c_str());
      std::exit(2);
    }
    g4gpu::g4::Xf x{};
    if (has_rot_) {
      for (int i = 0; i < 9; ++i) { x.rot[i] = rot_[i]; }
      x.identity = false;
    } else {
      x = g4gpu::geom::make_translation<G4double>({trans_.x(), trans_.y(), trans_.z()});
    }
    x.trans = g4gpu::Vec3<G4double>{trans_.x(), trans_.y(), trans_.z()};
    pool.solids[ib].xform = pool.add_xform(x);
    g4gpu::g4::Sol s = make(op, {});
    s.a = ia;
    s.b = ib;
    return pool.add_solid(s);
  }

 private:
  Move Moved() const {
    Move m;
    for (int i = 0; i < 9; ++i) { m.r[i] = rot_[i]; }
    for (int k = 0; k < 3; ++k) { m.t[k] = trans_[k]; }
    return m;
  }

  G4VSolid* a_;
  G4VSolid* b_;
  G4ThreeVector trans_;
  G4double rot_[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  G4bool has_rot_;
};

class G4UnionSolid : public G4BooleanSolid {
 public:
  G4UnionSolid(const G4String& name, G4VSolid* a, G4VSolid* b,
               G4RotationMatrix* rot = nullptr, const G4ThreeVector& trans = G4ThreeVector())
      : G4BooleanSolid(name, a, b, rot, trans) {}
  G4int Build(g4gpu::g4::SolidPool& pool) const override {
    return BuildWith(g4gpu::geom::SolidType::kUnion, pool);
  }
  void Limits(P3& lo, P3& hi) const override {
    P3 a, b;
    A()->Limits(lo, hi);
    LimitsOfB(a, b);
    lo = {std::min(lo.x, a.x), std::min(lo.y, a.y), std::min(lo.z, a.z)};
    hi = {std::max(hi.x, b.x), std::max(hi.y, b.y), std::max(hi.z, b.z)};
  }
  G4bool CalculateExtent(int axis, const Bounds& l, const Move& f, G4double& low, G4double& high) const override {
    G4double la = kInfinity, lb = kInfinity, ha = -kInfinity, hb = -kInfinity;
    const G4bool a = A()->CalculateExtent(axis, l, f, la, ha), b = ExtentOfB(axis, l, f, lb, hb);
    if (!a && !b) { return false; }
    low = std::min(la, lb);
    high = std::max(ha, hb);
    return true;
  }

  G4String GetEntityType() const override { return "G4UnionSolid"; }

};

class G4SubtractionSolid : public G4BooleanSolid {
 public:
  G4SubtractionSolid(const G4String& name, G4VSolid* a, G4VSolid* b,
                     G4RotationMatrix* rot = nullptr,
                     const G4ThreeVector& trans = G4ThreeVector())
      : G4BooleanSolid(name, a, b, rot, trans) {}
  G4int Build(g4gpu::g4::SolidPool& pool) const override {
    return BuildWith(g4gpu::geom::SolidType::kSubtraction, pool);
  }
  void Limits(P3& lo, P3& hi) const override { A()->Limits(lo, hi); }
  G4bool CalculateExtent(int axis, const Bounds& l, const Move& f, G4double& low, G4double& high) const override { return A()->CalculateExtent(axis, l, f, low, high); }

  G4bool NeverInside() const override { return A()->NeverInside(); }

  G4String GetEntityType() const override { return "G4SubtractionSolid"; }

};

class G4IntersectionSolid : public G4BooleanSolid {
 public:
  G4IntersectionSolid(const G4String& name, G4VSolid* a, G4VSolid* b,
                      G4RotationMatrix* rot = nullptr,
                      const G4ThreeVector& trans = G4ThreeVector())
      : G4BooleanSolid(name, a, b, rot, trans) {}
  G4int Build(g4gpu::g4::SolidPool& pool) const override {
    return BuildWith(g4gpu::geom::SolidType::kIntersection, pool);
  }
  void Limits(P3& lo, P3& hi) const override {
    P3 a, b;
    A()->Limits(lo, hi);
    LimitsOfB(a, b);
    lo = {std::max(lo.x, a.x), std::max(lo.y, a.y), std::max(lo.z, a.z)};
    hi = {std::min(hi.x, b.x), std::min(hi.y, b.y), std::min(hi.z, b.z)};
  }
  G4bool CalculateExtent(int axis, const Bounds& l, const Move& f, G4double& low, G4double& high) const override {
    G4double la = kInfinity, lb = kInfinity, ha = -kInfinity, hb = -kInfinity;
    const G4bool a = A()->CalculateExtent(axis, l, f, la, ha), b = ExtentOfB(axis, l, f, lb, hb);
    if (!a || !b) { return false; }
    low = std::max(la, lb);
    high = std::min(ha, hb);
    return high > low;
  }

  G4bool NeverInside() const override { return A()->NeverInside() || B()->NeverInside(); }

  G4String GetEntityType() const override { return "G4IntersectionSolid"; }

};

// ---------------------------------------------------------------- voxel volumes

/// A regular grid of cells, each with its own material.
///
/// Geant4 has no such solid: it expresses a voxelised phantom as a parameterised placement
/// (G4NestedPhantomParameterisation), which is a scheme for making many volumes cheaply. Here
/// it is one *solid* instead, because the layer navigator scans volumes - a 512^3 CT as
/// 134 million volumes would be unusable, whereas as one volume with 134 million cell indices
/// it costs a single entry in the scan and an array lookup per step.
///
/// The materials array is indexed x + nx*(y + ny*z), which is the order a .raw dump and a
/// MATLAB array both use, so an import is a copy rather than a transpose.
class G4VoxelGrid : public G4VSolid {
 public:
  G4int MostCrossings() const override { return 2; }  // a box, and its cells need not be copied to say so
  /// @param half_x,half_y,half_z  half extent of the whole grid
  /// @param nx,ny,nz              cell counts
  /// @param materials             nx*ny*nz device material indices, or null for uniform
  G4VoxelGrid(const G4String& name, G4double half_x, G4double half_y, G4double half_z,
              G4int nx, G4int ny, G4int nz, const short* materials = nullptr)
      : G4VSolid(name), hx_(half_x), hy_(half_y), hz_(half_z), nx_(nx), ny_(ny), nz_(nz) {
    const std::size_t n = static_cast<std::size_t>(nx) * ny * nz;
    cells_.assign(n, -1);
    if (materials != nullptr) {
      for (std::size_t i = 0; i < n; ++i) { cells_[i] = materials[i]; }
    }
  }

  /// Sets one cell's material. Used by the importers, which classify after reading.
  void SetCell(G4int i, G4int j, G4int k, short material) {
    if (i < 0 || j < 0 || k < 0 || i >= nx_ || j >= ny_ || k >= nz_) { return; }
    cells_[static_cast<std::size_t>(i) + nx_ * (j + static_cast<std::size_t>(ny_) * k)] =
        material;
  }
  short GetCell(G4int i, G4int j, G4int k) const {
    if (i < 0 || j < 0 || k < 0 || i >= nx_ || j >= ny_ || k >= nz_) { return -1; }
    return cells_[static_cast<std::size_t>(i) + nx_ * (j + static_cast<std::size_t>(ny_) * k)];
  }
  std::vector<short>& Cells() { return cells_; }
  /// The class index per cell, for the renderer. Same length as Cells(), or empty.
  std::vector<short>& ClassCells() { return class_cells_; }

  /// What the numbers in Cells() MEAN, when they are not device material indices.
  ///
  /// Two callers fill a grid and they were numbering its cells differently.
  ///
  /// A hand-built grid (a test, a scene) writes `mat->device_index` straight into a cell,
  /// which is what the transport reads, and leaves this empty.
  ///
  /// A grid built from a model - the builder importing a segmentation - cannot: device
  /// indices do not exist yet. They are handed out in G4Flatten, from the materials of the
  /// PLACED volumes, and Construct() runs first. So the builder wrote its own material
  /// indices and the transport read them as device indices, which agree only when every
  /// model material, in order, is also some placed volume's material. Add one material the
  /// user has not placed anywhere and the numbering slides; assign a class a material no
  /// ordinary volume uses - the normal case for a segmented phantom, where the volume has one
  /// material and its classes have others - and that material is never even built, because
  /// nothing walks voxel classes looking for materials to build.
  ///
  /// What that looked like: a gamma read an out-of-range material and flew through the
  /// phantom depositing nothing, and an electron read one and dumped its whole energy in
  /// three steps. See docs/RISK.md V20.
  ///
  /// So a grid may now say what its cell numbers refer to. Non-empty means Cells() holds
  /// indices into THIS list; Build() translates them to device indices, and G4Flatten builds
  /// every material in it so that they have one.
  void SetCellMaterials(std::vector<G4Material*> mats) { cell_materials_ = std::move(mats); }
  const std::vector<G4Material*>& CellMaterials() const { return cell_materials_; }
  /// One colour per class, 0xAARRGGBB, for the renderer. Empty draws the volume as one box.
  std::vector<unsigned int>& ClassColours() { return class_rgba_; }

  /// ONE LAYER PER CLASS, so a phantom can win an overlap where it is bone and lose it where
  /// it is air.
  ///
  /// Empty - the normal case - means every cell has the volume's own layer, and nothing in the
  /// navigator or the engine does any extra work. Non-empty must be the same length as
  /// ClassColours(): the two are the same list of classes and Build gives them one offset.
  ///
  /// A layer here is the same number the layer on a placement is, and it is compared the same
  /// way: higher wins where two volumes overlap, and a tie goes to whichever was placed later.
  /// So a class on the volume's own layer behaves exactly as it did before this existed.
  std::vector<int>& ClassLayers() { return class_layers_; }
  const std::vector<int>& ClassLayers() const { return class_layers_; }

  G4int Build(g4gpu::g4::SolidPool& pool) const override {
    g4gpu::g4::Sol s = make(g4gpu::geom::SolidType::kVoxelGrid,
                            {hx_, hy_, hz_, static_cast<G4double>(nx_),
                             static_cast<G4double>(ny_), static_cast<G4double>(nz_)});
    // Cells go to the device as DEVICE material indices, whatever they are numbered as here.
    // See SetCellMaterials.
    std::vector<short> device_cells;
    const short* cells = cells_.data();
    if (!cell_materials_.empty()) {
      device_cells.resize(cells_.size());
      for (std::size_t i = 0; i < cells_.size(); ++i) {
        const short v = cells_[i];
        if (v < 0 || static_cast<std::size_t>(v) >= cell_materials_.size()) {
          device_cells[i] = -1;   // unassigned; material_at falls back to the volume's own
          continue;
        }
        const G4Material* m = cell_materials_[static_cast<std::size_t>(v)];
        if (m == nullptr) {
          device_cells[i] = -1;
          continue;
        }
        if (m->device_index < 0) {
          // Only reachable if G4Flatten did not build this grid's materials before flattening
          // its solid. Fatal rather than silently -1: a class the user assigned, transported
          // as something else, is the failure this whole mechanism exists to end.
          std::printf("\nFATAL: voxel material \"%s\" was never built for the device.\n"
                      "       G4Flatten must build a grid's CellMaterials before its solid.\n",
                      m->GetName().c_str());
          std::exit(2);
        }
        device_cells[i] = static_cast<short>(m->device_index);
      }
      cells = device_cells.data();
    }
    s.a = pool.add_voxels(cells, static_cast<int>(cells_.size()),
                          (class_cells_.size() == cells_.size()) ? class_cells_.data()
                                                                 : nullptr);
    // Where this volume's class colours are, for the renderer to look up per cell. Zero
    // classes leaves p[7] at 0, which is what tells the renderer to draw the box and nothing
    // more - every voxel volume that is not a segmentation, and every one whose values are
    // physical properties rather than indices.
    if (!class_rgba_.empty() && class_cells_.size() == cells_.size()) {
      s.p[6] = static_cast<G4double>(
          pool.add_class_colours(class_rgba_.data(), static_cast<int>(class_rgba_.size())));
      s.p[7] = static_cast<G4double>(class_rgba_.size());
      // The layer run rides at the same offset. Appended whenever ANY volume in the scene has
      // per-class layers, because the runs are concatenated and one volume opting out would
      // shift every later volume's offset; the layers appended for a volume that opted out are
      // its own layer, which is what its cells had anyway.
      pool.add_class_layers(
          (class_layers_.size() == class_rgba_.size()) ? class_layers_.data() : nullptr,
          static_cast<int>(class_rgba_.size()), layer_hint_);
      // And the absence run, at that same offset and for that same reason.
      pool.add_class_absent(
          (class_absent_.size() == class_rgba_.size()) ? class_absent_.data() : nullptr,
          static_cast<int>(class_rgba_.size()));
    } else {
      s.p[6] = 0;
      s.p[7] = 0;
    }
    s.b = static_cast<int>(cells_.size());
    return pool.add_solid(s);
  }
  G4double Extent() const override { return std::sqrt(hx_ * hx_ + hy_ * hy_ + hz_ * hz_); }

  /// The volume's own layer, for cells and classes that do not name one. Set by G4Flatten,
  /// which is the only place that knows what layer the placement went on.
  void SetLayerHint(G4int l) { layer_hint_ = l; }
  /// One flag per class, non-zero where the class is not in the scene. Empty means all
  /// present, which is what a grid says unless someone set a class to the null layer.
  std::vector<unsigned char>& ClassAbsent() { return class_absent_; }
  const std::vector<unsigned char>& ClassAbsent() const { return class_absent_; }

  G4int GetNx() const { return nx_; }
  G4int GetNy() const { return ny_; }
  G4int GetNz() const { return nz_; }

  void Limits(P3& lo, P3& hi) const override { lo = {-hx_, -hy_, -hz_}; hi = {hx_, hy_, hz_}; }

  G4String GetEntityType() const override { return "G4VoxelGrid"; }

 private:
  G4double hx_, hy_, hz_;
  G4int nx_, ny_, nz_;
  G4int layer_hint_ = 0;
  std::vector<int> class_layers_;
  std::vector<short> cells_;
  /// See SetCellMaterials. Empty means cells_ already holds device indices.
  std::vector<G4Material*> cell_materials_;
  std::vector<unsigned char> class_absent_;
  /// Parallel to cells_, holding which voxel class each cell came from. Render-only; see
  /// SolidPool::voxel_class_cells.
  std::vector<short> class_cells_;
  std::vector<unsigned int> class_rgba_;
};

// ---------------------------------------------------------------- tessellated

/// Geant4's flag for whether a facet's vertices are absolute positions or offsets from the
/// first. Both are accepted; RELATIVE is what an exported CAD facet usually is not.
///
/// ABSOLUTE and RELATIVE are macros in wingdi.h - polygon fill modes - so any translation unit
/// that has included windows.h turns this enum into a syntax error. Undefining them here is
/// what G4SystemOfUnits.hh already does for `pascal`, and for the same reason: Geant4's name
/// is the one that has to survive, because it is the one in every existing detector
/// description. Nothing in this project draws polygons through GDI.
#ifdef ABSOLUTE
#undef ABSOLUTE
#endif
#ifdef RELATIVE
#undef RELATIVE
#endif
enum G4FacetVertexType { ABSOLUTE, RELATIVE };

/// Base of the facets a G4TessellatedSolid is built from.
class G4VFacet {
 public:
  virtual ~G4VFacet() = default;
  virtual G4int GetNumberOfVertices() const = 0;
  virtual G4ThreeVector GetVertex(G4int i) const = 0;
  /// Appends this facet's triangles to @p tri, nine reals each.
  virtual void Triangulate(std::vector<G4double>& tri) const = 0;
};

class G4TriangularFacet : public G4VFacet {
 public:
  G4TriangularFacet(const G4ThreeVector& p0, const G4ThreeVector& p1, const G4ThreeVector& p2,
                    G4FacetVertexType type = ABSOLUTE) {
    v_[0] = p0;
    v_[1] = (type == ABSOLUTE) ? p1 : p0 + p1;
    v_[2] = (type == ABSOLUTE) ? p2 : p0 + p2;
  }
  G4int GetNumberOfVertices() const override { return 3; }
  G4ThreeVector GetVertex(G4int i) const override { return v_[(i < 0 || i > 2) ? 0 : i]; }
  void Triangulate(std::vector<G4double>& tri) const override {
    for (int k = 0; k < 3; ++k) {
      tri.push_back(v_[k].x());
      tri.push_back(v_[k].y());
      tri.push_back(v_[k].z());
    }
  }

 private:
  G4ThreeVector v_[3];
};

class G4QuadrangularFacet : public G4VFacet {
 public:
  G4QuadrangularFacet(const G4ThreeVector& p0, const G4ThreeVector& p1, const G4ThreeVector& p2,
                      const G4ThreeVector& p3, G4FacetVertexType type = ABSOLUTE) {
    v_[0] = p0;
    v_[1] = (type == ABSOLUTE) ? p1 : p0 + p1;
    v_[2] = (type == ABSOLUTE) ? p2 : p0 + p2;
    v_[3] = (type == ABSOLUTE) ? p3 : p0 + p3;
  }
  G4int GetNumberOfVertices() const override { return 4; }
  G4ThreeVector GetVertex(G4int i) const override { return v_[(i < 0 || i > 3) ? 0 : i]; }
  /// Fanned from the first vertex: correct for a planar convex quad, which is what a
  /// quadrangular facet is meant to be.
  void Triangulate(std::vector<G4double>& tri) const override {
    const int idx[6] = {0, 1, 2, 0, 2, 3};
    for (int k = 0; k < 6; ++k) {
      tri.push_back(v_[idx[k]].x());
      tri.push_back(v_[idx[k]].y());
      tri.push_back(v_[idx[k]].z());
    }
  }

 private:
  G4ThreeVector v_[4];
};

/// A triangle mesh, transported against its triangles.
///
/// Geant4's usage, which CADMesh.hh also produces:
///
///     auto* solid = new G4TessellatedSolid("part");
///     solid->AddFacet(new G4TriangularFacet(p0, p1, p2, ABSOLUTE));
///     ...
///     solid->SetSolidClosed(true);
///
/// SetSolidClosed(true) is what triggers the work: a BVH over the triangles, the bounding box,
/// and the enclosed volume by the divergence theorem. Geant4 uses the call to finalise its own
/// vertex and edge structures, so an existing detector description already makes it.
///
/// Two limits, both stated rather than worked around:
///
/// The mesh must be closed. Containment is decided by counting ray crossings, and an open
/// surface makes that count meaningless - a point can be "inside" along one ray and outside
/// along another. Nothing here can detect an open mesh reliably (a watertightness check needs
/// edge adjacency, which an STL's duplicated vertices destroy), so this is the caller's to
/// guarantee. A mesh whose volume comes out at zero or at the full bounding box is the usual
/// symptom.
///
/// A tessellated solid may not be an operand of a boolean. The boolean engine works from the
/// list of surface crossings its operands report along a ray, and a mesh can have more than
/// that list holds; truncating it would give a solid that is quietly the wrong shape.
/// G4UnionSolid and its siblings refuse one at construction.
class G4TessellatedSolid : public G4VSolid {
 public:
  explicit G4TessellatedSolid(const G4String& name = "tessellated") : G4VSolid(name) {}

  /// Takes ownership, as Geant4's does.
  G4bool AddFacet(G4VFacet* facet) {
    if (facet == nullptr) { return false; }
    facets_.emplace_back(facet);
    closed_ = false;
    return true;
  }

  /// Adds triangles directly, nine reals each. What the mesh readers and the model builder
  /// use; equivalent to a G4TriangularFacet per triangle without the object per facet.
  void AddTriangles(const std::vector<G4double>& tri) {
    tri_.insert(tri_.end(), tri.begin(), tri.end());
    closed_ = false;
  }

  void SetSolidClosed(G4bool closed) {
    if (!closed) {
      closed_ = false;
      return;
    }
    cut_ = CutIntoVoxels();
    for (const auto& f : facets_) {
      to_origin_ = to_origin_ || f->GetNumberOfVertices() > 3;
      f->Triangulate(tri_);
    }
    facets_.clear();
    if (tri_.size() < 9) {
      std::printf("\nFATAL: G4TessellatedSolid \"%s\" was closed with no facets.\n",
                  GetName().c_str());
      std::exit(2);
    }
    const int n = static_cast<int>(tri_.size() / 9);
    volume_ = g4gpu::geom::mesh_volume(tri_.data(), n);
    area_ = g4gpu::geom::mesh_area(tri_.data(), n);
    for (int k = 0; k < 3; ++k) {
      lo_[k] = tri_[static_cast<std::size_t>(k)];
      hi_[k] = lo_[k];
    }
    for (std::size_t i = 0; i + 2 < tri_.size(); i += 3) {
      for (int k = 0; k < 3; ++k) {
        lo_[k] = std::min(lo_[k], tri_[i + k]);
        hi_[k] = std::max(hi_[k], tri_[i + k]);
      }
    }
    closed_ = true;
  }
  G4bool GetSolidClosed() const { return closed_; }

  G4int GetNumberOfFacets() const {
    return static_cast<G4int>(facets_.size() + tri_.size() / 9);
  }
  /// The enclosed volume, exact for a closed mesh. Zero until SetSolidClosed(true).
  G4double GetCubicVolume() const { return volume_; }
  G4double GetSurfaceArea() const { return area_; }
  G4ThreeVector GetMinExtent() const { return G4ThreeVector(lo_[0], lo_[1], lo_[2]); }
  G4ThreeVector GetMaxExtent() const { return G4ThreeVector(hi_[0], hi_[1], hi_[2]); }
  const std::vector<G4double>& Triangles() const { return tri_; }

  G4int Build(g4gpu::g4::SolidPool& pool) const override {
    if (!closed_) {
      std::printf(
          "\nFATAL: G4TessellatedSolid \"%s\" was placed without SetSolidClosed(true).\n"
          "  Closing it is what builds the BVH and computes the volume; without it the solid\n"
          "  has no surface to intersect and every track would pass straight through.\n",
          GetName().c_str());
      std::exit(2);
    }
    const int n = static_cast<int>(tri_.size() / 9);
    G4double bmin[3] = {0, 0, 0};
    G4double bmax[3] = {0, 0, 0};
    const int root =
        g4gpu::geom::build_bvh(tri_.data(), n, pool.tri, pool.bvh, bmin, bmax);

    // p[7] is the WINDING, from the same divergence-theorem sum the volume comes from. See
    // geom::mesh_winding: the renderer needs it to tell a ray entering this mesh from one
    // leaving it, and a mesh may be wound either way.
    g4gpu::g4::Sol s = make(g4gpu::geom::SolidType::kMesh,
                            {0.5 * (bmax[0] - bmin[0]), 0.5 * (bmax[1] - bmin[1]),
                             0.5 * (bmax[2] - bmin[2]), 0.5 * (bmax[0] + bmin[0]),
                             0.5 * (bmax[1] + bmin[1]), 0.5 * (bmax[2] + bmin[2]), volume_,
                             g4gpu::geom::mesh_winding(tri_.data(), n)});
    s.a = root;
    s.b = !cut_ ? 0 : to_origin_ ? -n : n;
    return pool.add_solid(s);
  }

  G4double Extent() const override {
    G4double reach = 0;
    for (int k = 0; k < 3; ++k) {
      reach = std::max(reach, std::max(std::fabs(lo_[k]), std::fabs(hi_[k])));
    }
    return reach * std::sqrt(3.0);
  }

  void Limits(P3& lo, P3& hi) const override { lo = {lo_[0], lo_[1], lo_[2]}; hi = {hi_[0], hi_[1], hi_[2]}; }

  G4String GetEntityType() const override { return "G4TessellatedSolid"; }

 private:
  /// Whether G4Voxelizer (11.1.1) cuts the facets into more than one voxel. It decides the solid's
  /// DistanceToIn(p), which is the way to the bounding box if it does and to the nearest facet if not
  /// (geometry/safety.cuh, mesh_safety_in). It does from ten facets on, where below ten a quadrangle
  /// counts twice; but it then joins the slabs until about as many voxels are left as there are facets,
  /// and of a box of six quadrangles one voxel is left.
  G4bool CutIntoVoxels() const {
    const std::size_t n = facets_.size() + tri_.size() / 9;
    std::size_t counted = n;
    if (n < 10) {
      for (const auto& f : facets_) { counted += f->GetNumberOfVertices() > 3; }
    }
    if (counted < 10) { return false; }
    if (n >= 8) { return true; }  // with n voxels asked for, one axis at least keeps two slabs
    G4int slabs[3];
    for (int k = 0; k < 3; ++k) {
      const auto of = [k](const G4ThreeVector& v) { return k == 0 ? v.x() : k == 1 ? v.y() : v.z(); };
      std::vector<G4double> at;
      const auto add = [&at](G4double lo, G4double hi) { at.push_back(lo - 1e-8 * mm); at.push_back(hi + 1e-8 * mm); };
      for (const auto& f : facets_) {
        G4double lo = of(f->GetVertex(0)), hi = lo;
        for (int i = 1; i < f->GetNumberOfVertices(); ++i) { lo = std::min(lo, of(f->GetVertex(i))); hi = std::max(hi, of(f->GetVertex(i))); }
        if (f->GetNumberOfVertices() > 3) { lo = std::min(lo, 0.); hi = std::max(hi, 0.); }  // see to_origin_
        add(lo, hi);
      }
      for (std::size_t t = 0; t + 8 < tri_.size(); t += 9) {
        add(std::min({tri_[t + k], tri_[t + 3 + k], tri_[t + 6 + k]}), std::max({tri_[t + k], tri_[t + 3 + k], tri_[t + 6 + k]}));
      }
      std::sort(at.begin(), at.end());
      std::vector<G4double> kept;
      for (const G4double x : at) {
        if (kept.empty() || x - kept.back() > 1e-11 * mm) { kept.push_back(x); }
      }
      slabs[k] = static_cast<G4int>(kept.size()) - 1;
    }
    const G4double all = static_cast<G4double>(slabs[0]) * slabs[1] * slabs[2];
    if (static_cast<G4double>(n) >= all) { return all > 1; }
    const G4double keep = std::pow(static_cast<G4double>(n) / all, 1. / 3.);  // G4Voxelizer::SetReductionRatio
    for (const G4int m : slabs) {
      if (static_cast<G4int>(keep * m) >= 2) { return true; }  // BuildReduceVoxels2: that many slabs, at least one
    }
    return false;
  }

  G4bool cut_ = false;
  /// G4QuadrangularFacet::Extent begins its search for the furthest vertex at 0, so the box of a
  /// quadrangle always reaches to the solid's origin, and with it the box that DistanceToIn(p) goes by.
  G4bool to_origin_ = false;
  std::vector<std::unique_ptr<G4VFacet>> facets_;
  std::vector<G4double> tri_;
  G4double volume_ = 0;
  G4double area_ = 0;
  G4double lo_[3] = {0, 0, 0};
  G4double hi_[3] = {0, 0, 0};
  G4bool closed_ = false;
};
