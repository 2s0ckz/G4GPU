// G4SPSPosDistribution: where the primaries of a G4SingleParticleSource start. 11.1.1's arithmetic in its order, with its draws, so that the same engine gives the same
// points (ref/primaries, tests/test_gps.cu; docs/RISK.md V1201).
#pragma once
#include <cmath>
#include <set>
#include "g4/G4Exception.hh"
#include "g4/G4PhysicalConstants.hh"
#include "g4/G4PhysicalVolumeStore.hh"
#include "g4/G4RunManager.hh"
#include "g4/G4SPSRandomGenerator.hh"

class G4SPSPosDistribution {
 public:
  void SetPosDisType(const G4String& t) { type_ = t; }
  void SetPosDisShape(const G4String& s) { shape_ = s; }
  void SetCentreCoords(const G4ThreeVector& c) { centre_ = c; }
  void SetPosRot1(const G4ThreeVector& r) { rot_x_ = r; Axes(); }
  void SetPosRot2(const G4ThreeVector& r) { rot_y_ = r; Axes(); }
  void SetHalfX(G4double v) { hx_ = v; }
  void SetHalfY(G4double v) { hy_ = v; }
  void SetHalfZ(G4double v) { hz_ = v; }
  void SetRadius(G4double v) { r_ = v; }
  void SetRadius0(G4double v) { r0_ = v; }
  void SetBeamSigmaInR(G4double v) { sx_ = sy_ = v; }
  void SetBeamSigmaInX(G4double v) { sx_ = v; }
  void SetBeamSigmaInY(G4double v) { sy_ = v; }
  void SetParAlpha(G4double v) { alpha_ = v; }
  void SetParTheta(G4double v) { theta_ = v; }
  void SetParPhi(G4double v) { phi_ = v; }
  void SetBiasRndm(G4SPSRandomGenerator* r) { rndm_ = r; }
  void SetVerbosity(G4int) {}
  const G4String& GetPosDisType() const { return type_; }
  const G4String& GetSourcePosType() const { return type_; }
  const G4String& GetPosDisShape() const { return shape_; }
  const G4ThreeVector& GetCentreCoords() const { return centre_; }
  G4double GetHalfX() const { return hx_; }
  G4double GetHalfY() const { return hy_; }
  G4double GetHalfZ() const { return hz_; }
  G4double GetRadius() const { return r_; }
  const G4ThreeVector& GetParticlePos() const { return at_; }
  /// The axes at the last point, along which the angular distribution of a surface goes.
  const G4ThreeVector& GetSideRefVec1() const { return side1_; }
  const G4ThreeVector& GetSideRefVec2() const { return side2_; }
  const G4ThreeVector& GetSideRefVec3() const { return side3_; }

  /// Only points in the physical volume of this name count, "NULL" for no such condition.
  void ConfineSourceToVolume(const G4String& name) {
    volume_ = name;
    confine_ = name != "NULL" && G4PhysicalVolumeStore::GetInstance()->GetVolume(name) != nullptr;
    if (name != "NULL" && !confine_) {
      G4cout << " **** Error: Volume <" << name << "> does not exist **** \n Ignoring confine condition" << G4endl;
      volume_ = "NULL";
    }
  }

  G4ThreeVector GenerateOne() {
    G4ThreeVector p;
    for (int tries = 1;; ++tries) {
      if (type_ == "Point") { p = centre_; }
      else if (type_ == "Beam") { p = InBeam(); }
      else if (type_ == "Plane") { p = InPlane(); }
      else if (type_ == "Surface") { p = OnSurface(); }
      else if (type_ == "Volume") { p = InVolume(); }
      else {
        G4Exception("G4SPSPosDistribution::GenerateOne()", "G4GPS001", JustWarning, "Error: SourcePosType undefined\nGenerating point source\n");
      }
      if (!confine_) { break; }
      const G4String* const here = G4RunManager::GetRunManager()->VolumeNameAt(p);
      if (here != nullptr && *here == volume_) { break; }
      if (tries == 100000) {
        G4Exception("G4SPSPosDistribution::GenerateOne()", "G4GPS001", JustWarning, "LoopCount = 100000\nEither the source distribution >> confinement\n"
                    "or any confining volume may not overlap with\nthe source distribution or any confining volumes\nmay not exist\n\n"
                    "If you have set confine then this will be ignored\nfor this event.\n");
        break;
      }
    }
    at_ = p;
    return p;
  }

 private:
  void Axes() {
    rot_x_ = rot_x_.unit();
    rot_y_ = rot_y_.unit();
    rot_z_ = rot_x_.cross(rot_y_).unit();
    rot_y_ = rot_z_.cross(rot_x_).unit();
  }
  G4ThreeVector Placed(G4double x, G4double y, G4double z) {
    turned_ = G4ThreeVector((x * rot_x_.x()) + (y * rot_y_.x()) + (z * rot_z_.x()), (x * rot_x_.y()) + (y * rot_y_.y()) + (z * rot_z_.y()),
                            (x * rot_x_.z()) + (y * rot_y_.z()) + (z * rot_z_.z()));
    return centre_ + turned_;
  }
  void Sides(const G4ThreeVector& a, const G4ThreeVector& b, const G4ThreeVector& c) { side1_ = a; side2_ = b; side3_ = c; }
  /// The side vectors of a surface whose normal is the direction of the point.
  void SidesOutward(const G4ThreeVector& p) {
    const G4ThreeVector z = p.unit(), x = rot_z_.cross(z), y = x.cross(z);
    Sides(x.unit(), y.unit(), z.unit());
  }
  G4double X(G4double half) { return (rndm_->GenRandX() * 2. * half) - half; }
  G4double Y(G4double half) { return (rndm_->GenRandY() * 2. * half) - half; }
  G4double Z(G4double half) { return (rndm_->GenRandZ() * 2. * half) - half; }
  /// Geant4 prints it for every event.
  void Wrong(const char* what) {
    if (said_.insert(shape_ + what).second) { G4cout << what << " (" << shape_ << "): the source stands at one point" << G4endl; }
  }

  G4ThreeVector InBeam() {
    G4double x, y;
    if (shape_ == "Circle") {
      g4gpu::g4::Draws draw("/gps/pos/radius");
      x = y = r_ + 100.;
      while (std::sqrt((x * x) + (y * y)) > r_) { x = X(r_); y = Y(r_); draw(); }
    } else {
      x = X(hx_);
      y = Y(hy_);
    }
    x += G4RandGauss::shoot(0.0, sx_);
    y += G4RandGauss::shoot(0.0, sy_);
    return Placed(x, y, 0.);
  }

  G4ThreeVector InPlane() {
    G4double x = 0, y = 0;
    g4gpu::g4::Draws draw("/gps/pos/type Plane");
    if (shape_ == "Circle") {
      x = y = r_ + 100.;
      while (std::sqrt((x * x) + (y * y)) > r_) { x = X(r_); y = Y(r_); draw(); }
    } else if (shape_ == "Annulus") {
      x = y = r_ + 100.;
      while (std::sqrt((x * x) + (y * y)) > r_ || std::sqrt((x * x) + (y * y)) < r0_) { x = X(r_); y = Y(r_); draw(); }
    } else if (shape_ == "Ellipse") {
      InEllipse(x, y);
    } else if (shape_ == "Square" || shape_ == "Rectangle") {
      x = X(hx_);
      y = Y(hy_);
    } else {
      Wrong("Shape not one of the plane types");
    }
    const G4ThreeVector p = Placed(x, y, 0.);
    // The normal points to the origin's side.
    const G4ThreeVector &c = centre_, &z = rot_z_;
    const G4bool outward = (c.x() > 0. && z.x() < 0.) || (c.x() < 0. && z.x() > 0.) || (c.y() > 0. && z.y() < 0.) || (c.y() < 0. && z.y() > 0.) ||
                           (c.z() > 0. && z.z() < 0.) || (c.z() < 0. && z.z() > 0.);
    if (outward) { Sides(rot_x_, -rot_y_, -rot_z_); } else { Sides(rot_x_, rot_y_, rot_z_); }
    return p;
  }

  void InEllipse(G4double& x, G4double& y) {
    g4gpu::g4::Draws draw("/gps/pos/halfx, halfy");
    for (G4double e = 20.; e > 1.; draw()) {
      x = X(hx_);
      y = Y(hy_);
      e = ((x * x) / (hx_ * hx_)) + ((y * y) / (hy_ * hy_));
    }
  }

  G4ThreeVector OnSurface() {
    G4double x = 0, y = 0, z = 0;
    if (shape_ == "Sphere") {
      const G4double theta = std::acos(1. - 2. * rndm_->GenRandPosTheta());
      const G4double phi = rndm_->GenRandPosPhi() * 2. * pi;
      x = r_ * std::sin(theta) * std::cos(phi);
      y = r_ * std::sin(theta) * std::sin(phi);
      z = r_ * std::cos(theta);
      SidesOutward(G4ThreeVector(x, y, z));
    } else if (shape_ == "Ellipsoid") {
      OnEllipsoid(x, y, z);
    } else if (shape_ == "Cylinder") {
      const G4double top = pi * r_ * r_, side = 2. * pi * r_ * 2. * hz_, all = top + top + side;
      const G4double p1 = top / all, p2 = top / all, t = G4UniformRand();
      if (t <= p1 + p2) {
        const G4bool above = t <= p1;
        z = above ? hz_ : -hz_;
        x = y = r_ + 100.;
        g4gpu::g4::Draws draw("/gps/pos/radius");
        while (((x * x) + (y * y)) > (r_ * r_)) { x = X(r_); y = Y(r_); draw(); }
        if (above) { Sides(rot_x_, rot_y_, rot_z_); } else { Sides(rot_x_, -rot_y_, -rot_z_); }
      } else {
        const G4double a = rndm_->GenRandPosPhi() * 2. * pi;
        x = r_ * std::cos(a);
        y = r_ * std::sin(a);
        z = Z(hz_);
        SidesOutward(G4ThreeVector(x, y, 0.));
      }
    } else if (shape_ == "EllipticCylinder") {
      const G4double top = pi * hx_ * hy_, h = ((hx_ - hy_) * (hx_ - hy_)) / ((hx_ + hy_) * (hx_ + hy_));
      const G4double side = 2 * hz_ * pi * (hx_ + hy_) * (1 + (3 * h) / (10 + std::sqrt(4 - 3 * h))), all = top + top + side;
      const G4double p1 = top / all, p2 = top / all, t = G4UniformRand();
      if (t <= p1 + p2) {
        z = t <= p1 ? hz_ : -hz_;
        InEllipse(x, y);
      } else {
        const G4double a = rndm_->GenRandPosPhi() * 2. * pi;
        x = hx_ * std::cos(a);
        y = hy_ * std::sin(a);
        z = Z(hz_);
      }
      SidesOutward(G4ThreeVector(x, y, z));  // also on the two ends, as in 11.1.1
    } else if (shape_ == "Para") {
      OnPara(x, y, z);
    } else {
      Wrong("Shape not one of the surface types");
    }
    return Placed(x, y, z);
  }

  void OnEllipsoid(G4double& x, G4double& y, G4double& z) {
    const G4double xx = hx_ * hx_, yy = hy_ * hy_, zz = hz_ * hz_;
    const G4double all = pi / xx + pi / yy + twopi / zz;
    G4double theta = rndm_->GenRandPosTheta(), phi = rndm_->GenRandPosPhi();
    theta = std::acos(1. - 2. * theta);
    G4double lo = 0., hi = twopi;
    while (hi - lo > 0.) {
      const G4double mid = (hi + lo) / 2.;
      G4double part = (1. / xx) * (mid / 2. + std::sin(2 * mid) / 4.) + (1. / yy) * (mid / 2. - std::sin(2 * mid) / 4.) + mid / zz;
      part = part / all;
      if (part > phi) { hi = mid; }
      if (part < phi) { lo = mid; }
      if (std::fabs(part - phi) <= 0.00001) {
        lo = hi + 1;
        phi = mid;
      }
    }
    x = std::sin(theta) * std::cos(phi);
    y = std::sin(theta) * std::sin(phi);
    z = std::cos(theta);
    const G4double y_x = y / x, z_x = z / x, x_y = x / y, z_y = z / y, x_z = x / z, y_z = y / z;
    x = std::sqrt(1. / (1. / xx + (y_x * y_x) / yy + (z_x * z_x) / zz));
    y = std::sqrt(1. / ((x_y * x_y) / xx + 1. / yy + (z_y * z_y) / zz));
    z = std::sqrt(1. / ((x_z * x_z) / xx + (y_z * y_z) / yy + 1. / zz));
    if (G4UniformRand() > 0.5) { x = -x; }
    if (G4UniformRand() > 0.5) { y = -y; }
    if (G4UniformRand() > 0.5) { z = -z; }
    SidesOutward(G4ThreeVector(x, y, z));
  }

  void OnPara(G4double& x, G4double& y, G4double& z) {
    const G4double t = G4UniformRand();
    const G4double ax = hy_ * hz_ * 4., ay = hx_ * hz_ * 4., az = hx_ * hy_ * 4., all = 2 * (ax + ay + az);
    G4double up[6];
    up[0] = ax / all;
    up[1] = up[0] + ax / all;
    up[2] = up[1] + ay / all;
    up[3] = up[2] + ay / all;
    up[4] = up[3] + az / all;
    up[5] = up[4] + az / all;
    x = X(hx_);
    y = Y(hy_);
    z = Z(hz_);
    const G4double tt = std::tan(theta_), ta = std::tan(alpha_), cp = std::cos(phi_), sp = std::sin(phi_);
    const G4ThreeVector slant(hz_ * tt * cp, hz_ * tt * sp, hz_ / cp);
    if (t < up[1]) {
      const G4bool plus = t < up[0];
      x = (plus ? hx_ : -hx_) + z * tt * cp + y * ta;
      y = y + z * tt * sp;
      const G4ThreeVector a = slant.unit(), b = G4ThreeVector(hy_ * ta, plus ? -hy_ : hy_, 0.0).unit();
      Sides(a.unit(), b.unit(), a.cross(b).unit());
    } else if (t < up[3]) {
      const G4bool plus = t < up[2];
      x = plus ? x + z * tt * cp + hy_ * ta : x + z * tt * cp - hy_ * ta;
      y = (plus ? hy_ : -hy_) + z * tt * sp;
      const G4ThreeVector b = slant.unit(), a = rot_y_.cross(b), c = a.cross(b);
      if (plus) { Sides(a.unit(), -b.unit(), -c.unit()); } else { Sides(a.unit(), b.unit(), c.unit()); }
    } else if (t < up[4]) {
      z = hz_;
      y = y + hz_ * sp * tt;
      x = x + hz_ * cp * tt + y * ta;
      Sides(rot_x_, rot_y_, rot_z_);
    } else if (t < up[5]) {
      z = -hz_;
      y = y - hz_ * sp * tt;
      x = x - hz_ * cp * tt + y * ta;
      Sides(rot_x_, -rot_y_, -rot_z_);
    } else {
      G4cout << "Error: testrand out of range" << G4endl;
    }
  }

  G4ThreeVector InVolume() {
    G4double x = 0, y = 0, z = 0;
    g4gpu::g4::Draws draw("/gps/pos/type Volume");
    if (shape_ == "Sphere") {
      x = y = z = r_ * 2.;
      while (((x * x) + (y * y) + (z * z)) > (r_ * r_)) { x = X(r_); y = Y(r_); z = Z(r_); draw(); }
    } else if (shape_ == "Ellipsoid") {
      for (G4double e = 100.; e > 1.; draw()) {
        x = X(hx_); y = Y(hy_); z = Z(hz_);
        e = ((x * x) / (hx_ * hx_)) + ((y * y) / (hy_ * hy_)) + ((z * z) / (hz_ * hz_));
      }
    } else if (shape_ == "Cylinder") {
      x = y = r_ * 2.;
      while (((x * x) + (y * y)) > (r_ * r_)) { x = X(r_); y = Y(r_); z = Z(hz_); draw(); }
    } else if (shape_ == "EllipticCylinder") {
      for (G4double e = 20.; e > 1.; draw()) {
        x = X(hx_); y = Y(hy_); z = Z(hz_);
        e = ((x * x) / (hx_ * hx_)) + ((y * y) / (hy_ * hy_));
      }
    } else if (shape_ == "Para") {
      x = X(hx_); y = Y(hy_); z = Z(hz_);
      x = x + z * std::tan(theta_) * std::cos(phi_) + y * std::tan(alpha_);
      y = y + z * std::tan(theta_) * std::sin(phi_);
    } else {
      Wrong("Error: Volume Shape does not exist");
    }
    const G4ThreeVector p = Placed(x, y, z);
    SidesOutward(turned_);
    return p;
  }

  G4String type_ = "Point", shape_ = "NULL", volume_ = "NULL";
  G4bool confine_ = false;
  G4ThreeVector centre_, at_, turned_;
  G4ThreeVector rot_x_{1, 0, 0}, rot_y_{0, 1, 0}, rot_z_{0, 0, 1}, side1_{1, 0, 0}, side2_{0, 1, 0}, side3_{0, 0, 1};
  G4double hx_ = 0, hy_ = 0, hz_ = 0, r_ = 0, r0_ = 0, sx_ = 0, sy_ = 0, alpha_ = 0, theta_ = 0, phi_ = 0;
  G4SPSRandomGenerator* rndm_ = nullptr;
  std::set<G4String> said_;
};
