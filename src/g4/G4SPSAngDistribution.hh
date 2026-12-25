// G4SPSAngDistribution: the directions of a G4SingleParticleSource. 11.1.1's arithmetic in its order, with its draws (docs/RISK.md V1201).
#pragma once
#include <cmath>
#include <vector>
#include "g4/G4PhysicsFreeVector.hh"
#include "g4/G4SPSPosDistribution.hh"

namespace g4gpu::g4 {

/// The cumulative histogram of @p h, bin by bin, as 11.1.1 makes it of what /gps/hist/point gave.
inline G4PhysicsFreeVector Cumulative(const G4PhysicsFreeVector& h, const char* what) {
  if (h.GetVectorLength() == 0) { Refuse(what, "The histogram has no points: give them with /gps/hist/point after the type of the distribution."); }
  std::vector<G4double> sum(h.GetVectorLength());
  sum[0] = h(0);
  for (std::size_t i = 1; i < sum.size(); ++i) { sum[i] = h(i) + sum[i - 1]; }
  G4PhysicsFreeVector c;
  const G4double all = sum.back();
  for (std::size_t i = 0; i < sum.size(); ++i) { c.InsertValues(h.GetLowEdgeEnergy(i), sum[i] / all); }
  return c;
}

}  // namespace g4gpu::g4

using G4ParticleMomentum = G4ThreeVector;

class G4SPSAngDistribution {
 public:
  void SetAngDistType(const G4String& t) {
    if (t != "iso" && t != "cos" && t != "user" && t != "planar" && t != "beam1d" && t != "beam2d" && t != "focused") {
      G4cout << "Error, distribution must be iso, cos, planar, beam1d, beam2d, focused or user" << G4endl;
    } else {
      type_ = t;
    }
    if (type_ == "cos") { max_theta_ = pi / 2.; }
    if (type_ == "user") {
      ReSetHist("theta");
      ReSetHist("phi");
    }
  }
  void DefineAngRefAxes(const G4String& which, const G4ThreeVector& v) {
    if (which == "angref1") { ref1_ = v.unit(); } else if (which == "angref2") { ref2_ = v.unit(); }
    ref3_ = ref1_.cross(ref2_);
    ref2_ = ref3_.cross(ref1_);
    user_axes_ = true;
  }
  void SetMinTheta(G4double v) { min_theta_ = v; }
  void SetMaxTheta(G4double v) { max_theta_ = v; }
  void SetMinPhi(G4double v) { min_phi_ = v; }
  void SetMaxPhi(G4double v) { max_phi_ = v; }
  void SetBeamSigmaInAngR(G4double v) { sr_ = v; }
  void SetBeamSigmaInAngX(G4double v) { sx_ = v; }
  void SetBeamSigmaInAngY(G4double v) { sy_ = v; }
  void UserDefAngTheta(const G4ThreeVector& p) {
    has_theta_ = true;
    theta_.InsertValues(p.x(), p.y());
  }
  void UserDefAngPhi(const G4ThreeVector& p) {
    has_phi_ = true;
    phi_.InsertValues(p.x(), p.y());
  }
  void SetFocusPoint(const G4ThreeVector& p) { focus_ = p; }
  void SetParticleMomentumDirection(const G4ParticleMomentum& d) { direction_ = d.unit(); }
  void SetUseUserAngAxis(G4bool b) { user_axes_ = b; }
  void SetUserWRTSurface(G4bool b) { on_surface_ = b; }
  void SetPosDistribution(G4SPSPosDistribution* p) { pos_ = p; }
  void SetBiasRndm(G4SPSRandomGenerator* r) { rndm_ = r; }
  void SetVerbosity(G4int) {}
  G4String GetDistType() const { return type_; }
  G4double GetMinTheta() const { return min_theta_; }
  G4double GetMaxTheta() const { return max_theta_; }
  G4double GetMinPhi() const { return min_phi_; }
  G4double GetMaxPhi() const { return max_phi_; }
  G4ThreeVector GetDirection() const { return direction_; }
  /// Points that are given after the first event change nothing until the histogram is reset, as in 11.1.1.
  void ReSetHist(const G4String& which) {
    if (which == "theta") { theta_ = theta_sum_ = G4PhysicsFreeVector(); }
    else if (which == "phi") { phi_ = phi_sum_ = G4PhysicsFreeVector(); }
    else { G4cout << "Error, histtype not accepted " << G4endl; }
  }

  G4ParticleMomentum GenerateOne() {
    if (type_ == "iso" || type_ == "cos") { return Wide(type_ == "cos"); }
    if (type_ == "beam1d" || type_ == "beam2d") { return Beam(); }
    if (type_ == "user") { return User(); }
    if (type_ == "focused") { return (focus_ - pos_->GetParticlePos()).unit(); }
    return direction_;
  }

 private:
  static G4ThreeVector Inward(G4double sin_theta, G4double cos_theta, G4double phi) {
    return G4ThreeVector(-sin_theta * std::cos(phi), -sin_theta * std::sin(phi), -cos_theta);
  }
  static G4ThreeVector Along(const G4ThreeVector& p, const G4ThreeVector& a, const G4ThreeVector& b, const G4ThreeVector& c) {
    return G4ThreeVector((p.x() * a.x()) + (p.y() * b.x()) + (p.z() * c.x()), (p.x() * a.y()) + (p.y() * b.y()) + (p.z() * c.y()),
                         (p.x() * a.z()) + (p.y() * b.z()) + (p.z() * c.z()));
  }
  G4ThreeVector AlongRef(const G4ThreeVector& p) const { return Along(p, ref1_, ref2_, ref3_); }
  G4ThreeVector AlongSide(const G4ThreeVector& p) const { return Along(p, pos_->GetSideRefVec1(), pos_->GetSideRefVec2(), pos_->GetSideRefVec3()); }
  /// CLHEP's unit() multiplies by 1/length, this source divides: the last digit differs.
  static G4ThreeVector Normalised(const G4ThreeVector& v) {
    const G4double l = std::sqrt((v.x() * v.x()) + (v.y() * v.y()) + (v.z() * v.z()));
    return G4ThreeVector(v.x() / l, v.y() / l, v.z() / l);
  }

  G4ThreeVector Beam() {
    G4double theta, phi;
    if (type_ == "beam1d") {
      theta = G4RandGauss::shoot(0.0, sr_);
      phi = twopi * G4UniformRand();
    } else {
      const G4double x = G4RandGauss::shoot(0.0, sx_), y = G4RandGauss::shoot(0.0, sy_);
      theta = std::sqrt(x * x + y * y);
      phi = theta != 0. ? std::acos(x / theta) : 0.;
      if (theta != 0. && y < 0.) { phi = -phi; }
    }
    const G4ThreeVector p = Inward(std::sin(theta), std::cos(theta), phi);
    return user_axes_ ? Normalised(AlongRef(p)) : p;
  }

  G4ThreeVector Wide(G4bool cosine_law) {
    G4double s, c;
    const G4double r = rndm_->GenRandTheta();
    if (cosine_law) {
      const G4double lo = std::sin(min_theta_) * std::sin(min_theta_);
      s = std::sqrt(r * (std::sin(max_theta_) * std::sin(max_theta_) - lo) + lo);
      c = std::sqrt(1. - s * s);
    } else {
      c = std::cos(min_theta_) - r * (std::cos(min_theta_) - std::cos(max_theta_));
      s = std::sqrt(1. - c * c);
    }
    const G4ThreeVector p = Inward(s, c, min_phi_ + (max_phi_ - min_phi_) * rndm_->GenRandPhi());
    const G4bool free = pos_->GetSourcePosType() == "Point" || pos_->GetSourcePosType() == "Volume";
    return Normalised(user_axes_ ? AlongRef(p) : free ? p : AlongSide(p));
  }

  G4ThreeVector User() {
    if (!has_theta_ && !has_phi_) { g4gpu::g4::Refuse("/gps/ang/type user without a histogram", "Give one with /gps/hist/type theta or phi and /gps/hist/point."); }
    g4gpu::g4::Draws draw("the angles of /gps/ang/type user, mintheta, maxtheta, minphi, maxphi");
    G4double theta = 10., phi = 10.;
    while (theta > max_theta_ || theta < min_theta_) {
      theta = has_theta_ ? Drawn(theta_, theta_sum_, "/gps/hist/type theta") : std::acos(1. - (2. * rndm_->GenRandTheta()));
      draw();
    }
    while (phi > max_phi_ || phi < min_phi_) {
      phi = has_phi_ ? Drawn(phi_, phi_sum_, "/gps/hist/type phi") : twopi * rndm_->GenRandPhi();
      draw();
    }
    const G4ThreeVector p(-std::sin(theta) * std::cos(phi), -std::sin(theta) * std::sin(phi), -std::cos(theta));
    if (on_surface_) { return Normalised(AlongSide(Normalised(p))); }
    return Normalised(user_axes_ ? AlongRef(p) : p);
  }
  static G4double Drawn(const G4PhysicsFreeVector& h, G4PhysicsFreeVector& sum, const char* what) {
    if (sum.GetVectorLength() == 0) { sum = g4gpu::g4::Cumulative(h, what); }
    return sum.GetEnergy(G4UniformRand());
  }

  G4String type_ = "planar";
  G4ThreeVector direction_{0, 0, -1}, focus_, ref1_{1, 0, 0}, ref2_{0, 1, 0}, ref3_{0, 0, 1};
  G4double min_theta_ = 0, max_theta_ = pi, min_phi_ = 0, max_phi_ = twopi, sr_ = 0, sx_ = 0, sy_ = 0;
  G4bool has_theta_ = false, has_phi_ = false, on_surface_ = true, user_axes_ = false;
  G4PhysicsFreeVector theta_, theta_sum_, phi_, phi_sum_;
  G4SPSPosDistribution* pos_ = nullptr;
  G4SPSRandomGenerator* rndm_ = nullptr;
};
