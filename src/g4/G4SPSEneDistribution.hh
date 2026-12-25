// G4SPSEneDistribution: the energies of a G4SingleParticleSource. 11.1.1's arithmetic in its order, with its draws, its constants and its mistakes (docs/RISK.md V1201).
//
// `now_` is what 11.1.1 keeps for each thread: the limits and slopes that the present draw goes by. An event starts from the values that were set.
#pragma once
#include <cmath>
#include <fstream>
#include <vector>
#include "g4/G4ParticleGun.hh"
#include "g4/G4PhysicsFreeVector.hh"
#include "g4/G4SPSAngDistribution.hh"
#include "g4/G4SPSRandomGenerator.hh"
#include "g4/G4UnitsTable.hh"

namespace g4gpu::g4 {

/// G4DataInterpolation's cubic spline with the first derivatives 0 at both ends.
class Spline {
 public:
  Spline(std::vector<G4double> x, std::vector<G4double> y) : x_(std::move(x)), y_(std::move(y)), second_(x_.size()) {
    const std::size_t n = x_.size();
    std::vector<G4double> u(n);
    second_[0] = -0.5;
    u[0] = (3.0 / (x_[1] - x_[0])) * ((y_[1] - y_[0]) / (x_[1] - x_[0]) - 0.);
    for (std::size_t i = 1; i + 1 < n; ++i) {
      const G4double sig = (x_[i] - x_[i - 1]) / (x_[i + 1] - x_[i - 1]), p = sig * second_[i - 1] + 2.0;
      second_[i] = (sig - 1.0) / p;
      u[i] = (y_[i + 1] - y_[i]) / (x_[i + 1] - x_[i]) - (y_[i] - y_[i - 1]) / (x_[i] - x_[i - 1]);
      u[i] = (6.0 * u[i] / (x_[i + 1] - x_[i - 1]) - sig * u[i - 1]) / p;
    }
    const G4double un = (3.0 / (x_[n - 1] - x_[n - 2])) * (0. - (y_[n - 1] - y_[n - 2]) / (x_[n - 1] - x_[n - 2]));
    second_[n - 1] = (un - 0.5 * u[n - 2]) / (0.5 * second_[n - 2] + 1.0);
    for (std::size_t k = n - 1; k-- > 0;) { second_[k] = second_[k] * second_[k + 1] + u[k]; }
  }
  G4double operator()(G4double x) const {
    std::size_t lo = 0, hi = x_.size() - 1;
    while (hi - lo > 1) {
      const std::size_t k = (hi + lo) >> 1;
      if (x_[k] > x) { hi = k; } else { lo = k; }
    }
    const G4double d = x_[hi] - x_[lo];
    if (d == 0) { G4Exception("G4DataInterpolation::CubicSplineInterpolation()", "Error", FatalException, "Bad fArgument input !"); }
    const G4double a = (x_[hi] - x) / d, b = (x - x_[lo]) / d;
    return a * y_[lo] + b * y_[hi] + ((a * a * a - a) * second_[lo] + (b * b * b - b) * second_[hi]) * d * d / 6.0;
  }

 private:
  std::vector<G4double> x_, y_, second_;
};

}  // namespace g4gpu::g4

class G4SPSEneDistribution {
 public:
  static constexpr const char* kNoEpn = "The first event with it ends 11.1.1 as well (it locks one mutex twice). Give the energies of the whole nucleus with User or Arb.";
  void SetEnergyDisType(const G4String& t) {
    type_ = t;
    if (t == "User") { user_ = user_sum_ = G4PhysicsFreeVector(); }
    if (t == "Arb") { arb_ = arb_sum_ = G4PhysicsFreeVector(); }
    if (t == "Epn") { g4gpu::g4::Refuse("the energy distribution Epn", kNoEpn); }
  }
  const G4String& GetEnergyDisType() const { return type_; }
  void SetEmin(G4double v) { set_.emin = now_.emin = v; }
  void SetEmax(G4double v) { set_.emax = now_.emax = v; }
  void SetMonoEnergy(G4double v) { mono_ = v; }
  void SetBeamSigmaInE(G4double v) { sigma_ = v; }
  void SetAlpha(G4double v) { set_.alpha = now_.alpha = v; }
  void SetTemp(G4double v) { temp_ = v; }
  void SetEzero(G4double v) { set_.ezero = now_.ezero = v; }
  void SetGradient(G4double v) { set_.grad = now_.grad = v; }
  void SetInterCept(G4double v) { set_.cept = now_.cept = v; }
  /// The energies come from this power law, whatever the type, and the weight makes up for it.
  void SetBiasAlpha(G4double v) {
    bias_alpha_ = v;
    biased_ = true;
  }
  /// Energies between the first and the last point of the spectrum of /gps/hist/type arb, with the spectrum as their weight.
  void ApplyEnergyWeight(G4bool b) { weigh_ = b; }
  G4bool IfApplyEnergyWeight() const { return weigh_; }
  G4double GetWeight() const { return weight_; }
  G4double GetArbEneWeight(G4double e) const {
    if (arb_sum_.GetVectorLength() == 0) { g4gpu::g4::Refuse("an energy weight without a spectrum", "Give the points with /gps/hist/type arb and /gps/hist/point, and /gps/hist/inter after them."); }
    const std::size_t i = arb_sum_.FindBin(e) + 1;
    if (inter_ == "Lin") { return e * a_[i] + b_[i]; }
    if (inter_ == "Log") { return b_[i] * std::pow(e, a_[i]); }
    if (inter_ == "Exp") { return b_[i] * std::exp(-e / a_[i]); }
    return i < inverse_.size() ? inverse_[i](e) : 0.;  // of the spline that turns a number into an energy: so in 11.1.1
  }
  /// The spectrum itself. For the types that have no formula here 11.1.1 prints an error for each primary and takes 1.
  G4double GetProbability(G4double e) {
    G4double p = 1.;
    if (type_ == "Lin") {
      if (norm_ == 1.) { norm_ = 0.5 * now_.grad * now_.emax * now_.emax + now_.cept * now_.emax - 0.5 * now_.grad * now_.emin * now_.emin - now_.cept * now_.emin; }
      p = now_.cept + now_.grad * e;
      p /= norm_;
    } else if (type_ == "Pow") {
      if (norm_ == 1.) {
        if (set_.alpha != -1.) {
          const G4double lo = std::pow(now_.emin, now_.alpha + 1), hi = std::pow(now_.emax, now_.alpha + 1);
          norm_ = 1. / (1. + set_.alpha) * (hi - lo);
        } else {
          norm_ = std::log(now_.emax) - std::log(now_.emin);
        }
      }
      p = std::pow(e, now_.alpha) / norm_;
    } else if (type_ == "Exp") {
      // The second exponent has the wrong sign in 11.1.1, so that these weights are too small by one factor (docs/RISK.md V1202).
      if (norm_ == 1.) { norm_ = -now_.ezero * (std::exp(-now_.emax / now_.ezero) - std::exp(now_.emin / now_.ezero)); }
      p = std::exp(-e / now_.ezero);
      p /= norm_;
    } else if (type_ == "Arb") {
      p = arb_.Value(e);
      if (p <= 0.) {
        G4cout << " Warning:G4SPSEneDistribution::GetProbability: prob<= 0. " << p << " " << e << G4endl;
        p = 1e-30;
      }
    } else if (!no_formula_said_) {
      G4cout << "/gps/ene/biasAlpha: no formula for the type " << type_ << ", so the weights are those of an even spectrum, as in 11.1.1" << G4endl;
      no_formula_said_ = true;
    }
    return p;
  }
  G4double GetEmin() const { return now_.emin; }
  G4double GetEmax() const { return now_.emax; }
  G4double GetArbEmin() const { return arb_min_; }
  G4double GetArbEmax() const { return arb_max_; }
  G4double GetMonoEnergy() const { return mono_; }
  G4double GetSE() const { return sigma_; }
  G4double Getalpha() const { return now_.alpha; }
  G4double GetEzero() const { return now_.ezero; }
  G4double GetTemp() const { return temp_; }
  G4double Getgrad() const { return now_.grad; }
  G4double Getcept() const { return now_.cept; }
  const G4String& GetIntType() const { return inter_; }
  G4PhysicsFreeVector GetUserDefinedEnergyHisto() const { return user_; }
  G4PhysicsFreeVector GetArbEnergyHisto() const { return arb_; }
  void SetBiasRndm(G4SPSRandomGenerator* r) { rndm_ = r; }
  void SetVerbosity(G4int) {}

  void UserEnergyHisto(const G4ThreeVector& p) {
    user_.InsertValues(p.x(), p.y());
    SetEmax(p.x());
  }
  void ArbEnergyHisto(const G4ThreeVector& p) { arb_.InsertValues(p.x(), p.y()); }
  void ArbEnergyHistoFile(const G4String& name) {
    std::ifstream in(name);
    if (!in) { G4Exception("G4SPSEneDistribution::ArbEnergyHistoFile", "Event0301", FatalException, "Unable to open the histo ASCII file"); }
    for (G4double e, v; in >> e >> v;) { arb_.InsertValues(e, v); }
  }
  void InputEnergySpectra(G4bool energy) { of_energy_ = energy; }          ///< false: the points are momenta
  void InputDifferentialSpectra(G4bool diff) { differential_ = diff; }    ///< false: they are integrals from the point up
  void ReSetHist(const G4String& which) {
    if (which == "energy") {
      user_ = user_sum_ = G4PhysicsFreeVector();
      set_.emin = 0.;
      set_.emax = 1e30;
    } else if (which == "arb") {
      arb_ = arb_sum_ = G4PhysicsFreeVector();
    } else {
      G4cout << "Error, histtype not accepted " << G4endl;
    }
  }

  /// The table of a spectrum that is not drawn from directly. The first event makes those of Bbody and CPow itself.
  void Calculate() {
    if (type_ == "Cdg") { Cosmic(); }
    if (type_ == "Bbody") {
      const G4double k = 8.6181e-11, h = 4.1362e-21, c = 3e8, h2 = h * h, c2 = c * c;
      Table(black_, [&](G4double e) { return (2. * std::pow(e, 2.)) / (h2 * c2 * (std::exp(e / (k * temp_)) - 1.)); });
    }
    if (type_ == "CPow") {
      set_.alpha = now_.alpha;
      set_.ezero = now_.ezero;
      Table(cut_power_, [&](G4double e) { return std::pow(e, set_.alpha) * std::exp(-e / set_.ezero); });
    }
  }

  /// Between the points that /gps/hist/point gave: straight lines, power laws, exponentials or a spline.
  void ArbInterpolate(const G4String& how) {
    inter_ = how;
    if (arb_.GetVectorLength() < 2) { g4gpu::g4::Refuse("/gps/hist/inter", "A spectrum needs two points at least, given before it."); }
    arb_max_ = arb_.GetMaxEnergy();
    arb_min_ = arb_.Energy(0);
    std::size_t n = arb_.GetVectorLength();
    std::vector<G4double> x(n), y(n);
    for (std::size_t i = 0; i < n; ++i) {
      x[i] = arb_.GetLowEdgeEnergy(i);
      y[i] = arb_(i);
    }
    if (!differential_) {
      for (std::size_t i = 0; i + 1 < n; ++i) { y[i] = (y[i] - y[i + 1]) / (x[i + 1] - x[i]); }
      --n;
    }
    if (!of_energy_) {
      if (particle_ == nullptr) { G4Exception("G4SPSEneDistribution::ArbInterpolate", "Event0302", FatalException, "Error: particle not defined"); }
      const G4double m = particle_->GetPDGMass();
      for (std::size_t i = 0; i < n; ++i) {
        const G4double total = std::sqrt((x[i] * x[i]) + (m * m));
        y[i] = y[i] * x[i] / total;
        x[i] = total - m;
      }
    }
    std::vector<G4double> area(n, 0.);
    a_.assign(n + 1, 0.);
    b_.assign(n + 1, 0.);
    if (how == "Lin") {
      for (std::size_t i = 1; i < n; ++i) {
        a_[i] = (y[i] - y[i - 1]) / (x[i] - x[i - 1]);
        b_[i] = a_[i] != 0. ? y[i] - (a_[i] * x[i]) : y[i];
        area[i] = ((a_[i] / 2) * (x[i] * x[i] - x[i - 1] * x[i - 1]) + b_[i] * (x[i] - x[i - 1]));
      }
    } else if (how == "Log") {
      G4bool said = false;
      for (std::size_t i = 0; i < n; ++i) {
        if ((x[i] <= 0. || y[i] <= 0.) && !said) {
          G4cout << "You should not use log interpolation with points <= 0.\nThese will be changed to 1e-20, which may cause problems" << G4endl;
          said = true;
        }
        if (x[i] <= 0.) { x[i] = 1e-20; }
        if (y[i] <= 0.) { y[i] = 1e-20; }
      }
      for (std::size_t i = 1; i < n; ++i) {
        a_[i] = (std::log10(y[i]) - std::log10(y[i - 1])) / (std::log10(x[i]) - std::log10(x[i - 1]));
        b_[i] = y[i] / (std::pow(x[i], a_[i]));
        const G4double p = a_[i] + 1;
        area[i] = p == 0. ? b_[i] * (std::log(x[i]) - std::log(x[i - 1])) : (b_[i] / p) * (std::pow(x[i], p) - std::pow(x[i - 1], p));
      }
    } else if (how == "Exp") {
      for (std::size_t i = 1; i < n; ++i) {
        const G4double d = std::log(y[i]) - std::log(y[i - 1]);
        if (d > 0. || d < 0.) {
          a_[i] = -(x[i] - x[i - 1]) / d;
          b_[i] = y[i] / (std::exp(-x[i] / a_[i]));
          area[i] = -(b_[i] * a_[i]) * (std::exp(-x[i] / a_[i]) - std::exp(-x[i - 1] / a_[i]));
        } else {
          G4Exception("G4SPSEneDistribution::ExpInterpolation", "Event0302", JustWarning, "Flat line segment: problem, setting to zero parameters.");
        }
      }
    } else if (how == "Spline") {
      const g4gpu::g4::Spline through(std::vector<G4double>(x.begin(), x.begin() + n), std::vector<G4double>(y.begin(), y.begin() + n));
      inverse_.assign(1, g4gpu::g4::Spline({0., 1.}, {0., 0.}));
      for (std::size_t i = 1; i < n; ++i) {
        const G4double de = (x[i] - x[i - 1]) / 100.;
        std::vector<G4double> e(101), p(101);
        for (int k = 0; k < 101; ++k) {
          e[k] = x[i - 1] + de * k;
          p[k] = through(e[k]);
          if (p[k] < 0.) {
            G4ExceptionDescription why;
            why << "Warning: G4DataInterpolation returns value < 0  " << p[k] << " " << e[k] << G4endl;
            G4Exception("G4SPSEneDistribution::SplineInterpolation", "Event0303", FatalException, why);
          }
          area[i] += p[k] * de;
        }
        // The sum stops at the last but one, whose follower stays the bare value: so in 11.1.1.
        p[0] = p[0] / (area[i] / de);
        for (int k = 1; k < 100; ++k) { p[k] = p[k - 1] + p[k] / (area[i] / de); }
        inverse_.emplace_back(p, e);
      }
    }
    G4double sum = 0.;
    std::vector<G4double> up_to(n, 0.);
    for (std::size_t i = 1; i < n; ++i) {
      up_to[i] = up_to[i - 1] + area[i];
      sum = sum + area[i];
    }
    for (std::size_t i = 0; i < n; ++i) { arb_sum_.InsertValues(x[i], up_to[i] / sum); }
    arb_.ScaleVector(1., 1. / sum);
  }

  G4double GenerateOne(G4ParticleDefinition* particle) {
    particle_ = particle;
    now_ = set_;
    if (weigh_) {
      now_.emax = arb_max_;
      now_.emin = arb_min_;
    }
    energy_ = -1;
    weight_ = 1.;
    if (type_ == "Mono" && (mono_ > set_.emax || mono_ < set_.emin)) {
      if (!said_) {  // Geant4 says it for every primary
        G4ExceptionDescription why;
        why << "MonoEnergy " << G4BestUnit(mono_, "Energy") << " is outside of [Emin,Emax] = [" << G4BestUnit(set_.emin, "Energy") << ", " << G4BestUnit(set_.emax, "Energy")
            << ". MonoEnergy is used anyway.";
        G4Exception("G4SPSEneDistribution::GenerateOne()", "GPS0001", JustWarning, why);
        said_ = true;
      }
      return mono_;
    }
    g4gpu::g4::Draws draw("the energies of /gps/ene, min and max");
    const G4bool arb = type_ == "Arb";
    while (arb ? (energy_ < arb_min_ || energy_ > arb_max_) : (energy_ < now_.emin || energy_ > now_.emax)) {
      if (biased_) { BiasedPower(rndm_->GenRandEnergy()); }
      else if (type_ == "Mono") { energy_ = mono_; }
      else if (type_ == "Lin") { Linear(rndm_->GenRandEnergy()); }
      else if (type_ == "Pow") { Power(rndm_->GenRandEnergy()); }
      else if (type_ == "Exp") { Exponential(rndm_->GenRandEnergy()); }
      else if (type_ == "CPow") { FromTable(cut_power_); }
      else if (type_ == "Bbody") { FromTable(black_); }
      else if (type_ == "Gauss") {
        const G4double e = G4RandGauss::shoot(mono_, sigma_);
        energy_ = e < 0 ? 0. : e;
      }
      else if (type_ == "Brem") { Brems(); }
      else if (type_ == "Cdg") { FromCosmic(); }
      else if (type_ == "User") {
        if (user_sum_.GetVectorLength() == 0) { user_sum_ = UserSum(); }
        energy_ = user_sum_.GetEnergy(rndm_->GenRandEnergy());
      }
      else if (arb) { FromPoints(); }
      else { g4gpu::g4::Refuse(("the energy distribution " + type_).c_str(), "Mono, Lin, Pow, Exp, CPow, Gauss, Brem, Bbody, Cdg, User and Arb are known."); }
      draw();
    }
    return energy_;
  }

 private:
  struct Shape {
    G4double emin = 0., emax = 1.e30, alpha = 0., ezero = 0., grad = 0., cept = 0.;
  };
  struct Tabulated {
    std::vector<G4double> x, sum;
  };

  void Linear(G4double r) {
    G4double b = (now_.grad / 2.) * (std::pow(now_.emax, 2.) - std::pow(now_.emin, 2.)) + now_.cept * (now_.emax - now_.emin);
    b = b * r;
    b = b + (now_.grad / 2.) * std::pow(now_.emin, 2.) + now_.cept * now_.emin;
    b = -b;
    if (now_.grad != 0.) {
      const G4double s = std::sqrt(std::pow(now_.cept, 2.) - 4 * (now_.grad / 2.) * (b));
      for (const G4double root : {(-now_.cept + s) / (2. * (now_.grad / 2.)), (-now_.cept - s) / (2. * (now_.grad / 2.))}) {
        if (root > now_.emin && root < now_.emax) { energy_ = root; }
      }
    } else {
      energy_ = b / now_.cept;
    }
    if (energy_ < 0.) { energy_ = -energy_; }
  }
  void Power(G4double r) {
    const G4double p = now_.alpha + 1;
    if (now_.alpha != -1.) {
      const G4double lo = std::pow(now_.emin, p), hi = std::pow(now_.emax, p);
      energy_ = std::pow((r * (hi - lo)) + lo, 1. / (now_.alpha + 1.));
    } else {
      energy_ = std::exp(std::log(now_.emin) + r * (std::log(now_.emax) - std::log(now_.emin)));
    }
  }
  void BiasedPower(G4double r) {
    G4double normal;
    if (bias_alpha_ != -1.) {
      const G4double lo = std::pow(now_.emin, bias_alpha_ + 1), hi = std::pow(now_.emax, bias_alpha_ + 1);
      const G4double e = (r * (hi - lo)) + lo;
      energy_ = std::pow(e, (1. / (bias_alpha_ + 1.)));
      normal = 1. / (1 + bias_alpha_) * (hi - lo);
    } else {
      energy_ = std::exp(std::log(now_.emin) + r * (std::log(now_.emax) - std::log(now_.emin)));
      normal = std::log(now_.emax) - std::log(now_.emin);
    }
    weight_ = GetProbability(energy_) / (std::pow(energy_, bias_alpha_) / normal);
  }
  void Exponential(G4double r) {
    const G4double lo = std::exp(-now_.emin / now_.ezero), hi = std::exp(-now_.emax / now_.ezero);
    energy_ = -now_.ezero * (std::log(r * (hi - lo) + lo));
  }

  /// 10,000 steps between the limits of the moment.
  template <typename F>
  void Table(Tabulated& t, const F& height) {
    t.x.assign(10001, 0.);
    t.sum.assign(10001, 0.);
    const G4double step = (now_.emax - now_.emin) / 10000.;
    G4double all = 0.;
    for (int i = 0; i < 10000; ++i) {
      t.x[i] = now_.emin + static_cast<G4double>(i * step);
      const G4double y = height(t.x[i]);
      all = all + y;
      t.sum[i + 1] = t.sum[i] + y;
    }
    t.x[10000] = now_.emax;
    for (G4double& s : t.sum) { s = s / all; }
  }
  /// The step of the table that holds @p r. A number that meets an entry leaves the search where it is, below its place.
  template <typename At>
  static std::size_t Find(G4double r, std::size_t n, const At& at) {
    std::size_t above = n, below = 0;
    while (above - below > 1) {
      const std::size_t mid = (above + below) / 2;
      if (r == at(mid)) { break; }
      if (r < at(mid)) { above = mid; } else { below = mid; }
    }
    return below;
  }
  void FromTable(Tabulated& t) {
    const G4double r = rndm_->GenRandEnergy();
    // Once: other limits after the first event need /gps/ene/calculate, as in 11.1.1.
    if (!(&t == &black_ ? black_done_ : cut_power_done_)) {
      Calculate();
      (&t == &black_ ? black_done_ : cut_power_done_) = true;
    }
    const std::size_t i = Find(r, t.sum.size(), [&](std::size_t k) { return t.sum[k]; });
    const std::size_t j = i + 1 == t.sum.size() ? i : i + 1;
    const G4double slope = (t.sum[j] - t.sum[i]) / (t.x[j] - t.x[i]), q = t.sum[i] - slope * t.x[i];
    energy_ = (r - q) / slope;
  }

  /// The nearest of 1,000 energies: 11.1.1 does not go on from there.
  void Brems() {
    const G4double r = rndm_->GenRandEnergy(), k = 8.6181e-11;
    const G4double k2 = std::pow(k, 2.), t2 = std::pow(temp_, 2.), hi = std::exp(-now_.emax / (k * temp_)), lo = std::exp(-now_.emin / (k * temp_));
    if (hi == 0.) { G4Exception("G4SPSEneDistribution::GenerateBremEnergies", "Event0302", FatalException, "*****EXPMAX=0. Choose different E's or Temp"); }
    if (lo == 0.) { G4Exception("G4SPSEneDistribution::GenerateBremEnergies", "Event0302", FatalException, "*****EXPMIN=0. Choose different E's or Temp"); }
    const G4double part = r * ((-k) * temp_ * (now_.emax * hi - now_.emin * lo) - (k2 * t2 * (hi - lo)));
    const G4double c = (part - k * temp_ * now_.emin * lo - k2 * t2 * lo) / (-k * temp_);
    const G4double step = (now_.emax - now_.emin) / 1000.;
    G4double best = 100000.;
    for (int i = 1; i < 1000; ++i) {
      const G4double e = now_.emin + (i - 1) * step;
      const G4double off = std::fabs(e * (std::exp(-e / (k * temp_))) + k * temp_ * (std::exp(-e / (k * temp_))) - c);
      if (off < best) {
        best = off;
        energy_ = e;
      }
    }
  }

  /// The cosmic diffuse gamma spectrum: two power laws that meet at 18 keV.
  void Cosmic() {
    const G4double lo = now_.emin, hi = now_.emax;
    std::vector<G4double> line{lo}, size, slope;
    if (lo < 18 * keV) {
      line.push_back(hi < 18 * keV ? hi : 18. * keV);
      size.push_back(8.5);
      slope.push_back(1.4);
      if (!(hi < 18 * keV)) { line.push_back(hi); }
    } else {
      line.push_back(hi);
    }
    if (size.size() + 1 < line.size()) {
      size.push_back(112.);
      slope.push_back(2.3);
    }
    cosmic_.assign(1, 0.);
    for (std::size_t i = 0; i < size.size(); ++i) {
      const G4double p = 1. - slope[i];
      cosmic_.push_back(cosmic_[i] + (size[i] / p) * (std::pow(line[i + 1] / keV, p) - std::pow(line[i] / keV, p)));
    }
    const G4double all = cosmic_.back();
    for (std::size_t i = 1; i < cosmic_.size(); ++i) { cosmic_[i] = cosmic_[i] / all; }
  }
  void FromCosmic() {
    if (cosmic_.empty()) { g4gpu::g4::Refuse("/gps/ene/type Cdg without /gps/ene/calculate", "11.1.1 reads a table there that nobody has filled. Say calculate after min and max."); }
    G4double line[3] = {now_.emin, now_.emax, 0}, p[2] = {0, 0};
    if (now_.emin < 18 * keV) {
      p[0] = 1. - 1.4;
      if (now_.emax > 18 * keV) {
        p[1] = 1. - 2.3;
        line[1] = 18. * keV;
        line[2] = now_.emax;
      }
    } else {
      p[0] = 1. - 2.3;
    }
    const G4double r = rndm_->GenRandEnergy(), r2 = rndm_->GenRandEnergy();
    std::size_t i = 0;
    while (i < cosmic_.size() && r >= cosmic_[i]) { ++i; }
    if (i == 0 || i > 2 || i == cosmic_.size()) { g4gpu::g4::Refuse("/gps/ene/type Cdg", "Its table belongs to other limits: say /gps/ene/calculate after min and max."); }
    const G4double e = std::pow(line[i - 1], p[i - 1]) + (std::pow(line[i], p[i - 1]) - std::pow(line[i - 1], p[i - 1])) * r2;
    energy_ = std::pow(e, 1. / p[i - 1]);
  }

  G4PhysicsFreeVector UserSum() const {
    const std::size_t n = user_.GetVectorLength();
    if (!differential_) {
      g4gpu::g4::Refuse("/gps/ene/diffspec false with /gps/ene/type User", "11.1.1 divides zero by zero there. An integral spectrum goes with /gps/hist/type arb.");
    }
    if (of_energy_) { return g4gpu::g4::Cumulative(user_, "/gps/ene/type User"); }
    if (n == 0) { g4gpu::g4::Refuse("/gps/ene/type User", "The histogram has no points: give them with /gps/hist/point."); }
    std::vector<G4double> x(n), sum(n);
    for (std::size_t i = 0; i < n; ++i) {
      x[i] = user_.GetLowEdgeEnergy(i);
      sum[i] = i == 0 ? user_(0) : user_(i) + sum[i - 1];
    }
    const G4double m = particle_->GetPDGMass();
    for (std::size_t i = 1; i < n; ++i) { sum[i] = sum[i] * (x[i] - x[i - 1]); }
    for (G4double& e : x) { e = std::sqrt((e * e) + (m * m)) - m; }
    for (std::size_t i = 1; i < n; ++i) { sum[i] = sum[i] / (x[i] - x[i - 1]); }
    const G4double all = sum[n - 1];
    sum[0] = 0.;
    G4PhysicsFreeVector c;
    for (std::size_t i = 0; i < n; ++i) { c.InsertValues(x[i], sum[i] / all); }
    return c;
  }

  void FromPoints() {
    if (arb_sum_.GetVectorLength() == 0) { g4gpu::g4::Refuse("/gps/ene/type Arb without /gps/hist/inter", "Say after the points how to go between them: Lin, Log, Exp or Spline."); }
    G4double r = rndm_->GenRandEnergy();
    const std::size_t i = Find(r, arb_sum_.GetVectorLength(), [&](std::size_t k) { return arb_sum_(k); });
    now_.emax = arb_sum_.GetLowEdgeEnergy(i + 1);
    now_.emin = arb_sum_.GetLowEdgeEnergy(i);
    if (inter_ == "Lin") {
      now_.grad = a_[i + 1];
      now_.cept = b_[i + 1];
      Linear(G4UniformRand());
    } else if (inter_ == "Log") {
      now_.alpha = a_[i + 1];
      Power(G4UniformRand());
    } else if (inter_ == "Exp") {
      now_.ezero = a_[i + 1];
      Exponential(G4UniformRand());
    } else {
      energy_ = -1e100;
      r = rndm_->GenRandEnergy();
      g4gpu::g4::Draws draw("the spline of /gps/hist/inter");
      while (energy_ < now_.emin || energy_ > now_.emax) {
        energy_ = inverse_[i + 1](r);
        r = rndm_->GenRandEnergy();
        draw();
      }
    }
  }

  G4String type_ = "Mono", inter_ = "NULL";
  Shape set_, now_;
  G4double mono_ = 1 * MeV, sigma_ = 0, temp_ = 0, energy_ = 0, arb_min_ = 0, arb_max_ = 1.e30;
  G4bool of_energy_ = true, differential_ = true, black_done_ = false, cut_power_done_ = false, said_ = false,
         biased_ = false, weigh_ = false, no_formula_said_ = false;
  G4double bias_alpha_ = 0., norm_ = 1., weight_ = 1.;  // norm_ is made once, also if the limits change afterwards: so in 11.1.1
  G4PhysicsFreeVector user_, user_sum_, arb_, arb_sum_;
  std::vector<G4double> a_, b_;  ///< of each piece of an Arb spectrum: gradient and intercept, exponent and constant, or E0 and constant
  std::vector<g4gpu::g4::Spline> inverse_;
  std::vector<G4double> cosmic_;
  Tabulated black_, cut_power_;
  G4ParticleDefinition* particle_ = nullptr;
  G4SPSRandomGenerator* rndm_ = nullptr;
};
