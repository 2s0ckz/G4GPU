// G4UIparameter: one parameter of a command of the user's own - its type, default, range and candidates, with the checks of Geant4 11.1.1.
//
// The range is an expression in the names of the parameters ("x > 0. && x < 5"). Geant4 has the evaluator twice, in G4UIparameter for one name and in G4UIcommand for
// all of them. They differ only in what a comparison accepts, which is `one_parameter` below.
#pragma once
#include <cctype>
#include <climits>
#include <cstdlib>
#include <sstream>
#include <vector>
#include "g4/G4Tokenizer.hh"
#include "g4/G4Types.hh"
#include "g4/G4UIcommandStatus.hh"
#include "g4/G4UnitsTable.hh"
#include "g4/G4ios.hh"

namespace g4gpu::g4::ui {

inline G4String upper(G4String s) {
  for (char& c : s) { c = static_cast<char>(std::toupper(static_cast<unsigned char>(c))); }
  return s;
}

/// The names and values that an expression is about.
struct Value {
  G4String name;
  char type = ' ';  ///< 'D', 'I', 'L', 'S' or 'B'
  G4double d = 0;
  G4int i = 0;
  G4long l = 0;
};

/// @return whether @p p is an integer of at most @p max_digits digits, with a sign or without.
inline G4bool is_int(const char* p, int max_digits) {
  if (*p == '+' || *p == '-') { ++p; }
  int n = 0;
  while (std::isdigit(static_cast<unsigned char>(*p))) { ++p; ++n; }
  if (n == 0 || *p != 0) { return false; }
  if (n > max_digits) { G4cerr << "digit length exceeds" << G4endl; return false; }
  return true;
}

/// @return whether @p p is a number as G4UIparameter::IsDouble has it: digits on one side of the point at least, an exponent of at most 7 digits.
inline G4bool is_double(const char* p) {
  if (*p == '+' || *p == '-') { ++p; }
  const auto digits = [&p] { int n = 0; while (std::isdigit(static_cast<unsigned char>(*p))) { ++p; ++n; } return n; };
  int n = digits();
  if (*p == '.') { ++p; n += digits(); }
  if (n == 0) { return false; }
  return *p == 0 || ((*p == 'e' || *p == 'E') && is_int(p + 1, 7));
}

/// The value of a range expression: G4UIcommand::RangeCheck and all that it calls.
class Range {
 public:
  Range(const G4String& text, const std::vector<Value>& values, G4bool one_parameter) : text_(text), values_(values), one_(one_parameter) {}

  /// @return whether the values are in the range. An expression that cannot be read holds for no value, and says so.
  G4bool holds() {
    next();
    const Node r = either();
    if (bad_) { return false; }
    if (r.type != kInt) { G4cerr << "Illegal Expression in parameter range." << G4endl; return false; }
    if (r.i != 0) { return true; }
    G4cerr << "parameter out of range: " << text_ << G4endl;
    return false;
  }

 private:
  // A token is a character or one of these. An integer that is written in the expression is a kInt whatever its size, as in 11.1.1.
  enum : int { kNone = 0, kEnd = -1, kName = 257, kInt, kDouble, kGT, kGE, kLT, kLE, kEQ, kNE, kOr, kAnd };
  struct Node { int type = kNone; G4int i = 0; G4double d = 0; G4String s; };

  void complain(const G4String& what) { G4cerr << what << G4endl; bad_ = true; }

  Node either() {
    Node p = both();
    if (token_ != kOr) { return p; }
    return chain(p, kOr, "||", &Range::both);
  }
  Node both() {
    Node p = equality();
    if (token_ != kAnd) { return p; }
    return chain(p, kAnd, "&&", &Range::equality);
  }
  /// The value of the first operand is its integer, whatever its type, as in 11.1.1; that matters only for a bare number.
  Node chain(const Node& first, int op, const char* sign, Node (Range::*operand)()) {
    const auto wrong = [&](const Node& p) { if (p.type == kName) { complain(G4String("Parameter range: illegal type at '") + sign + "'"); } };
    wrong(first);
    Node r;
    r.i = first.i;
    while (token_ == op) {
      next();
      const Node p = (this->*operand)();
      wrong(p);
      if (p.type != kInt && p.type != kDouble) { complain("Parameter range: unknown type"); continue; }
      const int v = p.type == kInt ? p.i : (p.d != 0.0 ? 1 : 0);
      r.i = op == kOr ? r.i + v : r.i * v;
      r.type = kInt;
    }
    return r;
  }
  Node equality() {
    Node r = relation();
    if (token_ == kEQ || token_ == kNE) { return compared(r, &Range::relation); }
    if (r.type != kInt && r.type != kDouble) { complain("Parameter range: error at EqualityExpression"); }
    return r;
  }
  Node relation() {
    Node r = sum();
    return token_ >= kGT && token_ <= kLE ? compared(r, &Range::sum) : r;
  }
  Node compared(const Node& a, Node (Range::*operand)()) {
    const int op = token_;
    next();
    const Node b = (this->*operand)();
    Node r;
    r.type = kInt;
    r.i = compare(a, op, b);
    return r;
  }
  Node sum() {
    Node r = unary();
    if (token_ == '*' || token_ == '/' || token_ == '%' || token_ == '+' || token_ == '-') {
      complain(G4String("Parameter range: operator ") + static_cast<char>(token_) + " is not supported.");
    }
    return r;
  }
  Node unary() {
    if (token_ == '+') { next(); return unary(); }
    if (token_ == '!') { complain("Parameter range error: operator '!' is not supported (sorry)."); next(); return unary(); }
    if (token_ == '-') {
      next();
      const Node p = unary();
      Node r;
      if (p.type == kInt) { r.type = kInt; r.i = -p.i; }
      if (p.type == kDouble) { r.type = kDouble; r.d = -p.d; }
      return r;
    }
    return primary();
  }
  Node primary() {
    Node r;
    if (token_ == kName || token_ == kInt || token_ == kDouble) {
      r = word_;
      r.type = token_;
      next();
    } else if (token_ == '(') {
      next();
      r = either();
      if (token_ != ')') { complain(" ')' expected"); }
      next();
    }
    return r;
  }

  template <typename T>
  static G4int apply(T a, int op, T b) {
    switch (op) {
      case kGT: return a > b;
      case kGE: return a >= b;
      case kLT: return a < b;
      case kLE: return a <= b;
      case kEQ: return a == b;
      default: return a != b;
    }
  }
  const Value& value_of(const G4String& name) const {
    for (const Value& v : values_) { if (v.name == name) { return v; } }
    return values_.front();
  }
  /// G4UIcommand::Eval2. A comparison that it does not know gives 0, which puts every value out of range: an 'l' parameter of a G4UIparameter against a number,
  /// a number on the left of an 'l'.
  G4int compare(const Node& a, int op, const Node& b) {
    if (a.type != kName && b.type != kName) { complain("meaningless comparison"); return 0; }
    if (a.type == kName) {
      const Value& v = value_of(a.s);
      if (b.type == kName) {
        const Value& w = value_of(b.s);
        const G4bool numbers = (v.type == 'I' || v.type == 'L' || v.type == 'D') && (w.type == 'I' || w.type == 'L' || w.type == 'D');
        if (one_ || !numbers) { return 0; }
        if (v.type == 'D' || w.type == 'D') { return apply<G4double>(real(v), op, real(w)); }
        return apply<long long>(whole(v), op, whole(w));
      }
      if (v.type == 'I' && b.type == kInt) { return apply<G4int>(v.i, op, b.i); }
      if (v.type == 'L' && b.type == kInt && !one_) { return apply<G4long>(v.l, op, b.i); }
      if (v.type == 'D' && b.type == kInt) { return apply<G4double>(v.d, op, b.i); }
      if (v.type == 'D' && b.type == kDouble) { return apply<G4double>(v.d, op, b.d); }
      if (v.type == 'I' || v.type == 'L') { G4cerr << "integer operand expected for " << text_ << '.' << G4endl; }
      return 0;
    }
    const Value& v = value_of(b.s);
    if (v.type == 'I' && a.type == kInt) { return apply<G4int>(a.i, op, v.i); }
    if (v.type == 'D') { return apply<G4double>(a.type == kInt ? G4double(a.i) : a.d, op, v.d); }
    if (v.type == 'I' || v.type == 'L') { G4cerr << "integer operand expected for " << text_ << '.' << G4endl; }
    return 0;
  }
  static G4double real(const Value& v) { return v.type == 'D' ? v.d : v.type == 'I' ? G4double(v.i) : G4double(v.l); }
  static long long whole(const Value& v) { return v.type == 'I' ? v.i : v.l; }

  int get() { return at_ < text_.size() ? static_cast<unsigned char>(text_[at_++]) : (++at_, kEnd); }
  void unget() { --at_; }
  int follow(char expect, int yes, int no) {
    if (get() == expect) { return yes; }
    unget();
    return no;
  }
  void next() { token_ = read(); }
  int read() {
    int c = get();
    while (c == ' ' || c == '\t' || c == '\n') { c = get(); }
    if (c == kEnd) { return kEnd; }
    word_ = Node{};
    G4String s;
    if (std::isdigit(c) || c == '.') {
      // A sign belongs to the number wherever it stands, so "x<5-1" ends in "5-1", which is no number.
      do { s += static_cast<char>(c); c = get(); } while (c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-' || (c != kEnd && std::isdigit(c)));
      unget();
      if (is_int(s.c_str(), 20)) {
        const long long v = std::strtoll(s.c_str(), nullptr, 10);
        word_.i = v > INT_MAX ? INT_MAX : static_cast<G4int>(v);
        return kInt;
      }
      if (is_double(s.c_str())) { word_.d = std::strtod(s.c_str(), nullptr); return kDouble; }
      G4cerr << s << ": numeric format error." << G4endl;
      return c;
    }
    if (std::isalpha(c) || c == '_') {
      do { s += static_cast<char>(c); c = get(); } while (c != kEnd && (std::isalnum(c) || c == '_'));
      unget();
      for (const Value& v : values_) { if (v.name == s) { word_.s = s; return kName; } }
      complain(s + " is not a parameter name.");
      return c;
    }
    switch (c) {
      case '>': return follow('=', kGE, kGT);
      case '<': return follow('=', kLE, kLT);
      case '=': return follow('=', kEQ, '=');
      case '!': return follow('=', kNE, '!');
      case '|': return follow('|', kOr, '|');
      case '&': return follow('&', kAnd, '&');
      default: return c;
    }
  }

  const G4String& text_;
  const std::vector<Value>& values_;
  G4bool one_, bad_ = false;
  std::size_t at_ = 0;
  int token_ = kNone;
  Node word_;
};

}  // namespace g4gpu::g4::ui

class G4UIparameter {
 public:
  G4UIparameter() = default;
  explicit G4UIparameter(char type) : type_(type) {}
  G4UIparameter(const G4String& name, char type, G4bool omittable) : name_(name), type_(type), omittable_(omittable) {}

  /// @return 0, or what is wrong with @p v: fParameterUnreadable, fParameterOutOfRange or fParameterOutOfCandidates
  G4int CheckNewValue(const G4String& v) const {
    if (!TypeCheck(v)) { return fParameterUnreadable; }
    if (!range_.empty()) {
      const std::vector<g4gpu::g4::ui::Value> one = {Read(v)};
      if (!g4gpu::g4::ui::Range(range_, one, true).holds()) { return fParameterOutOfRange; }
    }
    if (!candidates_.empty() && !IsCandidate(v)) { return fParameterOutOfCandidates; }
    return 0;
  }
  /// @p v as a value of this parameter, for a range
  g4gpu::g4::ui::Value Read(const G4String& v) const { std::istringstream is(v); return Read(is); }
  /// The same from the string of all parameters. A bool takes one letter and a string one word there, as in 11.1.1, so that what follows "true" is not read.
  g4gpu::g4::ui::Value Read(std::istream& is) const {
    g4gpu::g4::ui::Value r;
    r.name = name_;
    r.type = static_cast<char>(std::toupper(static_cast<unsigned char>(type_)));
    if (r.type == 'S') { G4String word; is >> word; }
    if (r.type == 'B') { char c; is >> c; }
    if (r.type == 'D') { is >> r.d; }
    if (r.type == 'I') { is >> r.i; }
    if (r.type == 'L') { is >> r.l; }
    return r;
  }

  void List() const {
    G4cout << G4endl << "Parameter : " << name_ << G4endl;
    if (!guidance_.empty()) { G4cout << guidance_ << G4endl; }
    G4cout << " Parameter type  : " << type_ << G4endl;
    G4cout << " Omittable       : " << (omittable_ ? "True" : "False") << G4endl;
    if (current_as_default_) {
      G4cout << " Default value   : taken from the current value" << G4endl;
    } else if (!default_.empty()) {
      G4cout << " Default value   : " << default_ << G4endl;
    }
    if (!range_.empty()) { G4cout << " Parameter range : " << range_ << G4endl; }
    if (!candidates_.empty()) { G4cout << " Candidates      : " << candidates_ << G4endl; }
  }

  void SetDefaultValue(const char* v) { default_ = v; }
  void SetDefaultValue(const G4String& v) { default_ = v; }
  void SetDefaultValue(G4int v) { Default(v); }
  void SetDefaultValue(G4long v) { Default(v); }
  void SetDefaultValue(G4double v) { Default(v); }
  /// For the parameter that names a unit: the default, and all units of its category as candidates.
  void SetDefaultUnit(const G4String& unit);
  const G4String& GetDefaultValue() const { return default_; }
  char GetParameterType() const { return type_; }
  void SetParameterRange(const G4String& r) { range_ = r; }
  const G4String& GetParameterRange() const { return range_; }
  void SetParameterName(const G4String& n) { name_ = n; }
  const G4String& GetParameterName() const { return name_; }
  void SetParameterCandidates(const G4String& c) { candidates_ = c; }
  const G4String& GetParameterCandidates() const { return candidates_; }
  void SetOmittable(G4bool o) { omittable_ = o; }
  G4bool IsOmittable() const { return omittable_; }
  void SetCurrentAsDefault(G4bool c) { current_as_default_ = c; }
  G4bool GetCurrentAsDefault() const { return current_as_default_; }
  void SetWidget(G4int) {}
  void SetGuidance(const G4String& g) { guidance_ = g; }
  const G4String& GetParameterGuidance() const { return guidance_; }

 private:
  template <typename T>
  void Default(T v) {
    std::ostringstream os;
    os << v;
    default_ = os.str();
  }
  G4bool TypeCheck(const G4String& v) const {
    namespace ui = g4gpu::g4::ui;
    const char* wrong = nullptr;
    switch (std::toupper(static_cast<unsigned char>(type_))) {
      case 'D': if (!ui::is_double(v.c_str())) { wrong = "double value"; } break;
      case 'I': if (!ui::is_int(v.c_str(), 10)) { wrong = "integer"; } break;
      case 'L': if (!ui::is_int(v.c_str(), 20)) { wrong = "long int"; } break;
      case 'B': {
        const G4String u = ui::upper(v);
        G4bool ok = false;
        for (const char* b : {"Y", "N", "YES", "NO", "1", "0", "T", "F", "TRUE", "FALSE"}) { ok = ok || u == b; }
        if (!ok) { wrong = "bool"; }
        break;
      }
      default: break;
    }
    if (wrong != nullptr) { G4cerr << v << ": " << wrong << " expected." << G4endl; }
    return wrong == nullptr;
  }
  G4bool IsCandidate(const G4String& v) const {
    G4Tokenizer t(candidates_);
    for (G4String c = t(); !c.empty(); c = t()) { if (c == v) { return true; } }
    G4cerr << "parameter value (" << v << ") is not listed in the candidate List." << G4endl << "  Candidates are:";
    G4Tokenizer u(candidates_);
    for (G4String c = u(); !c.empty(); c = u()) { G4cerr << ' ' << c; }
    G4cerr << G4endl;
    return false;
  }

  G4String name_, guidance_, default_, range_, candidates_;
  char type_ = '\0';
  G4bool omittable_ = false, current_as_default_ = false;
};
