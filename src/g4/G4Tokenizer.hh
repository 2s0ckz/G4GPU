// G4Tokenizer: the words of a string, one a call, an empty one at the end.
#pragma once
#include <cstddef>
#include <utility>
#include "g4/G4Types.hh"

class G4Tokenizer {
 public:
  explicit G4Tokenizer(G4String s) : s_(std::move(s)) {}

  G4String operator()(const char* separators = " \t\n") {
    const std::size_t a = s_.find_first_not_of(separators, at_);
    if (a == G4String::npos) {
      at_ = s_.size();
      return "";
    }
    const std::size_t b = s_.find_first_of(separators, a);
    at_ = b == G4String::npos ? s_.size() : b + 1;
    return s_.substr(a, b == G4String::npos ? b : b - a);
  }

 private:
  G4String s_;
  std::size_t at_ = 0;
};
