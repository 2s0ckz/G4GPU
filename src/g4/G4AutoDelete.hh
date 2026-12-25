// G4AutoDelete::Register: the object is deleted at the end of the program.
#pragma once
#include <memory>
#include <vector>

namespace G4AutoDelete {
template <typename T>
void Register(T* one) {
  static std::vector<std::unique_ptr<T>> all;
  all.emplace_back(one);
}
}  // namespace G4AutoDelete
