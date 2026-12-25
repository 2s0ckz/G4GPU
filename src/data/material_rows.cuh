// A table with one row a material, as long as the scene has materials (docs/RISK.md V1139).
//
// Until V1139 every such table was an array of `kMaxMaterials` = 32 in the middle of its struct, by species first and by material
// second. The 33rd material was refused, and a scene with one paid for 32 on the card. Now a table is its head, which is what does
// not depend on the material, and behind the head one `Row` for each material of the scene, in one piece of memory. One pointer
// carries both, and the kernels find a row with one multiplication, as they did.
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <new>
#include <thread>
#include <type_traits>
#include <vector>

#include "core/fatal.hh"

namespace g4gpu::data {

template <typename Table> class HostTable;

/// Only a HostTable has one: a head that stands alone, `RangeTable<double> t;`, does not compile, because its rows would be whatever
/// lies behind it. Neither does a copy, which would leave the rows where they were.
class RowsKey {
  __host__ explicit RowsKey(int n) : rows(n) {}
  int rows;
  template <typename Table> friend class HostTable;
  template <typename Table, typename Row> friend struct MaterialRows;
};

/// The base of a table: `struct RangeTable : data::MaterialRows<RangeTable<real_t>, RangeRow<real_t>> { head };`
/// Its one member is 8 bytes wide, and the struct is not `alignas(8)` around an int: into the padding of such a base MSVC puts the first
/// member of the table, and the compiler of the kernels puts it behind (docs/RISK.md V1240). Where the head of a table begins with an
/// int, the card then looked for the rows 8 bytes behind the place where the host had written them.
template <typename Table, typename Row_>
struct MaterialRows {
  using Row = Row_;
  long long n_rows;  ///< rows behind the head; `n_materials` of a table are those a builder has filled

  MaterialRows() = delete;
  __host__ MaterialRows(RowsKey k) : n_rows(k.rows) {}
  MaterialRows(const MaterialRows&) = delete;
  MaterialRows& operator=(const MaterialRows&) = delete;

  __host__ __device__ const Row& row(int material) const {
    return reinterpret_cast<const Row*>(static_cast<const Table*>(this) + 1)[material];
  }
  __host__ Row& row(int material) { return reinterpret_cast<Row*>(static_cast<Table*>(this) + 1)[material]; }

  /// A builder asks this first.
  __host__ void need(int n, const char* what) const {
    if (n <= n_rows) { return; }
    std::printf("\nFATAL: %s for %d materials in a table of %lld rows\n", what, n, n_rows);
    ::g4gpu::seats::leave(2);
  }
};

/// What the two compilers must agree on: with an `alignas(8)` base MSVC says 8 here.
struct HeadOfAnInt : MaterialRows<HeadOfAnInt, double> {
  int first;
};
static_assert(sizeof(HeadOfAnInt) == 16, "the head of a table begins behind its base");

/// A table on the host, with its rows. Converts to the table, so that a function that takes `Table&` takes it.
template <typename Table>
class HostTable {
 public:
  using Row = typename Table::Row;
  static_assert(sizeof(Table) % alignof(Row) == 0, "the rows begin where the head ends");
  static_assert(std::is_trivially_destructible<Row>::value && std::is_trivially_destructible<Table>::value,
                "a table is copied to the card as bytes");

  explicit HostTable(int materials)
      : rows_(materials > 0 ? materials : 1), memory_((bytes() + sizeof(std::max_align_t) - 1) / sizeof(std::max_align_t)) {
    ::new (static_cast<void*>(memory_.data())) Table{RowsKey(rows_)};
    for (int m = 0; m < rows_; ++m) { ::new (static_cast<void*>(&get()->row(m))) Row{}; }
  }
  Table* get() { return std::launder(reinterpret_cast<Table*>(memory_.data())); }
  const Table* get() const { return std::launder(reinterpret_cast<const Table*>(memory_.data())); }
  Table& operator*() { return *get(); }
  const Table& operator*() const { return *get(); }
  Table* operator->() { return get(); }
  const Table* operator->() const { return get(); }
  operator Table&() { return *get(); }
  operator const Table&() const { return *get(); }
  /// Head and rows. `sizeof` a table is its head alone.
  std::size_t bytes() const { return sizeof(Table) + sizeof(Row) * static_cast<std::size_t>(rows_); }

 private:
  int rows_;
  std::vector<std::max_align_t> memory_;
};

/// Calls @p f(m) for each of @p n materials, on as many threads as the machine has. A row takes 0.2 to 0.3 s on one thread, so that a phantom
/// with 256 materials would wait a minute for its tables. A row must not depend on another: what looks at all of them comes afterwards.
/// @p f must not end the program. It returns false where a row cannot be made, and so does this then, after all threads are done.
/// G4GPU_TABLE_THREADS sets their number.
inline bool for_each_material(int n, const std::function<bool(int)>& f) {
  int threads = static_cast<int>(std::thread::hardware_concurrency());
  if (const char* env = std::getenv("G4GPU_TABLE_THREADS")) { threads = std::atoi(env); }
  if (threads > n) { threads = n; }
  std::atomic<int> next{0};
  std::atomic<bool> ok{true};
  const auto work = [&] {
    for (int m = next++; m < n && ok; m = next++) {
      if (!f(m)) { ok = false; }
    }
  };
  std::vector<std::thread> pool;
  for (int i = 1; i < threads; ++i) { pool.emplace_back(work); }
  work();
  for (std::thread& t : pool) { t.join(); }
  return ok;
}

}  // namespace g4gpu::data
