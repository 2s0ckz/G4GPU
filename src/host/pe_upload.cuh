// Loads the Livermore photoelectric data and uploads it to the device.
//
// The table struct holds pointers into two shared arrays, so those are uploaded first and
// the struct is patched to point at device memory before it is itself copied over.
#pragma once
#include <cstdio>
#include <memory>
#include <string>
#include <vector>
#include <cstdlib>
#include "host/card_memory.hh"
#include "core/stop.cuh"
#include "data/brems_data.cuh"
#include "data/photoelectric_data.cuh"
#include "data/rayleigh_data.cuh"
#include "host/g4data.cuh"
#include "physics/em/electron_processes.cuh"
#include "physics/em/urban_msc.cuh"
#include "physics/em/wentzel_msc.cuh"

namespace g4gpu::host {

/// A missing dataset is fatal, not a warning. Running without photoelectric or Rayleigh
/// still produces a plausible-looking dose - about half a percent low for B1 - which is far
/// worse than not running at all, because nothing downstream flags it. This is how a shell
/// with G4LEDATA pointing at an old G4EMLOW quietly turned two processes off.
///
/// NOT "data not found" any more, because a missing file is only one of the ways a load is
/// refused: P27 read "photoelectric: cannot read pe-high-82.dat ... FATAL: photoelectric data
/// not found" for a file that was there and had been refused for holding 24 shells against a
/// table of 12 (docs/RISK.md V338, V355). Every loader now prints the file or the element it
/// refused and the reason on the line before this one, and this says only that the run stops.
[[noreturn]] inline void fatal_missing_data(const char* what, const std::string& dir) {
  std::printf("\nFATAL: %s data could not be loaded - the line above names what was refused "
              "and why.\n  data directory: %s\n", what,
              dir.empty() ? "(no G4EMLOW directory located)" : dir.c_str());
  std::printf("  If a file does not open, set G4LEDATA to a G4EMLOW 8.x directory, or\n"
              "  GEANT4_DATA_DIR to the share/Geant4/data folder that contains it.\n");
  ::g4gpu::seats::leave(2);
}

[[noreturn]] inline void fatal_upload(const char* what) {
  char why[160];
  std::snprintf(why, sizeof why, "could not upload %s tables to the device", what);
  std::printf("\nFATAL: %s.\n", why);
  ::g4gpu::exit_after_cuda_error(2, why);
}

/// A table that did not arrive leaves the card with whatever was in that memory, and a kernel would read cross sections out of it.
inline void copy_table(void* card, const void* host, std::size_t bytes, const char* what) {
  if (cudaMemcpy(card, host, bytes, cudaMemcpyHostToDevice) != cudaSuccess) { fatal_upload(what); }
}

/// Frees a photoelectric or a Rayleigh table with the two arrays of points it names, which nothing on the host remembers.
template <typename Table>
inline void free_points_table(const Table* d) {
  if (d == nullptr) { return; }
  const auto h = std::make_unique<Table>();
  if (cudaMemcpy(h.get(), d, sizeof(Table), cudaMemcpyDeviceToHost) == cudaSuccess) {
    cudaFree(const_cast<void*>(static_cast<const void*>(h->table_e)));
    cudaFree(const_cast<void*>(static_cast<const void*>(h->table_v)));
  }
  cudaFree(const_cast<Table*>(d));
}

/// A table with one row a material, head and rows, onto the card. The rows of muons, hadrons and ions take half a megabyte a material (docs/RISK.md V1245), so a phantom of
/// thousands of them can be too much for a small card. It is asked for its memory first: Windows would give what is not there and page.
template <typename Table>
inline Table* upload_rows(const data::HostTable<Table>& h, const char* what) {
  void* d = nullptr;
  std::size_t free_b = 0, total_b = 0;
  if (host::card_memory(&free_b, &total_b) != cudaSuccess) { fatal_upload(what); }
  if (h.bytes() > free_b || cudaMalloc(&d, h.bytes()) != cudaSuccess) {
    std::printf("\nFATAL: the tables \"%s\" of %lld materials take %.0f MB, and the card has %.0f MB left of %.0f. Fewer materials, or a card with more memory (docs/RISK.md V1245)\n", what,
                h->n_rows, static_cast<double>(h.bytes()) / 1048576.0, static_cast<double>(free_b) / 1048576.0, static_cast<double>(total_b) / 1048576.0);
    ::g4gpu::seats::leave(2);
  }
  copy_table(d, h.get(), h.bytes(), what);
  return static_cast<Table*>(d);
}

/// What the e+- energy-loss tables cost, reported like every other table's line.
///
/// Worth a line of its own because the object grew by a factor of eight when the ceiling came
/// off: it was one species on 128 bins to 100 MeV and is now two species on Geant4's 85-node
/// grid to 100 TeV with five arrays each (dE/dx, range, and three sets of spline second
/// derivatives). docs/RISK.md V64.
inline void print_electron_table_cost(int n_materials, std::size_t bytes) {
  std::printf("e+- tables: dE/dx, range and inverse range for e- and e+, %d materials,\n"
              "  %d bins (100 eV to 100 TeV, 7 per decade, cubic spline), %.1f KiB\n",
              n_materials, em::kRangeBins, static_cast<double>(bytes) / 1024.0);
}

/// EPICS2017 photoelectric cross sections, inside whichever G4EMLOW g4data.cuh located.
/// G4GPU_PHOT_DIR overrides it outright, for pointing at a directory of test data.
inline std::string default_phot_dir() {
  if (const char* env = std::getenv("G4GPU_PHOT_DIR")) { return env; }
  return g4emlow_subdir("epics2017/phot", "pe-cs-1.dat");
}

/// Every element appearing in B1's four materials.
inline const int* b1_elements(int& n) {
  static const int zs[10] = {1, 6, 7, 8, 9, 12, 15, 16, 18, 20};
  n = 10;
  return zs;
}

#ifdef __CUDACC__
/// Returns a device pointer to the uploaded table, or nullptr if the data could not be read.
/// Failure is loud: a silently absent photoelectric process would just look like a small
/// dose deficit later.
template <typename real_t>
inline data::PhotoElectricTable<real_t>* upload_photoelectric(const std::string& dir) {
  int n_z = 0;
  const int* zs = b1_elements(n_z);

  // On the heap: 364 KB since kPeMaxElements is 100 (docs/RISK.md V355), too much for a stack.
  const auto owner = std::make_unique<data::PhotoElectricTable<real_t>>();
  data::PhotoElectricTable<real_t>& host_table = *owner;
  std::vector<real_t> te, tv;
  if (!data::load_photoelectric<real_t>(dir, zs, n_z, host_table, te, tv)) {
    fatal_missing_data("photoelectric (G4EMLOW epics2017/phot)", dir);
    return nullptr;
  }

  real_t* d_te = nullptr;
  real_t* d_tv = nullptr;
  data::PhotoElectricTable<real_t>* d_table = nullptr;
  const size_t nb = sizeof(real_t) * te.size();
  if (cudaMalloc(&d_te, nb) != cudaSuccess || cudaMalloc(&d_tv, nb) != cudaSuccess
      || cudaMalloc(&d_table, sizeof(host_table)) != cudaSuccess) {
    fatal_upload("photoelectric");
    return nullptr;
  }
  copy_table(d_te, te.data(), nb, "photoelectric");
  copy_table(d_tv, tv.data(), nb, "photoelectric");

  host_table.table_e = d_te;
  host_table.table_v = d_tv;
  host_table.table_n = static_cast<int>(te.size());
  copy_table(d_table, &host_table, sizeof(host_table), "photoelectric");

  std::printf("photoelectric: %d elements, %d tabulated points\n", host_table.n_elements,
              host_table.table_n);
  return d_table;
}
#endif
/// EPICS2017 Rayleigh cross sections and atomic form factors.
inline std::string default_rayl_dir() {
  if (const char* env = std::getenv("G4GPU_RAYL_DIR")) { return env; }
  return g4emlow_subdir("epics2017/rayl", "re-cs-1.dat");
}

/// Seltzer-Berger scaled bremsstrahlung differential cross sections.
inline std::string default_sb_dir() {
  if (const char* env = std::getenv("G4GPU_SB_DIR")) { return env; }
  return g4emlow_subdir("brem_SB", "br1");
}

#ifdef __CUDACC__
template <typename real_t>
struct BremsUpload {
  data::BremsTable<real_t>* table = nullptr;
  data::SBTableSet<real_t>* sb = nullptr;
  em::RangeTable<real_t>* range = nullptr;  ///< the e+- dE/dx, range and inverse range
};

/// Uploads the Livermore Rayleigh tables; nullptr disables coherent scattering.
template <typename real_t>
inline data::RayleighTable<real_t>* upload_rayleigh(const std::string& dir, const int* zs,
                                                    int n_z) {
  data::RayleighTable<real_t> h{};
  std::vector<real_t> te, tv;
  if (!data::load_rayleigh<real_t>(dir, zs, n_z, h, te, tv)) {
    fatal_missing_data("Rayleigh (G4EMLOW epics2017/rayl)", dir);
    return nullptr;
  }
  real_t* d_te = nullptr;
  real_t* d_tv = nullptr;
  data::RayleighTable<real_t>* d_t = nullptr;
  const size_t nb = sizeof(real_t) * te.size();
  if (cudaMalloc(&d_te, nb) != cudaSuccess || cudaMalloc(&d_tv, nb) != cudaSuccess
      || cudaMalloc(&d_t, sizeof(h)) != cudaSuccess) {
    fatal_upload("Rayleigh");
    return nullptr;
  }
  copy_table(d_te, te.data(), nb, "Rayleigh");
  copy_table(d_tv, tv.data(), nb, "Rayleigh");
  h.table_e = d_te;
  h.table_v = d_tv;
  h.table_n = static_cast<int>(te.size());
  copy_table(d_t, &h, sizeof(h), "Rayleigh");
  std::printf("rayleigh: %d elements, %d tabulated points\n", h.n_elements, h.table_n);
  return d_t;
}
#endif

/// Builds the Urban MSC table on the host and uploads it. Depends only on the material
/// table, so it works for any user-supplied materials.
template <typename real_t>
inline em::UrbanTable<real_t>* upload_msc(const data::Material<real_t>* mats, int n_materials) {
  data::HostTable<em::UrbanTable<real_t>> h(n_materials);
  em::build_urban_table<real_t>(mats, n_materials, h);
  em::UrbanTable<real_t>* d = upload_rows(h, "Urban multiple scattering");
  std::printf("msc: Urban transport mfp for %d materials, %d energy bins, %.1f KiB\n",
              n_materials, em::kMscBins, static_cast<double>(h.bytes()) / 1024.0);
  return d;
}

/// Builds and uploads `G4VMscModel::xSectionTable` for the e+- WentzelVI model - the transport
/// mean free path from `G4EmParameters::MscEnergyLimit()` to `MaxKinEnergy`.
///
/// A second msc table and not an extension of the first, because Geant4 has two: one per
/// MODEL, each over that model's own energy window (`G4LossTableBuilder::BuildTableForModel`).
/// `em/wentzel_msc.cuh`'s header block has the grid, the stored quantity and the cut.
template <typename real_t>
inline em::WentzelLeptonTable<real_t>* upload_wv_lepton(const data::Material<real_t>* mats,
                                                        int n_materials) {
  data::HostTable<em::WentzelLeptonTable<real_t>> h(n_materials);
  em::build_wentzel_lepton_table<real_t>(mats, n_materials, h);
  em::WentzelLeptonTable<real_t>* d = upload_rows(h, "e+- WentzelVI transport mfp");
  std::printf("msc: WentzelVI transport mfp for e+- above %g MeV, %d materials, %d bins, "
              "and for hadrons and muons, %d bins, %.1f KiB\n",
              em::kWvLeptonEMin, n_materials, em::kWvLeptonBins, em::kWvHadronBins,
              static_cast<double>(h.bytes()) / 1024.0);
  return d;
}

#ifdef __CUDACC__
// ------------------------------------------------- scene-driven variants
//
// The B1 helpers above take their element list from b1_elements(); these take whatever
// elements the scene's materials actually contain, and whatever number of materials there
// are. That is the difference between running example B1 and running an arbitrary detector.

template <typename real_t>
inline data::PhotoElectricTable<real_t>* upload_photoelectric_for(const std::string& dir,
                                                                  const std::vector<int>& zs) {
  // On the heap: 364 KB since kPeMaxElements is 100 (docs/RISK.md V355), too much for a stack.
  const auto owner = std::make_unique<data::PhotoElectricTable<real_t>>();
  data::PhotoElectricTable<real_t>& host_table = *owner;
  std::vector<real_t> te, tv;
  if (!data::load_photoelectric<real_t>(dir, zs.data(), static_cast<int>(zs.size()), host_table,
                                        te, tv)) {
    fatal_missing_data("photoelectric (G4EMLOW epics2017/phot)", dir);
    return nullptr;
  }
  real_t* d_te = nullptr;
  real_t* d_tv = nullptr;
  data::PhotoElectricTable<real_t>* d_table = nullptr;
  const size_t nb = sizeof(real_t) * te.size();
  if (cudaMalloc(&d_te, nb) != cudaSuccess || cudaMalloc(&d_tv, nb) != cudaSuccess
      || cudaMalloc(&d_table, sizeof(host_table)) != cudaSuccess) {
    fatal_upload("photoelectric");
    return nullptr;
  }
  copy_table(d_te, te.data(), nb, "photoelectric");
  copy_table(d_tv, tv.data(), nb, "photoelectric");
  host_table.table_e = d_te;
  host_table.table_v = d_tv;
  host_table.table_n = static_cast<int>(te.size());
  copy_table(d_table, &host_table, sizeof(host_table), "photoelectric");
  std::printf("photoelectric: %d elements, %d tabulated points\n", host_table.n_elements,
              host_table.table_n);
  return d_table;
}

/// Loads the Seltzer-Berger tables, integrates them into dE/dx and cross-section tables of each material on the host, and uploads
/// both. And the e+- range table, because its dE/dx is the sum over G4eIonisation AND G4eBremsstrahlung.
template <typename real_t>
inline BremsUpload<real_t> upload_brems_for(const std::string& dir,
                                            const data::Material<real_t>* h_mats,
                                            int n_materials, const std::vector<int>& zs) {
  BremsUpload<real_t> out;
  static data::SBTableSet<real_t> h_sb{};
  if (!data::load_sb_tables<real_t>(dir, zs.data(), static_cast<int>(zs.size()), h_sb)) {
    fatal_missing_data("Seltzer-Berger bremsstrahlung (G4EMLOW brem_SB)", dir);
    return out;
  }
  data::HostTable<data::BremsTable<real_t>> h_bt(n_materials);
  data::build_brems_tables<real_t>(h_mats, h_sb, h_bt, n_materials);
  // It takes the Seltzer-Berger tables and not `h_bt`: `em::brems_restricted_dedx` evaluates the models at this
  // table's own 85 nodes, because 6 of every 7 of them fall between `h_bt`'s.
  data::HostTable<em::RangeTable<real_t>> h_rt(n_materials);
  em::build_range_table<real_t>(h_mats, h_rt, &h_sb, n_materials);
  print_electron_table_cost(n_materials, h_rt.bytes());
  out.range = upload_rows(h_rt, "e+- range");
  out.table = upload_rows(h_bt, "bremsstrahlung");

  if (cudaMalloc(&out.sb, sizeof(h_sb)) != cudaSuccess) { fatal_upload("bremsstrahlung"); }
  copy_table(out.sb, &h_sb, sizeof(h_sb), "bremsstrahlung");
  std::printf("bremsstrahlung: %d Seltzer-Berger element tables, %d energy bins\n",
              h_sb.n_elements, data::kBremsBins);
  return out;
}
#endif

}  // namespace g4gpu::host
