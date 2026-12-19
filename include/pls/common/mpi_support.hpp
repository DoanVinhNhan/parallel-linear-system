#pragma once

#ifdef PLS_HAS_MPI

#include <mpi.h>

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace pls::mpi_support {

struct Partition {
  std::size_t global_size{0};
  std::size_t local_begin{0};
  std::size_t local_size{0};
  std::vector<int> counts{};
  std::vector<int> displacements{};
};

void check(int error_code, const char* operation);
[[nodiscard]] int rank(MPI_Comm communicator);
[[nodiscard]] int size(MPI_Comm communicator);
[[nodiscard]] Partition contiguous_partition(std::size_t global_size,
                                             MPI_Comm communicator);
[[nodiscard]] std::vector<int> scaled_counts(const Partition& partition,
                                             std::size_t factor);
[[nodiscard]] std::vector<int> scaled_displacements(
    const Partition& partition, std::size_t factor);

[[nodiscard]] std::optional<std::string> broadcast_root_error(
    const std::optional<std::string>& root_error, int root,
    MPI_Comm communicator, double* communication_seconds = nullptr);
[[nodiscard]] std::size_t broadcast_size(std::size_t root_value, int root,
                                         MPI_Comm communicator,
                                         double* communication_seconds = nullptr);
void broadcast_vector(std::vector<double>& values, int root,
                      MPI_Comm communicator,
                      double* communication_seconds = nullptr);

[[nodiscard]] double allreduce_sum(double local_value, MPI_Comm communicator,
                                   double* communication_seconds = nullptr);
[[nodiscard]] std::array<double, 2> allreduce_sum_pair(
    const std::array<double, 2>& local_values, MPI_Comm communicator,
    double* communication_seconds = nullptr);
[[nodiscard]] double allreduce_max(double local_value, MPI_Comm communicator,
                                   double* communication_seconds = nullptr);

}  // namespace pls::mpi_support

#endif
