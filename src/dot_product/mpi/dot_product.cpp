#include "pls/dot_product/dot_product.hpp"

#ifdef PLS_HAS_MPI

#include <optional>
#include <stdexcept>
#include <string>

#include "pls/common/mpi_support.hpp"

namespace pls::dot_product {

double mpi(const Vector& left, const Vector& right,
           const MPI_Comm communicator, const int root) {
  const int process_rank = mpi_support::rank(communicator);
  std::optional<std::string> root_error;
  if (process_rank == root && left.size() != right.size()) {
    root_error = "dot product requires vectors with the same length";
  }
  if (const auto error = mpi_support::broadcast_root_error(
          root_error, root, communicator)) {
    throw std::invalid_argument(*error);
  }

  const std::size_t n = mpi_support::broadcast_size(
      process_rank == root ? left.size() : 0U, root, communicator);
  const mpi_support::Partition partition =
      mpi_support::contiguous_partition(n, communicator);
  Vector local_left(partition.local_size);
  Vector local_right(partition.local_size);

  mpi_support::check(
      MPI_Scatterv(process_rank == root ? left.data() : nullptr,
                   partition.counts.data(), partition.displacements.data(),
                   MPI_DOUBLE, local_left.data(),
                   static_cast<int>(partition.local_size), MPI_DOUBLE, root,
                   communicator),
      "MPI_Scatterv(dot left)");
  mpi_support::check(
      MPI_Scatterv(process_rank == root ? right.data() : nullptr,
                   partition.counts.data(), partition.displacements.data(),
                   MPI_DOUBLE, local_right.data(),
                   static_cast<int>(partition.local_size), MPI_DOUBLE, root,
                   communicator),
      "MPI_Scatterv(dot right)");

  double local_sum = 0.0;
  for (std::size_t index = 0; index < partition.local_size; ++index) {
    local_sum += local_left[index] * local_right[index];
  }
  return mpi_support::allreduce_sum(local_sum, communicator);
}

}  // namespace pls::dot_product

#endif
