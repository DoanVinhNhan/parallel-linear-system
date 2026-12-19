#pragma once

#include "pls/core/types.hpp"

#ifdef PLS_HAS_MPI
#include <mpi.h>
#endif

namespace pls::dot_product {

[[nodiscard]] double sequential(const Vector& left, const Vector& right);

#ifdef PLS_HAS_OPENMP
[[nodiscard]] double openmp(const Vector& left, const Vector& right);
#endif

#ifdef PLS_HAS_CUDA
[[nodiscard]] double cuda(const Vector& left, const Vector& right,
                          std::size_t threads_per_block = 256);
#endif

#ifdef PLS_HAS_MPI
// Only root needs to provide the input vectors. The result is returned on all
// ranks so it can be reused by distributed algorithms without another
// broadcast.
[[nodiscard]] double mpi(const Vector& left, const Vector& right,
                         MPI_Comm communicator = MPI_COMM_WORLD, int root = 0);
#endif

}  // namespace pls::dot_product
