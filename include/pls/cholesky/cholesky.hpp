#pragma once

#include "pls/core/types.hpp"

#ifdef PLS_HAS_MPI
#include <mpi.h>
#endif

namespace pls::cholesky {

[[nodiscard]] SolveResult solve_sequential(const LinearProblem& problem,
                                           const SolveConfig& config);

#ifdef PLS_HAS_OPENMP
[[nodiscard]] SolveResult solve_openmp(const LinearProblem& problem,
                                       const SolveConfig& config);
#endif

#ifdef PLS_HAS_CUDA
[[nodiscard]] SolveResult solve_cuda(const LinearProblem& problem,
                                     const SolveConfig& config);
#endif

#ifdef PLS_HAS_MPI
// Root owns the complete problem. Other ranks may pass an empty problem.
[[nodiscard]] SolveResult solve_mpi(
    const LinearProblem& problem, const SolveConfig& config,
    MPI_Comm communicator = MPI_COMM_WORLD, int root = 0);
#endif

}  // namespace pls::cholesky
