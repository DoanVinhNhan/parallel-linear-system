#pragma once

#include "pls/core/types.hpp"

namespace pls::cholesky {

[[nodiscard]] SolveResult solve_sequential(const LinearProblem& problem,
                                           const SolveConfig& config);

#ifdef PLS_HAS_OPENMP
[[nodiscard]] SolveResult solve_openmp(const LinearProblem& problem,
                                       const SolveConfig& config);
#endif

}  // namespace pls::cholesky
