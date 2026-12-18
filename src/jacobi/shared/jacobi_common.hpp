#pragma once

#include <chrono>
#include <cmath>
#include <optional>
#include <string>

#include "pls/common/metrics.hpp"
#include "pls/common/validation.hpp"
#include "pls/core/types.hpp"

namespace pls::jacobi::detail {

inline std::optional<std::string> validate(const LinearProblem& problem,
                                           const SolveConfig& config) {
  if (const auto problem_error = validation::validate_linear_problem(problem)) {
    return problem_error;
  }
  if (const auto config_error = validation::validate_iterative_config(config)) {
    return config_error;
  }
  for (std::size_t row = 0; row < problem.A.n(); ++row) {
    const double diagonal = problem.A(row, row);
    if (!std::isfinite(diagonal) || diagonal == 0.0) {
      return "Jacobi requires a finite, nonzero diagonal";
    }
  }
  return std::nullopt;
}

inline double milliseconds_since(
    const std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

inline SolveResult invalid_result(const std::string& message) {
  SolveResult result;
  result.status = SolveStatus::invalid_input;
  result.message = message;
  return result;
}

inline void attach_residual(SolveResult& result, const DenseMatrix& matrix,
                            const Vector& rhs) {
  const metrics::ResidualMetrics measured =
      metrics::residual(matrix, rhs, result.x);
  result.residual_l2 = measured.l2;
  result.relative_residual_l2 = measured.relative_l2;
}

}  // namespace pls::jacobi::detail
