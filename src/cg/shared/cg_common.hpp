#pragma once

#include <chrono>
#include <cmath>
#include <optional>
#include <string>

#include "pls/common/metrics.hpp"
#include "pls/common/validation.hpp"
#include "pls/core/types.hpp"

namespace pls::cg::detail {

inline std::optional<std::string> validate(const LinearProblem& problem,
                                           const SolveConfig& config) {
  if (const auto problem_error = validation::validate_linear_problem(problem)) {
    return problem_error;
  }
  if (const auto symmetry_error = validation::validate_symmetric(problem.A)) {
    return symmetry_error;
  }
  if (const auto config_error = validation::validate_iterative_config(config)) {
    return config_error;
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

inline double stopping_scale(const Vector& rhs, const double rhs_norm) {
  static_cast<void>(rhs);
  return rhs_norm == 0.0 ? 1.0 : rhs_norm;
}

inline void attach_true_residual(SolveResult& result,
                                 const LinearProblem& problem) {
  const metrics::ResidualMetrics measured =
      metrics::residual(problem.A, problem.b, result.x);
  result.residual_l2 = measured.l2;
  result.relative_residual_l2 = measured.relative_l2;
}

}  // namespace pls::cg::detail
