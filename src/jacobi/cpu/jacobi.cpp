#include "pls/jacobi/jacobi.hpp"

#include <chrono>
#include <cmath>
#include <utility>

#include "../shared/jacobi_common.hpp"

namespace pls::jacobi {

SolveResult solve_sequential(const LinearProblem& problem,
                             const SolveConfig& config) {
  if (const auto error = detail::validate(problem, config)) {
    return detail::invalid_result(*error);
  }

  const std::size_t n = problem.A.n();
  const Vector& matrix = problem.A.values();
  Vector current = problem.x0;
  Vector next(n, 0.0);
  SolveResult result;
  result.status = SolveStatus::max_iterations;

  const auto start = std::chrono::steady_clock::now();
  for (std::size_t iteration = 1; iteration <= config.max_iterations;
       ++iteration) {
    for (std::size_t row = 0; row < n; ++row) {
      const std::size_t offset = row * n;
      double off_diagonal_sum = 0.0;
      for (std::size_t column = 0; column < n; ++column) {
        if (column != row) {
          off_diagonal_sum += matrix[offset + column] * current[column];
        }
      }
      next[row] =
          (problem.b[row] - off_diagonal_sum) / matrix[offset + row];
    }

    if (!validation::all_finite(next)) {
      result.status = SolveStatus::numerical_breakdown;
      result.x = next;
      result.iterations = iteration;
      result.message = "Jacobi produced NaN or infinity";
      result.solve_ms = detail::milliseconds_since(start);
      return result;
    }

    const bool should_check =
        iteration % config.check_every == 0 ||
        iteration == config.max_iterations;
    if (should_check) {
      ++result.checks;
      const metrics::ResidualMetrics measured =
          metrics::residual(problem.A, problem.b, next);
      const double stopping_value =
          measured.relative_l2.value_or(measured.l2);
      if (stopping_value <= config.relative_tolerance) {
        result.status = SolveStatus::success;
        result.x = next;
        result.iterations = iteration;
        result.residual_l2 = measured.l2;
        result.relative_residual_l2 = measured.relative_l2;
        result.solve_ms = detail::milliseconds_since(start);
        result.message = "Jacobi reached the configured residual tolerance";
        return result;
      }
    }

    std::swap(current, next);
  }

  result.x = std::move(current);
  result.iterations = config.max_iterations;
  result.solve_ms = detail::milliseconds_since(start);
  result.message = "Jacobi reached the maximum iteration count";
  detail::attach_residual(result, problem.A, problem.b);
  return result;
}

}  // namespace pls::jacobi
