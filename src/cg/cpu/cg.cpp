#include "pls/cg/cg.hpp"

#include <chrono>
#include <cmath>
#include <utility>

#include "../shared/cg_common.hpp"

namespace pls::cg {

SolveResult solve_sequential(const LinearProblem& problem,
                             const SolveConfig& config) {
  if (const auto error = detail::validate(problem, config)) {
    return detail::invalid_result(*error);
  }

  const auto start = std::chrono::steady_clock::now();
  const std::size_t n = problem.A.n();
  Vector x = problem.x0;
  const Vector initial_product = metrics::matvec(problem.A, x);
  Vector residual(n, 0.0);
  for (std::size_t index = 0; index < n; ++index) {
    residual[index] = problem.b[index] - initial_product[index];
  }
  Vector direction = residual;
  Vector product(n, 0.0);

  double residual_squared = metrics::dot(residual, residual);
  const double rhs_norm = metrics::l2_norm(problem.b);
  const double scale = detail::stopping_scale(problem.b, rhs_norm);

  SolveResult result;
  if (std::sqrt(residual_squared) / scale <= config.relative_tolerance) {
    result.status = SolveStatus::success;
    result.x = std::move(x);
    result.message = "initial guess satisfies the configured residual tolerance";
    result.solve_ms = detail::milliseconds_since(start);
    detail::attach_true_residual(result, problem);
    return result;
  }

  for (std::size_t iteration = 1; iteration <= config.max_iterations;
       ++iteration) {
    product = metrics::matvec(problem.A, direction);
    const double denominator = metrics::dot(direction, product);
    if (!std::isfinite(denominator)) {
      result.status = SolveStatus::numerical_breakdown;
      result.x = std::move(x);
      result.iterations = iteration - 1;
      result.message = "CG encountered non-finite p^T A p";
      result.solve_ms = detail::milliseconds_since(start);
      detail::attach_true_residual(result, problem);
      return result;
    }
    if (denominator <= 0.0) {
      result.status = SolveStatus::not_spd;
      result.x = std::move(x);
      result.iterations = iteration - 1;
      result.message = "CG encountered non-positive p^T A p";
      result.solve_ms = detail::milliseconds_since(start);
      detail::attach_true_residual(result, problem);
      return result;
    }

    const double alpha = residual_squared / denominator;
    for (std::size_t index = 0; index < n; ++index) {
      x[index] += alpha * direction[index];
      residual[index] -= alpha * product[index];
    }

    const double next_residual_squared = metrics::dot(residual, residual);
    ++result.checks;
    if (!std::isfinite(next_residual_squared)) {
      result.status = SolveStatus::numerical_breakdown;
      result.x = std::move(x);
      result.iterations = iteration;
      result.message = "CG residual became non-finite";
      result.solve_ms = detail::milliseconds_since(start);
      detail::attach_true_residual(result, problem);
      return result;
    }

    if (std::sqrt(next_residual_squared) / scale <=
        config.relative_tolerance) {
      result.status = SolveStatus::success;
      result.x = std::move(x);
      result.iterations = iteration;
      result.message = "CG reached the configured recursive residual tolerance";
      result.solve_ms = detail::milliseconds_since(start);
      detail::attach_true_residual(result, problem);
      return result;
    }

    const double beta = next_residual_squared / residual_squared;
    for (std::size_t index = 0; index < n; ++index) {
      direction[index] = residual[index] + beta * direction[index];
    }
    residual_squared = next_residual_squared;
  }

  result.status = SolveStatus::max_iterations;
  result.x = std::move(x);
  result.iterations = config.max_iterations;
  result.message = "CG reached the maximum iteration count";
  result.solve_ms = detail::milliseconds_since(start);
  detail::attach_true_residual(result, problem);
  return result;
}

}  // namespace pls::cg
