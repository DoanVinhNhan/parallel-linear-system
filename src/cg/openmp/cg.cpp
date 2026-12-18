#include "pls/cg/cg.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <utility>

#include "pls/common/openmp_operations.hpp"
#include "../shared/cg_common.hpp"

namespace pls::cg {

SolveResult solve_openmp(const LinearProblem& problem,
                         const SolveConfig& config) {
  if (const auto error = detail::validate(problem, config)) {
    return detail::invalid_result(*error);
  }

  const auto start = std::chrono::steady_clock::now();
  const std::size_t n = problem.A.n();
  const std::int64_t count = static_cast<std::int64_t>(n);
  Vector x = problem.x0;
  const Vector initial_product = pls::openmp::matvec(problem.A, x);
  Vector residual(n, 0.0);
#pragma omp parallel for schedule(static)
  for (std::int64_t index = 0; index < count; ++index) {
    const std::size_t position = static_cast<std::size_t>(index);
    residual[position] = problem.b[position] - initial_product[position];
  }
  Vector direction = residual;
  Vector product(n, 0.0);

  double residual_squared = pls::openmp::dot(residual, residual);
  const double rhs_norm = pls::openmp::l2_norm(problem.b);
  const double scale = detail::stopping_scale(problem.b, rhs_norm);

  SolveResult result;
  if (std::sqrt(residual_squared) / scale <= config.relative_tolerance) {
    result.status = SolveStatus::success;
    result.x = std::move(x);
    result.message = "initial guess satisfies the configured residual tolerance";
    result.solve_ms = detail::milliseconds_since(start);
    const metrics::ResidualMetrics measured =
        pls::openmp::residual(problem.A, problem.b, result.x);
    result.residual_l2 = measured.l2;
    result.relative_residual_l2 = measured.relative_l2;
    return result;
  }

  for (std::size_t iteration = 1; iteration <= config.max_iterations;
       ++iteration) {
    product = pls::openmp::matvec(problem.A, direction);
    const double denominator = pls::openmp::dot(direction, product);
    if (!std::isfinite(denominator)) {
      result.status = SolveStatus::numerical_breakdown;
      result.x = std::move(x);
      result.iterations = iteration - 1;
      result.message = "CG encountered non-finite p^T A p";
      result.solve_ms = detail::milliseconds_since(start);
      const metrics::ResidualMetrics measured =
          pls::openmp::residual(problem.A, problem.b, result.x);
      result.residual_l2 = measured.l2;
      result.relative_residual_l2 = measured.relative_l2;
      return result;
    }
    if (denominator <= 0.0) {
      result.status = SolveStatus::not_spd;
      result.x = std::move(x);
      result.iterations = iteration - 1;
      result.message = "CG encountered non-positive p^T A p";
      result.solve_ms = detail::milliseconds_since(start);
      const metrics::ResidualMetrics measured =
          pls::openmp::residual(problem.A, problem.b, result.x);
      result.residual_l2 = measured.l2;
      result.relative_residual_l2 = measured.relative_l2;
      return result;
    }

    const double alpha = residual_squared / denominator;
#pragma omp parallel for schedule(static)
    for (std::int64_t index = 0; index < count; ++index) {
      const std::size_t position = static_cast<std::size_t>(index);
      x[position] += alpha * direction[position];
      residual[position] -= alpha * product[position];
    }

    const double next_residual_squared = pls::openmp::dot(residual, residual);
    ++result.checks;
    if (!std::isfinite(next_residual_squared)) {
      result.status = SolveStatus::numerical_breakdown;
      result.x = std::move(x);
      result.iterations = iteration;
      result.message = "CG residual became non-finite";
      result.solve_ms = detail::milliseconds_since(start);
      const metrics::ResidualMetrics measured =
          pls::openmp::residual(problem.A, problem.b, result.x);
      result.residual_l2 = measured.l2;
      result.relative_residual_l2 = measured.relative_l2;
      return result;
    }

    if (std::sqrt(next_residual_squared) / scale <=
        config.relative_tolerance) {
      result.status = SolveStatus::success;
      result.x = std::move(x);
      result.iterations = iteration;
      result.message = "CG reached the configured recursive residual tolerance";
      result.solve_ms = detail::milliseconds_since(start);
      const metrics::ResidualMetrics measured =
          pls::openmp::residual(problem.A, problem.b, result.x);
      result.residual_l2 = measured.l2;
      result.relative_residual_l2 = measured.relative_l2;
      return result;
    }

    const double beta = next_residual_squared / residual_squared;
#pragma omp parallel for schedule(static)
    for (std::int64_t index = 0; index < count; ++index) {
      const std::size_t position = static_cast<std::size_t>(index);
      direction[position] =
          residual[position] + beta * direction[position];
    }
    residual_squared = next_residual_squared;
  }

  result.status = SolveStatus::max_iterations;
  result.x = std::move(x);
  result.iterations = config.max_iterations;
  result.message = "CG reached the maximum iteration count";
  result.solve_ms = detail::milliseconds_since(start);
  const metrics::ResidualMetrics measured =
      pls::openmp::residual(problem.A, problem.b, result.x);
  result.residual_l2 = measured.l2;
  result.relative_residual_l2 = measured.relative_l2;
  return result;
}

}  // namespace pls::cg
