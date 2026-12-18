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
  const std::int64_t rows = static_cast<std::int64_t>(n);
  const Vector& matrix = problem.A.values();
  const double* const matrix_data = matrix.data();
  const double* const rhs_data = problem.b.data();

  Vector x = problem.x0;
  Vector residual(n, 0.0);
  Vector direction(n, 0.0);
  Vector product(n, 0.0);

  SolveResult result;
  result.status = SolveStatus::max_iterations;
  result.message = "CG reached the maximum iteration count";

  double rhs_squared = 0.0;
  double scale = 1.0;
  double residual_squared = 0.0;
  double next_residual_squared = 0.0;
  double denominator = 0.0;
  double alpha = 0.0;
  double beta = 0.0;
  int finite_values = 1;
  bool finished = false;

#pragma omp parallel
  {
#pragma omp for schedule(static) reduction(+ : rhs_squared, residual_squared) \
    reduction(&& : finite_values)
    for (std::int64_t row_index = 0; row_index < rows; ++row_index) {
      const std::size_t row = static_cast<std::size_t>(row_index);
      const std::size_t offset = row * n;
      double initial_product = 0.0;
#pragma omp simd reduction(+ : initial_product)
      for (std::size_t column = 0; column < n; ++column) {
        initial_product += matrix_data[offset + column] * x[column];
      }
      const double value = rhs_data[row] - initial_product;
      residual[row] = value;
      direction[row] = value;
      residual_squared += value * value;
      rhs_squared += rhs_data[row] * rhs_data[row];
      finite_values = finite_values && std::isfinite(value);
    }

#pragma omp single
    {
      scale = rhs_squared == 0.0 ? 1.0 : std::sqrt(rhs_squared);
      if (finite_values == 0 || !std::isfinite(residual_squared)) {
        result.status = SolveStatus::numerical_breakdown;
        result.message = "CG initial residual became non-finite";
        finished = true;
      } else if (std::sqrt(residual_squared) / scale <=
                 config.relative_tolerance) {
        result.status = SolveStatus::success;
        result.message =
            "initial guess satisfies the configured residual tolerance";
        finished = true;
      }
    }

    for (std::size_t iteration = 1;
         iteration <= config.max_iterations && !finished; ++iteration) {
#pragma omp single
      denominator = 0.0;

#pragma omp for schedule(static) reduction(+ : denominator)
      for (std::int64_t row_index = 0; row_index < rows; ++row_index) {
        const std::size_t row = static_cast<std::size_t>(row_index);
        const std::size_t offset = row * n;
        double value = 0.0;
#pragma omp simd reduction(+ : value)
        for (std::size_t column = 0; column < n; ++column) {
          value += matrix_data[offset + column] * direction[column];
        }
        product[row] = value;
        denominator += direction[row] * value;
      }

#pragma omp single
      {
        if (!std::isfinite(denominator)) {
          result.status = SolveStatus::numerical_breakdown;
          result.iterations = iteration - 1;
          result.message = "CG encountered non-finite p^T A p";
          finished = true;
        } else if (denominator <= 0.0) {
          result.status = SolveStatus::not_spd;
          result.iterations = iteration - 1;
          result.message = "CG encountered non-positive p^T A p";
          finished = true;
        } else {
          alpha = residual_squared / denominator;
          next_residual_squared = 0.0;
          finite_values = 1;
        }
      }

      if (finished) {
        break;
      }

#pragma omp for simd schedule(static) reduction(+ : next_residual_squared) \
    reduction(&& : finite_values)
      for (std::int64_t index = 0; index < rows; ++index) {
        const std::size_t position = static_cast<std::size_t>(index);
        const double next_x = x[position] + alpha * direction[position];
        const double next_residual =
            residual[position] - alpha * product[position];
        x[position] = next_x;
        residual[position] = next_residual;
        next_residual_squared += next_residual * next_residual;
        finite_values = finite_values && std::isfinite(next_x) &&
                        std::isfinite(next_residual);
      }

#pragma omp single
      {
        ++result.checks;
        result.iterations = iteration;
        if (finite_values == 0 ||
            !std::isfinite(next_residual_squared)) {
          result.status = SolveStatus::numerical_breakdown;
          result.message = "CG residual became non-finite";
          finished = true;
        } else if (std::sqrt(next_residual_squared) / scale <=
                   config.relative_tolerance) {
          result.status = SolveStatus::success;
          result.message =
              "CG reached the configured recursive residual tolerance";
          finished = true;
        } else if (iteration == config.max_iterations) {
          finished = true;
        } else {
          beta = next_residual_squared / residual_squared;
        }
      }

      if (finished) {
        break;
      }

#pragma omp for simd schedule(static)
      for (std::int64_t index = 0; index < rows; ++index) {
        const std::size_t position = static_cast<std::size_t>(index);
        direction[position] =
            residual[position] + beta * direction[position];
      }

#pragma omp single
      residual_squared = next_residual_squared;
    }
  }

  result.x = std::move(x);
  result.solve_ms = detail::milliseconds_since(start);
  const metrics::ResidualMetrics measured =
      pls::openmp::residual(problem.A, problem.b, result.x);
  result.residual_l2 = measured.l2;
  result.relative_residual_l2 = measured.relative_l2;
  return result;
}

}  // namespace pls::cg
