#include "pls/jacobi/jacobi.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <utility>

#include "../shared/jacobi_common.hpp"

namespace pls::jacobi {

SolveResult solve_openmp(const LinearProblem& problem,
                         const SolveConfig& config) {
  if (const auto error = detail::validate(problem, config)) {
    return detail::invalid_result(*error);
  }

  const std::size_t n = problem.A.n();
  const std::int64_t rows = static_cast<std::int64_t>(n);
  const Vector& matrix = problem.A.values();
  const double* const matrix_data = matrix.data();
  const double* const rhs_data = problem.b.data();
  Vector current = problem.x0;
  Vector next(n, 0.0);

  SolveResult result;
  result.status = SolveStatus::max_iterations;
  result.message = "Jacobi reached the maximum iteration count";

  double rhs_squared = 0.0;
  double residual_squared = 0.0;
  int finite_values = 1;
  bool finished = false;
  bool final_has_relative_residual = false;
  double final_residual_l2 = 0.0;
  double final_relative_residual_l2 = 0.0;

  const auto start = std::chrono::steady_clock::now();
#pragma omp parallel shared(current, next)
  {
#pragma omp for simd reduction(+ : rhs_squared) schedule(static)
    for (std::int64_t index = 0; index < rows; ++index) {
      const double value = rhs_data[static_cast<std::size_t>(index)];
      rhs_squared += value * value;
    }

    for (std::size_t iteration = 1; iteration <= config.max_iterations;
         ++iteration) {
#pragma omp for schedule(static) reduction(&& : finite_values)
      for (std::int64_t row_index = 0; row_index < rows; ++row_index) {
        const std::size_t row = static_cast<std::size_t>(row_index);
        const std::size_t offset = row * n;
        double row_product = 0.0;
#pragma omp simd reduction(+ : row_product)
        for (std::size_t column = 0; column < n; ++column) {
          row_product += matrix_data[offset + column] * current[column];
        }
        const double diagonal = matrix_data[offset + row];
        const double value =
            (rhs_data[row] - (row_product - diagonal * current[row])) /
            diagonal;
        next[row] = value;
        finite_values = finite_values && std::isfinite(value);
      }

      if (finite_values == 0) {
#pragma omp single
        {
          result.status = SolveStatus::numerical_breakdown;
          result.iterations = iteration;
          result.message = "Jacobi produced NaN or infinity";
          finished = true;
        }
        break;
      }

      const bool should_check =
          iteration % config.check_every == 0 ||
          iteration == config.max_iterations;
      if (should_check) {
#pragma omp single
        residual_squared = 0.0;

#pragma omp for schedule(static) reduction(+ : residual_squared)
        for (std::int64_t row_index = 0; row_index < rows; ++row_index) {
          const std::size_t row = static_cast<std::size_t>(row_index);
          const std::size_t offset = row * n;
          double product = 0.0;
#pragma omp simd reduction(+ : product)
          for (std::size_t column = 0; column < n; ++column) {
            product += matrix_data[offset + column] * next[column];
          }
          const double difference = rhs_data[row] - product;
          residual_squared += difference * difference;
        }

#pragma omp single
        {
          ++result.checks;
          final_residual_l2 = std::sqrt(residual_squared);
          if (rhs_squared == 0.0) {
            final_has_relative_residual = false;
          } else {
            final_has_relative_residual = true;
            final_relative_residual_l2 =
                final_residual_l2 / std::sqrt(rhs_squared);
          }
          const double stopping_value =
              final_has_relative_residual ? final_relative_residual_l2
                                          : final_residual_l2;
          if (stopping_value <= config.relative_tolerance) {
            result.status = SolveStatus::success;
            result.iterations = iteration;
            result.message =
                "Jacobi reached the configured residual tolerance";
            finished = true;
          }
        }
      }

      if (finished) {
        break;
      }

#pragma omp single
      {
        std::swap(current, next);
        finite_values = 1;
      }
    }
  }

  result.solve_ms = detail::milliseconds_since(start);
  if (result.status == SolveStatus::success ||
      result.status == SolveStatus::numerical_breakdown) {
    result.x = std::move(next);
  } else {
    result.x = std::move(current);
    result.iterations = config.max_iterations;
  }
  if (result.checks != 0) {
    result.residual_l2 = final_residual_l2;
    if (final_has_relative_residual) {
      result.relative_residual_l2 = final_relative_residual_l2;
    }
  }
  return result;
}

}  // namespace pls::jacobi
