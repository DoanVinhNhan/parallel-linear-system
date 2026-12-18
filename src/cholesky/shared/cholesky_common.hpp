#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <optional>
#include <string>

#include "pls/common/metrics.hpp"
#include "pls/common/validation.hpp"
#include "pls/core/types.hpp"

namespace pls::cholesky::detail {

inline std::optional<std::string> validate(const LinearProblem& problem,
                                           const SolveConfig& config) {
  if (const auto problem_error = validation::validate_linear_problem(problem)) {
    return problem_error;
  }
  if (const auto symmetry_error = validation::validate_symmetric(problem.A)) {
    return symmetry_error;
  }
  if (config.block_size == 0) {
    return "Cholesky block size must be positive";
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

inline bool factor_diagonal_block(DenseMatrix& factor, const std::size_t begin,
                                  const std::size_t end) {
  for (std::size_t column = begin; column < end; ++column) {
    double diagonal = factor(column, column);
    for (std::size_t inner = begin; inner < column; ++inner) {
      const double value = factor(column, inner);
      diagonal -= value * value;
    }
    if (!std::isfinite(diagonal) || diagonal <= 0.0) {
      return false;
    }
    factor(column, column) = std::sqrt(diagonal);

    for (std::size_t row = column + 1; row < end; ++row) {
      double value = factor(row, column);
      for (std::size_t inner = begin; inner < column; ++inner) {
        value -= factor(row, inner) * factor(column, inner);
      }
      factor(row, column) = value / factor(column, column);
    }
  }
  return true;
}

inline void solve_panel_block(DenseMatrix& factor, const std::size_t row_begin,
                              const std::size_t row_end,
                              const std::size_t panel_begin,
                              const std::size_t panel_end) {
  for (std::size_t row = row_begin; row < row_end; ++row) {
    for (std::size_t column = panel_begin; column < panel_end; ++column) {
      double value = factor(row, column);
      for (std::size_t inner = panel_begin; inner < column; ++inner) {
        value -= factor(row, inner) * factor(column, inner);
      }
      factor(row, column) = value / factor(column, column);
    }
  }
}

inline void update_trailing_block(DenseMatrix& factor,
                                  const std::size_t row_begin,
                                  const std::size_t row_end,
                                  const std::size_t column_begin,
                                  const std::size_t column_end,
                                  const std::size_t panel_begin,
                                  const std::size_t panel_end) {
  for (std::size_t row = row_begin; row < row_end; ++row) {
    const std::size_t last_column = std::min(column_end, row + 1);
    for (std::size_t column = column_begin; column < last_column; ++column) {
      double update = 0.0;
      for (std::size_t inner = panel_begin; inner < panel_end; ++inner) {
        update += factor(row, inner) * factor(column, inner);
      }
      factor(row, column) -= update;
    }
  }
}

inline Vector triangular_solve(const DenseMatrix& factor, const Vector& rhs) {
  const std::size_t n = factor.n();
  Vector intermediate(n, 0.0);
  for (std::size_t row = 0; row < n; ++row) {
    double value = rhs[row];
    for (std::size_t column = 0; column < row; ++column) {
      value -= factor(row, column) * intermediate[column];
    }
    intermediate[row] = value / factor(row, row);
  }

  Vector solution(n, 0.0);
  for (std::size_t reverse = n; reverse > 0; --reverse) {
    const std::size_t row = reverse - 1;
    double value = intermediate[row];
    for (std::size_t column = row + 1; column < n; ++column) {
      value -= factor(column, row) * solution[column];
    }
    solution[row] = value / factor(row, row);
  }
  return solution;
}

inline void clear_upper_triangle(DenseMatrix& factor) {
  for (std::size_t row = 0; row < factor.n(); ++row) {
    for (std::size_t column = row + 1; column < factor.n(); ++column) {
      factor(row, column) = 0.0;
    }
  }
}

inline void attach_residual(SolveResult& result, const LinearProblem& problem) {
  const metrics::ResidualMetrics measured =
      metrics::residual(problem.A, problem.b, result.x);
  result.residual_l2 = measured.l2;
  result.relative_residual_l2 = measured.relative_l2;
}

}  // namespace pls::cholesky::detail
