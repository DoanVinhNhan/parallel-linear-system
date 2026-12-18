#include "pls/common/validation.hpp"

#include <algorithm>
#include <cmath>

namespace pls::validation {

std::optional<std::string> validate_linear_problem(
    const LinearProblem& problem) {
  const std::size_t n = problem.A.n();
  if (n == 0) {
    return "matrix dimension must be positive";
  }
  if (problem.b.size() != n) {
    return "right-hand side length must equal the matrix dimension";
  }
  if (problem.x0.size() != n) {
    return "initial guess length must equal the matrix dimension";
  }
  if (!all_finite(problem.A.values()) || !all_finite(problem.b) ||
      !all_finite(problem.x0)) {
    return "problem contains NaN or infinity";
  }
  return std::nullopt;
}

std::optional<std::string> validate_iterative_config(const SolveConfig& config) {
  if (!std::isfinite(config.relative_tolerance) ||
      config.relative_tolerance <= 0.0) {
    return "relative tolerance must be finite and positive";
  }
  if (config.max_iterations == 0) {
    return "maximum iteration count must be positive";
  }
  if (config.check_every == 0) {
    return "check frequency must be positive";
  }
  return std::nullopt;
}

std::optional<std::string> validate_symmetric(
    const DenseMatrix& matrix, const double relative_tolerance) {
  if (!std::isfinite(relative_tolerance) || relative_tolerance < 0.0) {
    return "symmetry tolerance must be finite and nonnegative";
  }
  for (std::size_t row = 0; row < matrix.n(); ++row) {
    for (std::size_t column = 0; column < row; ++column) {
      const double lower = matrix(row, column);
      const double upper = matrix(column, row);
      const double scale =
          std::max({1.0, std::abs(lower), std::abs(upper)});
      if (std::abs(lower - upper) > relative_tolerance * scale) {
        return "matrix must be symmetric within the configured tolerance";
      }
    }
  }
  return std::nullopt;
}

bool all_finite(const Vector& values) noexcept {
  for (const double value : values) {
    if (!std::isfinite(value)) {
      return false;
    }
  }
  return true;
}

}  // namespace pls::validation
