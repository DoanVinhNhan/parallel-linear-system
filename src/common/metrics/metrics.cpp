#include "pls/common/metrics.hpp"

#include <cmath>
#include <stdexcept>

namespace pls::metrics {

namespace {

void require_same_size(const Vector& left, const Vector& right) {
  if (left.size() != right.size()) {
    throw std::invalid_argument("vector sizes do not match");
  }
}

}  // namespace

double dot(const Vector& left, const Vector& right) {
  require_same_size(left, right);
  double result = 0.0;
  for (std::size_t index = 0; index < left.size(); ++index) {
    result += left[index] * right[index];
  }
  return result;
}

double l2_norm(const Vector& vector) { return std::sqrt(dot(vector, vector)); }

Vector matvec(const DenseMatrix& matrix, const Vector& vector) {
  if (matrix.n() != vector.size()) {
    throw std::invalid_argument("matrix and vector sizes do not match");
  }
  Vector result(matrix.n(), 0.0);
  const std::size_t n = matrix.n();
  const Vector& values = matrix.values();
  for (std::size_t row = 0; row < n; ++row) {
    double sum = 0.0;
    const std::size_t offset = row * n;
    for (std::size_t column = 0; column < n; ++column) {
      sum += values[offset + column] * vector[column];
    }
    result[row] = sum;
  }
  return result;
}

ResidualMetrics residual(const DenseMatrix& matrix, const Vector& rhs,
                         const Vector& solution) {
  if (matrix.n() != rhs.size() || matrix.n() != solution.size()) {
    throw std::invalid_argument("problem sizes do not match");
  }
  const Vector product = matvec(matrix, solution);
  Vector difference(rhs.size(), 0.0);
  for (std::size_t index = 0; index < rhs.size(); ++index) {
    difference[index] = rhs[index] - product[index];
  }
  const double residual_norm = l2_norm(difference);
  const double rhs_norm = l2_norm(rhs);
  return ResidualMetrics{
      residual_norm,
      rhs_norm == 0.0 ? std::nullopt
                      : std::optional<double>{residual_norm / rhs_norm}};
}

std::optional<double> relative_solution_error(const Vector& solution,
                                              const Vector& reference) {
  require_same_size(solution, reference);
  Vector difference(solution.size(), 0.0);
  for (std::size_t index = 0; index < solution.size(); ++index) {
    difference[index] = solution[index] - reference[index];
  }
  const double reference_norm = l2_norm(reference);
  if (reference_norm == 0.0) {
    return std::nullopt;
  }
  return l2_norm(difference) / reference_norm;
}

}  // namespace pls::metrics
