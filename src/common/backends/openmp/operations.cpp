#include "pls/common/openmp_operations.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace pls::openmp {

namespace {

std::int64_t loop_size(const std::size_t size) {
  return static_cast<std::int64_t>(size);
}

void require_same_size(const Vector& left, const Vector& right) {
  if (left.size() != right.size()) {
    throw std::invalid_argument("vector sizes do not match");
  }
}

}  // namespace

double dot(const Vector& left, const Vector& right) {
  require_same_size(left, right);
  double result = 0.0;
  const std::int64_t count = loop_size(left.size());
#pragma omp parallel for simd reduction(+ : result) schedule(static)
  for (std::int64_t index = 0; index < count; ++index) {
    const std::size_t position = static_cast<std::size_t>(index);
    result += left[position] * right[position];
  }
  return result;
}

double l2_norm(const Vector& vector) { return std::sqrt(dot(vector, vector)); }

void matvec_into(const DenseMatrix& matrix, const Vector& vector,
                 Vector& result) {
  if (matrix.n() != vector.size() || matrix.n() != result.size()) {
    throw std::invalid_argument("matrix and vector sizes do not match");
  }
  const std::size_t n = matrix.n();
  const Vector& values = matrix.values();
  const double* const matrix_data = values.data();
  const double* const vector_data = vector.data();
  double* const result_data = result.data();
  const std::int64_t rows = loop_size(n);
#pragma omp parallel for schedule(static)
  for (std::int64_t row_index = 0; row_index < rows; ++row_index) {
    const std::size_t row = static_cast<std::size_t>(row_index);
    const std::size_t offset = row * n;
    double sum = 0.0;
#pragma omp simd reduction(+ : sum)
    for (std::size_t column = 0; column < n; ++column) {
      sum += matrix_data[offset + column] * vector_data[column];
    }
    result_data[row] = sum;
  }
}

Vector matvec(const DenseMatrix& matrix, const Vector& vector) {
  Vector result(matrix.n(), 0.0);
  matvec_into(matrix, vector, result);
  return result;
}

metrics::ResidualMetrics residual(const DenseMatrix& matrix, const Vector& rhs,
                                  const Vector& solution) {
  if (matrix.n() != rhs.size() || matrix.n() != solution.size()) {
    throw std::invalid_argument("problem sizes do not match");
  }
  const Vector product = matvec(matrix, solution);
  double residual_squared = 0.0;
  double rhs_squared = 0.0;
  const std::int64_t count = loop_size(rhs.size());
#pragma omp parallel for simd reduction(+ : residual_squared, rhs_squared) schedule(static)
  for (std::int64_t index = 0; index < count; ++index) {
    const std::size_t position = static_cast<std::size_t>(index);
    const double difference = rhs[position] - product[position];
    residual_squared += difference * difference;
    rhs_squared += rhs[position] * rhs[position];
  }
  const double residual_norm = std::sqrt(residual_squared);
  const double rhs_norm = std::sqrt(rhs_squared);
  return metrics::ResidualMetrics{
      residual_norm,
      rhs_norm == 0.0 ? std::nullopt
                      : std::optional<double>{residual_norm / rhs_norm}};
}

}  // namespace pls::openmp
