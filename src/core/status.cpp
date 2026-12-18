#include "pls/core/types.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace pls {

namespace {

std::size_t checked_matrix_elements(const std::size_t n) {
  if (n != 0 && n > std::numeric_limits<std::size_t>::max() / n) {
    throw std::overflow_error("matrix dimension overflows size_t");
  }
  return n * n;
}

}  // namespace

DenseMatrix::DenseMatrix(const std::size_t n)
    : n_(n), values_(checked_matrix_elements(n), 0.0) {}

DenseMatrix::DenseMatrix(const std::size_t n, Vector values)
    : n_(n), values_(std::move(values)) {
  if (values_.size() != checked_matrix_elements(n_)) {
    throw std::invalid_argument("dense matrix storage must contain n*n values");
  }
}

double DenseMatrix::operator()(const std::size_t row,
                               const std::size_t column) const {
  return values_.at(row * n_ + column);
}

double& DenseMatrix::operator()(const std::size_t row,
                                const std::size_t column) {
  return values_.at(row * n_ + column);
}

const char* to_string(const SolveStatus status) noexcept {
  switch (status) {
    case SolveStatus::success:
      return "success";
    case SolveStatus::validation_failed:
      return "validation_failed";
    case SolveStatus::max_iterations:
      return "max_iterations";
    case SolveStatus::invalid_input:
      return "invalid_input";
    case SolveStatus::numerical_breakdown:
      return "numerical_breakdown";
    case SolveStatus::not_spd:
      return "not_spd";
  }
  return "unknown";
}

}  // namespace pls
