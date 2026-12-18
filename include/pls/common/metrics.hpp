#pragma once

#include <optional>

#include "pls/core/types.hpp"

namespace pls::metrics {

struct ResidualMetrics {
  double l2{0.0};
  std::optional<double> relative_l2{};
};

[[nodiscard]] double dot(const Vector& left, const Vector& right);
[[nodiscard]] double l2_norm(const Vector& vector);
[[nodiscard]] Vector matvec(const DenseMatrix& matrix, const Vector& vector);
[[nodiscard]] ResidualMetrics residual(const DenseMatrix& matrix,
                                       const Vector& rhs,
                                       const Vector& solution);
[[nodiscard]] std::optional<double> relative_solution_error(
    const Vector& solution, const Vector& reference);

}  // namespace pls::metrics
