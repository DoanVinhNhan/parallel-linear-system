#pragma once

#include "pls/common/metrics.hpp"

namespace pls::openmp {

[[nodiscard]] double dot(const Vector& left, const Vector& right);
[[nodiscard]] double l2_norm(const Vector& vector);
void matvec_into(const DenseMatrix& matrix, const Vector& vector,
                 Vector& result);
[[nodiscard]] Vector matvec(const DenseMatrix& matrix, const Vector& vector);
[[nodiscard]] metrics::ResidualMetrics residual(const DenseMatrix& matrix,
                                                const Vector& rhs,
                                                const Vector& solution);

}  // namespace pls::openmp
