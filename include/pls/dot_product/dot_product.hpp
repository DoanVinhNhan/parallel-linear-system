#pragma once

#include "pls/core/types.hpp"

namespace pls::dot_product {

[[nodiscard]] double sequential(const Vector& left, const Vector& right);

#ifdef PLS_HAS_OPENMP
[[nodiscard]] double openmp(const Vector& left, const Vector& right);
#endif

}  // namespace pls::dot_product
