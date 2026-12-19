#pragma once

#include "pls/core/types.hpp"

namespace pls::dot_product {

[[nodiscard]] double sequential(const Vector& left, const Vector& right);

#ifdef PLS_HAS_OPENMP
[[nodiscard]] double openmp(const Vector& left, const Vector& right);
#endif

#ifdef PLS_HAS_CUDA
[[nodiscard]] double cuda(const Vector& left, const Vector& right,
                          std::size_t threads_per_block = 256);
#endif

}  // namespace pls::dot_product
