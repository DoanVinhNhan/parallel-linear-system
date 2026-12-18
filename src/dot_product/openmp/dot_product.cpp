#include "pls/dot_product/dot_product.hpp"

#include "pls/common/openmp_operations.hpp"

namespace pls::dot_product {

double openmp(const Vector& left, const Vector& right) {
  return pls::openmp::dot(left, right);
}

}  // namespace pls::dot_product
