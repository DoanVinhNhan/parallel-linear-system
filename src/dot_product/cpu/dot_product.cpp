#include "pls/dot_product/dot_product.hpp"

#include "pls/common/metrics.hpp"

namespace pls::dot_product {

double sequential(const Vector& left, const Vector& right) {
  return metrics::dot(left, right);
}

}  // namespace pls::dot_product
