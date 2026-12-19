#include "pls/dot_product/dot_product.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>

#include "../../common/backends/cuda/cuda_common.cuh"

namespace pls::dot_product {

double cuda(const Vector& left, const Vector& right,
            const std::size_t threads_per_block) {
  if (left.size() != right.size()) {
    throw std::invalid_argument("vector sizes do not match");
  }
  if (left.empty()) {
    return 0.0;
  }

  pls::cuda::detail::validate_threads_per_block(threads_per_block);
  pls::cuda::detail::DeviceBuffer<double> device_left(left.size());
  pls::cuda::detail::DeviceBuffer<double> device_right(right.size());
  pls::cuda::detail::ReductionWorkspace workspace(left.size(),
                                                   threads_per_block);
  pls::cuda::detail::check(
      cudaMemcpy(device_left.data(), left.data(), device_left.bytes(),
                 cudaMemcpyHostToDevice),
      "cudaMemcpy(dot left)");
  pls::cuda::detail::check(
      cudaMemcpy(device_right.data(), right.data(), device_right.bytes(),
                 cudaMemcpyHostToDevice),
      "cudaMemcpy(dot right)");
  return pls::cuda::detail::device_dot(
      device_left.data(), device_right.data(), left.size(), threads_per_block,
      workspace);
}

}  // namespace pls::dot_product
