#include "pls/dot_product/dot_product.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <stdexcept>

#include "../../common/backends/cuda/cuda_common.cuh"

namespace pls::dot_product {

double cuda(const Vector& left, const Vector& right,
            const std::size_t threads_per_block, CudaMetrics* const metrics) {
  if (left.size() != right.size()) {
    throw std::invalid_argument("vector sizes do not match");
  }
  pls::cuda::detail::validate_threads_per_block(threads_per_block);
  if (metrics != nullptr) {
    *metrics = CudaMetrics{};
  }
  if (left.empty()) {
    return 0.0;
  }

  const auto allocation_start = std::chrono::steady_clock::now();
  pls::cuda::detail::DeviceBuffer<double> device_left(left.size());
  pls::cuda::detail::DeviceBuffer<double> device_right(right.size());
  pls::cuda::detail::ReductionWorkspace workspace(left.size(),
                                                   threads_per_block);
  if (metrics != nullptr) {
    metrics->allocation_ms =
        pls::cuda::detail::host_elapsed_ms(allocation_start);
    metrics->peak_device_bytes =
        device_left.bytes() + device_right.bytes() + workspace.first.bytes() +
        workspace.second.bytes();
  }

  const auto h2d_start = std::chrono::steady_clock::now();
  pls::cuda::detail::check(
      cudaMemcpy(device_left.data(), left.data(), device_left.bytes(),
                 cudaMemcpyHostToDevice),
      "cudaMemcpy(dot left)");
  pls::cuda::detail::check(
      cudaMemcpy(device_right.data(), right.data(), device_right.bytes(),
                 cudaMemcpyHostToDevice),
      "cudaMemcpy(dot right)");
  if (metrics != nullptr) {
    metrics->h2d_ms = pls::cuda::detail::host_elapsed_ms(h2d_start);
  }

  pls::cuda::detail::EventTimer solve_timer;
  solve_timer.start();
  double scalar_sync_ms = 0.0;
  const double result = pls::cuda::detail::device_dot(
      device_left.data(), device_right.data(), left.size(), threads_per_block,
      workspace, &scalar_sync_ms);
  const double solve_ms = solve_timer.stop();
  if (metrics != nullptr) {
    metrics->solve_ms = solve_ms;
    metrics->d2h_ms = scalar_sync_ms;
    metrics->scalar_sync_ms = scalar_sync_ms;
  }
  return result;
}

}  // namespace pls::dot_product
