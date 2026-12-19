#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace pls::cuda::detail {

inline __device__ double warp_reduce_sum(double value) {
  constexpr unsigned int full_warp_mask = 0xffffffffU;
  for (int offset = warpSize / 2; offset > 0; offset /= 2) {
    value += __shfl_down_sync(full_warp_mask, value, offset);
  }
  return value;
}

inline __device__ double block_reduce_sum(double value, double* shared) {
  const unsigned int lane = threadIdx.x % warpSize;
  const unsigned int warp = threadIdx.x / warpSize;
  const unsigned int warp_count = blockDim.x / warpSize;

  value = warp_reduce_sum(value);
  if (lane == 0U) {
    shared[warp] = value;
  }
  __syncthreads();

  double block_sum =
      threadIdx.x < warp_count ? shared[threadIdx.x] : 0.0;
  if (warp == 0U) {
    block_sum = warp_reduce_sum(block_sum);
  }
  if (threadIdx.x == 0U) {
    shared[0] = block_sum;
  }
  __syncthreads();
  return shared[0];
}

void check(cudaError_t status, const char* operation);
void check_last_kernel(const char* kernel_name);
void validate_threads_per_block(std::size_t threads_per_block);

template <typename Value>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;

  explicit DeviceBuffer(const std::size_t count) { allocate(count); }

  ~DeviceBuffer() {
    if (data_ != nullptr) {
      cudaFree(data_);
    }
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        count_(std::exchange(other.count_, 0)) {}

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      if (data_ != nullptr) {
        cudaFree(data_);
      }
      data_ = std::exchange(other.data_, nullptr);
      count_ = std::exchange(other.count_, 0);
    }
    return *this;
  }

  void allocate(const std::size_t count) {
    if (data_ != nullptr) {
      throw std::logic_error("CUDA buffer is already allocated");
    }
    count_ = count;
    if (count == 0) {
      return;
    }
    check(cudaMalloc(reinterpret_cast<void**>(&data_), count * sizeof(Value)),
          "cudaMalloc");
  }

  [[nodiscard]] Value* data() noexcept { return data_; }
  [[nodiscard]] const Value* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return count_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(Value);
  }

 private:
  Value* data_{nullptr};
  std::size_t count_{0};
};

class EventTimer {
 public:
  EventTimer();
  ~EventTimer();

  EventTimer(const EventTimer&) = delete;
  EventTimer& operator=(const EventTimer&) = delete;

  void start(cudaStream_t stream = nullptr);
  [[nodiscard]] double stop(cudaStream_t stream = nullptr);

 private:
  cudaEvent_t start_{};
  cudaEvent_t stop_{};
};

struct ReductionWorkspace {
  ReductionWorkspace(std::size_t element_count,
                     std::size_t threads_per_block);

  DeviceBuffer<double> first;
  DeviceBuffer<double> second;
};

[[nodiscard]] std::size_t reduction_block_count(
    std::size_t element_count, std::size_t threads_per_block);

[[nodiscard]] double device_dot(const double* left, const double* right,
                                std::size_t element_count,
                                std::size_t threads_per_block,
                                ReductionWorkspace& workspace,
                                double* scalar_sync_ms = nullptr,
                                cudaStream_t stream = nullptr);

void launch_matvec(const double* matrix, const double* vector, double* output,
                   std::size_t n, std::size_t threads_per_block,
                   cudaStream_t stream = nullptr);

void launch_residual(const double* matrix, const double* rhs,
                     const double* solution, double* residual, std::size_t n,
                     std::size_t threads_per_block,
                     cudaStream_t stream = nullptr);

[[nodiscard]] double host_elapsed_ms(
    std::chrono::steady_clock::time_point start);

}  // namespace pls::cuda::detail
