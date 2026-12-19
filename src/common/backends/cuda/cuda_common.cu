#include "cuda_common.cuh"

#include <algorithm>
#include <chrono>
#include <sstream>

namespace pls::cuda::detail {

namespace {

constexpr std::size_t kMaximumReductionBlocks = 1024;

__global__ void dot_partial_kernel(const double* left, const double* right,
                                   const std::size_t count, double* partial) {
  extern __shared__ double shared[];
  const unsigned int local = threadIdx.x;
  std::size_t index =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x * 2U) + local;
  const std::size_t stride =
      static_cast<std::size_t>(blockDim.x) * 2U * gridDim.x;
  double sum = 0.0;
  while (index < count) {
    sum += left[index] * right[index];
    const std::size_t paired = index + blockDim.x;
    if (paired < count) {
      sum += left[paired] * right[paired];
    }
    index += stride;
  }
  const double block_sum = block_reduce_sum(sum, shared);
  if (local == 0U) {
    partial[blockIdx.x] = block_sum;
  }
}

__global__ void sum_partial_kernel(const double* input,
                                   const std::size_t count, double* partial) {
  extern __shared__ double shared[];
  const unsigned int local = threadIdx.x;
  std::size_t index =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x * 2U) + local;
  const std::size_t stride =
      static_cast<std::size_t>(blockDim.x) * 2U * gridDim.x;
  double sum = 0.0;
  while (index < count) {
    sum += input[index];
    const std::size_t paired = index + blockDim.x;
    if (paired < count) {
      sum += input[paired];
    }
    index += stride;
  }
  const double block_sum = block_reduce_sum(sum, shared);
  if (local == 0U) {
    partial[blockIdx.x] = block_sum;
  }
}

__global__ void matvec_kernel(const double* matrix, const double* vector,
                              double* output, const std::size_t n) {
  extern __shared__ double shared[];
  const std::size_t row = blockIdx.x;
  if (row >= n) {
    return;
  }
  double partial = 0.0;
  const std::size_t offset = row * n;
  for (std::size_t column = threadIdx.x; column < n; column += blockDim.x) {
    partial += matrix[offset + column] * vector[column];
  }
  const double sum = block_reduce_sum(partial, shared);
  if (threadIdx.x == 0U) {
    output[row] = sum;
  }
}

__global__ void residual_kernel(const double* matrix, const double* rhs,
                                const double* solution, double* residual,
                                const std::size_t n) {
  extern __shared__ double shared[];
  const std::size_t row = blockIdx.x;
  if (row >= n) {
    return;
  }
  double partial = 0.0;
  const std::size_t offset = row * n;
  for (std::size_t column = threadIdx.x; column < n; column += blockDim.x) {
    partial += matrix[offset + column] * solution[column];
  }
  const double product = block_reduce_sum(partial, shared);
  if (threadIdx.x == 0U) {
    residual[row] = rhs[row] - product;
  }
}

}  // namespace

void check(const cudaError_t status, const char* operation) {
  if (status == cudaSuccess) {
    return;
  }
  std::ostringstream message;
  message << operation << " failed: " << cudaGetErrorString(status);
  throw std::runtime_error(message.str());
}

void check_last_kernel(const char* kernel_name) {
  check(cudaGetLastError(), kernel_name);
}

void validate_threads_per_block(const std::size_t threads_per_block) {
  if (threads_per_block < 32 || threads_per_block > 1024 ||
      (threads_per_block & (threads_per_block - 1U)) != 0U) {
    throw std::invalid_argument(
        "CUDA threads per block must be a power of two between 32 and 1024");
  }
}

EventTimer::EventTimer() {
  check(cudaEventCreate(&start_), "cudaEventCreate(start)");
  try {
    check(cudaEventCreate(&stop_), "cudaEventCreate(stop)");
  } catch (...) {
    cudaEventDestroy(start_);
    throw;
  }
}

EventTimer::~EventTimer() {
  cudaEventDestroy(stop_);
  cudaEventDestroy(start_);
}

void EventTimer::start(const cudaStream_t stream) {
  check(cudaEventRecord(start_, stream), "cudaEventRecord(start)");
}

double EventTimer::stop(const cudaStream_t stream) {
  check(cudaEventRecord(stop_, stream), "cudaEventRecord(stop)");
  check(cudaEventSynchronize(stop_), "cudaEventSynchronize(stop)");
  float milliseconds = 0.0F;
  check(cudaEventElapsedTime(&milliseconds, start_, stop_),
        "cudaEventElapsedTime");
  return static_cast<double>(milliseconds);
}

std::size_t reduction_block_count(const std::size_t element_count,
                                  const std::size_t threads_per_block) {
  if (element_count == 0) {
    return 0;
  }
  const std::size_t elements_per_block = threads_per_block * 2U;
  const std::size_t required =
      (element_count + elements_per_block - 1U) / elements_per_block;
  return std::min(required, kMaximumReductionBlocks);
}

ReductionWorkspace::ReductionWorkspace(const std::size_t element_count,
                                       const std::size_t threads_per_block)
    : first(reduction_block_count(element_count, threads_per_block)),
      second(reduction_block_count(element_count, threads_per_block)) {}

double device_dot(const double* left, const double* right,
                  const std::size_t element_count,
                  const std::size_t threads_per_block,
                  ReductionWorkspace& workspace, double* scalar_sync_ms,
                  const cudaStream_t stream) {
  if (element_count == 0) {
    return 0.0;
  }
  validate_threads_per_block(threads_per_block);
  std::size_t blocks =
      reduction_block_count(element_count, threads_per_block);
  if (workspace.first.size() < blocks || workspace.second.size() < blocks) {
    throw std::invalid_argument("CUDA reduction workspace is too small");
  }

  const std::size_t shared_bytes = threads_per_block * sizeof(double);
  dot_partial_kernel<<<static_cast<unsigned int>(blocks),
                       static_cast<unsigned int>(threads_per_block),
                       shared_bytes, stream>>>(left, right, element_count,
                                               workspace.first.data());
  check_last_kernel("dot_partial_kernel");

  const double* input = workspace.first.data();
  double* output = workspace.second.data();
  while (blocks > 1) {
    const std::size_t next_blocks =
        reduction_block_count(blocks, threads_per_block);
    sum_partial_kernel<<<static_cast<unsigned int>(next_blocks),
                         static_cast<unsigned int>(threads_per_block),
                         shared_bytes, stream>>>(input, blocks, output);
    check_last_kernel("sum_partial_kernel");
    blocks = next_blocks;
    input = output;
    output = output == workspace.first.data() ? workspace.second.data()
                                               : workspace.first.data();
  }

  double result = 0.0;
  const auto sync_start = std::chrono::steady_clock::now();
  check(cudaMemcpyAsync(&result, input, sizeof(double), cudaMemcpyDeviceToHost,
                        stream),
        "cudaMemcpyAsync(reduction result)");
  check(cudaStreamSynchronize(stream), "cudaStreamSynchronize(reduction)");
  if (scalar_sync_ms != nullptr) {
    *scalar_sync_ms += host_elapsed_ms(sync_start);
  }
  return result;
}

void launch_matvec(const double* matrix, const double* vector, double* output,
                   const std::size_t n, const std::size_t threads_per_block,
                   const cudaStream_t stream) {
  validate_threads_per_block(threads_per_block);
  const std::size_t shared_bytes = threads_per_block * sizeof(double);
  matvec_kernel<<<static_cast<unsigned int>(n),
                  static_cast<unsigned int>(threads_per_block), shared_bytes,
                  stream>>>(matrix, vector, output, n);
  check_last_kernel("matvec_kernel");
}

void launch_residual(const double* matrix, const double* rhs,
                     const double* solution, double* residual,
                     const std::size_t n,
                     const std::size_t threads_per_block,
                     const cudaStream_t stream) {
  validate_threads_per_block(threads_per_block);
  const std::size_t shared_bytes = threads_per_block * sizeof(double);
  residual_kernel<<<static_cast<unsigned int>(n),
                    static_cast<unsigned int>(threads_per_block),
                    shared_bytes, stream>>>(matrix, rhs, solution, residual, n);
  check_last_kernel("residual_kernel");
}

double host_elapsed_ms(const std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

}  // namespace pls::cuda::detail
