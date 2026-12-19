#include "pls/cholesky/cholesky.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>

#include "../../common/backends/cuda/cuda_common.cuh"
#include "../shared/cholesky_common.hpp"

namespace pls::cholesky {

namespace {

constexpr unsigned int kTrailingTile = 16U;

__global__ void factor_diagonal_kernel(double* factor, const std::size_t n,
                                       const std::size_t begin,
                                       const std::size_t end, int* status) {
  extern __shared__ double shared[];
  if (blockIdx.x != 0U || *status != 0) {
    return;
  }
  for (std::size_t column = begin; column < end; ++column) {
    double diagonal_update = 0.0;
    for (std::size_t inner = begin + threadIdx.x; inner < column;
         inner += blockDim.x) {
      const double value = factor[column * n + inner];
      diagonal_update += value * value;
    }
    diagonal_update =
        pls::cuda::detail::block_reduce_sum(diagonal_update, shared);
    const std::size_t diagonal_index = column * n + column;
    if (threadIdx.x == 0U) {
      const double diagonal = factor[diagonal_index] - diagonal_update;
      if (!isfinite(diagonal) || diagonal <= 0.0) {
        *status = 1;
      } else {
        factor[diagonal_index] = sqrt(diagonal);
      }
    }
    __syncthreads();
    if (*status != 0) {
      return;
    }

    for (std::size_t row = column + 1U + threadIdx.x; row < end;
         row += blockDim.x) {
      double update = 0.0;
      for (std::size_t inner = begin; inner < column; ++inner) {
        update += factor[row * n + inner] * factor[column * n + inner];
      }
      factor[row * n + column] =
          (factor[row * n + column] - update) /
          factor[diagonal_index];
    }
    __syncthreads();
  }
}

__global__ void solve_panel_kernel(double* factor, const std::size_t n,
                                   const std::size_t panel_begin,
                                   const std::size_t panel_end, int* status) {
  extern __shared__ double shared[];
  if (*status != 0) {
    return;
  }
  const std::size_t row = panel_end + blockIdx.x;
  if (row >= n) {
    return;
  }
  for (std::size_t column = panel_begin; column < panel_end; ++column) {
    double update = 0.0;
    for (std::size_t inner = panel_begin + threadIdx.x; inner < column;
         inner += blockDim.x) {
      update += factor[row * n + inner] * factor[column * n + inner];
    }
    update = pls::cuda::detail::block_reduce_sum(update, shared);
    if (threadIdx.x == 0U) {
      factor[row * n + column] =
          (factor[row * n + column] - update) /
          factor[column * n + column];
    }
    __syncthreads();
  }
}

__global__ void update_trailing_kernel(
    double* factor, const std::size_t n, const std::size_t panel_begin,
    const std::size_t panel_end, int* status) {
  __shared__ double row_panel[kTrailingTile][kTrailingTile];
  __shared__ double column_panel[kTrailingTile][kTrailingTile];
  if (*status != 0 || blockIdx.x > blockIdx.y) {
    return;
  }
  const unsigned int local_column = threadIdx.x;
  const unsigned int local_row = threadIdx.y;
  const std::size_t row = panel_end +
                          static_cast<std::size_t>(blockIdx.y) *
                              kTrailingTile +
                          local_row;
  const std::size_t column = panel_end +
                             static_cast<std::size_t>(blockIdx.x) *
                                 kTrailingTile +
                             local_column;
  const std::size_t column_loader =
      panel_end + static_cast<std::size_t>(blockIdx.x) * kTrailingTile +
      local_row;

  double update = 0.0;
  for (std::size_t tile_begin = panel_begin; tile_begin < panel_end;
       tile_begin += kTrailingTile) {
    const std::size_t remaining = panel_end - tile_begin;
    const std::size_t tile_width =
        remaining < kTrailingTile ? remaining : kTrailingTile;
    row_panel[local_row][local_column] =
        row < n && local_column < tile_width
            ? factor[row * n + tile_begin + local_column]
            : 0.0;
    column_panel[local_row][local_column] =
        column_loader < n && local_column < tile_width
            ? factor[column_loader * n + tile_begin + local_column]
            : 0.0;
    __syncthreads();
    for (std::size_t inner = 0; inner < tile_width; ++inner) {
      update += row_panel[local_row][inner] *
                column_panel[local_column][inner];
    }
    __syncthreads();
  }

  if (row < n && column < n && column <= row) {
    factor[row * n + column] -= update;
  }
}

__global__ void forward_solve_kernel(const double* factor, const double* rhs,
                                     double* intermediate,
                                     const std::size_t n) {
  extern __shared__ double shared[];
  for (std::size_t row = 0; row < n; ++row) {
    double update = 0.0;
    for (std::size_t column = threadIdx.x; column < row;
         column += blockDim.x) {
      update += factor[row * n + column] * intermediate[column];
    }
    update = pls::cuda::detail::block_reduce_sum(update, shared);
    if (threadIdx.x == 0U) {
      intermediate[row] =
          (rhs[row] - update) / factor[row * n + row];
    }
    __syncthreads();
  }
}

__global__ void backward_solve_kernel(const double* factor,
                                      const double* intermediate,
                                      double* solution,
                                      const std::size_t n) {
  extern __shared__ double shared[];
  for (std::size_t reverse = n; reverse > 0; --reverse) {
    const std::size_t row = reverse - 1U;
    double update = 0.0;
    for (std::size_t column = row + 1U + threadIdx.x; column < n;
         column += blockDim.x) {
      update += factor[column * n + row] * solution[column];
    }
    update = pls::cuda::detail::block_reduce_sum(update, shared);
    if (threadIdx.x == 0U) {
      solution[row] =
          (intermediate[row] - update) / factor[row * n + row];
    }
    __syncthreads();
  }
}

}  // namespace

SolveResult solve_cuda(const LinearProblem& problem, const SolveConfig& config) {
  if (const auto error = detail::validate(problem, config)) {
    return detail::invalid_result(*error);
  }
  try {
    pls::cuda::detail::validate_threads_per_block(config.threads_per_block);
  } catch (const std::invalid_argument& error) {
    return detail::invalid_result(error.what());
  }

  const std::size_t n = problem.A.n();
  const std::size_t vector_bytes = n * sizeof(double);
  const std::size_t matrix_bytes = problem.A.values().size() * sizeof(double);
  SolveResult result;

  const auto allocation_start = std::chrono::steady_clock::now();
  pls::cuda::detail::DeviceBuffer<double> device_factor(
      problem.A.values().size());
  pls::cuda::detail::DeviceBuffer<double> device_rhs(n);
  pls::cuda::detail::DeviceBuffer<double> device_intermediate(n);
  pls::cuda::detail::DeviceBuffer<double> device_solution(n);
  pls::cuda::detail::DeviceBuffer<int> device_status(1);
  result.allocation_ms =
      pls::cuda::detail::host_elapsed_ms(allocation_start);
  result.peak_device_bytes =
      matrix_bytes + (3U * vector_bytes) + sizeof(int);

  const auto h2d_start = std::chrono::steady_clock::now();
  pls::cuda::detail::check(
      cudaMemcpy(device_factor.data(), problem.A.values().data(), matrix_bytes,
                 cudaMemcpyHostToDevice),
      "cudaMemcpy(Cholesky matrix)");
  pls::cuda::detail::check(
      cudaMemcpy(device_rhs.data(), problem.b.data(), vector_bytes,
                 cudaMemcpyHostToDevice),
      "cudaMemcpy(Cholesky rhs)");
  pls::cuda::detail::check(cudaMemset(device_status.data(), 0, sizeof(int)),
                           "cudaMemset(Cholesky status)");
  result.h2d_ms = pls::cuda::detail::host_elapsed_ms(h2d_start);

  pls::cuda::detail::EventTimer solve_timer;
  solve_timer.start();
  const std::size_t shared_bytes = config.threads_per_block * sizeof(double);
  const dim3 trailing_threads(kTrailingTile, kTrailingTile);
  for (std::size_t panel = 0; panel < n; panel += config.block_size) {
    const std::size_t panel_end = std::min(n, panel + config.block_size);
    factor_diagonal_kernel<<<
        1, static_cast<unsigned int>(config.threads_per_block), shared_bytes>>>(
        device_factor.data(), n, panel, panel_end, device_status.data());
    pls::cuda::detail::check_last_kernel("cholesky_factor_diagonal_kernel");

    const std::size_t remaining = n - panel_end;
    if (remaining == 0) {
      continue;
    }
    solve_panel_kernel<<<
        static_cast<unsigned int>(remaining),
        static_cast<unsigned int>(config.threads_per_block), shared_bytes>>>(
        device_factor.data(), n, panel, panel_end, device_status.data());
    pls::cuda::detail::check_last_kernel("cholesky_solve_panel_kernel");

    const unsigned int trailing_blocks = static_cast<unsigned int>(
        (remaining + kTrailingTile - 1U) / kTrailingTile);
    update_trailing_kernel<<<dim3(trailing_blocks, trailing_blocks),
                             trailing_threads>>>(
        device_factor.data(), n, panel, panel_end, device_status.data());
    pls::cuda::detail::check_last_kernel("cholesky_update_trailing_kernel");
  }

  int factor_status = 0;
  const auto status_sync_start = std::chrono::steady_clock::now();
  pls::cuda::detail::check(
      cudaMemcpy(&factor_status, device_status.data(), sizeof(int),
                 cudaMemcpyDeviceToHost),
      "cudaMemcpy(Cholesky status)");
  result.scalar_sync_ms =
      pls::cuda::detail::host_elapsed_ms(status_sync_start);
  if (factor_status != 0) {
    result.status = SolveStatus::not_spd;
    result.message = "Cholesky found a non-positive diagonal pivot";
    result.solve_ms = solve_timer.stop();
    return result;
  }

  forward_solve_kernel<<<
      1, static_cast<unsigned int>(config.threads_per_block), shared_bytes>>>(
      device_factor.data(), device_rhs.data(), device_intermediate.data(), n);
  pls::cuda::detail::check_last_kernel("cholesky_forward_solve_kernel");
  backward_solve_kernel<<<
      1, static_cast<unsigned int>(config.threads_per_block), shared_bytes>>>(
      device_factor.data(), device_intermediate.data(), device_solution.data(),
      n);
  pls::cuda::detail::check_last_kernel("cholesky_backward_solve_kernel");
  result.solve_ms = solve_timer.stop();

  result.x.resize(n);
  const auto d2h_start = std::chrono::steady_clock::now();
  pls::cuda::detail::check(
      cudaMemcpy(result.x.data(), device_solution.data(), vector_bytes,
                 cudaMemcpyDeviceToHost),
      "cudaMemcpy(Cholesky solution)");
  result.d2h_ms = pls::cuda::detail::host_elapsed_ms(d2h_start);
  result.iterations = 1;
  result.checks = 1;

  if (!validation::all_finite(result.x)) {
    result.status = SolveStatus::numerical_breakdown;
    result.message = "Cholesky solve produced NaN or infinity";
    return result;
  }
  result.status = SolveStatus::success;
  result.message =
      "CUDA blocked Cholesky factorization and triangular solves completed";
  detail::attach_residual(result, problem);
  return result;
}

}  // namespace pls::cholesky
