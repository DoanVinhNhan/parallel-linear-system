#include "pls/jacobi/jacobi.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <utility>

#include "../../common/backends/cuda/cuda_common.cuh"
#include "../shared/jacobi_common.hpp"

namespace pls::jacobi {

namespace {

__global__ void jacobi_update_kernel(const double* matrix, const double* rhs,
                                     const double* current, double* next,
                                     const std::size_t n, int* nonfinite) {
  extern __shared__ double shared[];
  const std::size_t row = blockIdx.x;
  if (row >= n) {
    return;
  }
  const std::size_t offset = row * n;
  double partial = 0.0;
  for (std::size_t column = threadIdx.x; column < n; column += blockDim.x) {
    if (column != row) {
      partial += matrix[offset + column] * current[column];
    }
  }
  const double off_diagonal_sum =
      pls::cuda::detail::block_reduce_sum(partial, shared);
  if (threadIdx.x == 0U) {
    const double value =
        (rhs[row] - off_diagonal_sum) / matrix[offset + row];
    next[row] = value;
    if (!isfinite(value)) {
      atomicExch(nonfinite, 1);
    }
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
  const std::size_t shared_bytes =
      config.threads_per_block * sizeof(double);
  const double rhs_norm = metrics::l2_norm(problem.b);
  const double scale = rhs_norm == 0.0 ? 1.0 : rhs_norm;

  SolveResult result;
  result.status = SolveStatus::max_iterations;

  const auto allocation_start = std::chrono::steady_clock::now();
  pls::cuda::detail::DeviceBuffer<double> device_matrix(
      problem.A.values().size());
  pls::cuda::detail::DeviceBuffer<double> device_rhs(n);
  pls::cuda::detail::DeviceBuffer<double> device_current(n);
  pls::cuda::detail::DeviceBuffer<double> device_next(n);
  pls::cuda::detail::DeviceBuffer<double> device_residual(n);
  pls::cuda::detail::DeviceBuffer<int> device_nonfinite(1);
  pls::cuda::detail::ReductionWorkspace reduction(n,
                                                  config.threads_per_block);
  result.allocation_ms =
      pls::cuda::detail::host_elapsed_ms(allocation_start);
  result.peak_device_bytes =
      matrix_bytes + (4U * vector_bytes) + sizeof(int) +
      reduction.first.bytes() + reduction.second.bytes();

  const auto h2d_start = std::chrono::steady_clock::now();
  pls::cuda::detail::check(
      cudaMemcpy(device_matrix.data(), problem.A.values().data(), matrix_bytes,
                 cudaMemcpyHostToDevice),
      "cudaMemcpy(Jacobi matrix)");
  pls::cuda::detail::check(
      cudaMemcpy(device_rhs.data(), problem.b.data(), vector_bytes,
                 cudaMemcpyHostToDevice),
      "cudaMemcpy(Jacobi rhs)");
  pls::cuda::detail::check(
      cudaMemcpy(device_current.data(), problem.x0.data(), vector_bytes,
                 cudaMemcpyHostToDevice),
      "cudaMemcpy(Jacobi initial guess)");
  pls::cuda::detail::check(cudaMemset(device_nonfinite.data(), 0, sizeof(int)),
                           "cudaMemset(Jacobi nonfinite flag)");
  result.h2d_ms = pls::cuda::detail::host_elapsed_ms(h2d_start);

  double* current = device_current.data();
  double* next = device_next.data();
  double* final_solution = current;
  pls::cuda::detail::EventTimer solve_timer;
  solve_timer.start();

  for (std::size_t iteration = 1; iteration <= config.max_iterations;
       ++iteration) {
    jacobi_update_kernel<<<static_cast<unsigned int>(n),
                           static_cast<unsigned int>(config.threads_per_block),
                           shared_bytes>>>(device_matrix.data(),
                                           device_rhs.data(), current, next, n,
                                           device_nonfinite.data());
    pls::cuda::detail::check_last_kernel("jacobi_update_kernel");

    const bool should_check =
        iteration % config.check_every == 0 ||
        iteration == config.max_iterations;
    if (should_check) {
      ++result.checks;
      int nonfinite = 0;
      const auto sync_start = std::chrono::steady_clock::now();
      pls::cuda::detail::check(
          cudaMemcpy(&nonfinite, device_nonfinite.data(), sizeof(int),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy(Jacobi nonfinite flag)");
      result.scalar_sync_ms +=
          pls::cuda::detail::host_elapsed_ms(sync_start);
      if (nonfinite != 0) {
        result.status = SolveStatus::numerical_breakdown;
        result.iterations = iteration;
        result.message = "Jacobi produced NaN or infinity";
        final_solution = next;
        break;
      }

      pls::cuda::detail::launch_residual(
          device_matrix.data(), device_rhs.data(), next,
          device_residual.data(), n, config.threads_per_block);
      const double residual_squared = pls::cuda::detail::device_dot(
          device_residual.data(), device_residual.data(), n,
          config.threads_per_block, reduction, &result.scalar_sync_ms);
      if (!std::isfinite(residual_squared)) {
        result.status = SolveStatus::numerical_breakdown;
        result.iterations = iteration;
        result.message = "Jacobi residual became non-finite";
        final_solution = next;
        break;
      }
      if (std::sqrt(residual_squared) / scale <=
          config.relative_tolerance) {
        result.status = SolveStatus::success;
        result.iterations = iteration;
        result.message = "Jacobi reached the configured residual tolerance";
        final_solution = next;
        break;
      }
    }

    std::swap(current, next);
    final_solution = current;
    if (iteration == config.max_iterations) {
      result.iterations = iteration;
      result.message = "Jacobi reached the maximum iteration count";
    }
  }

  result.solve_ms = solve_timer.stop();
  result.x.resize(n);
  const auto d2h_start = std::chrono::steady_clock::now();
  pls::cuda::detail::check(
      cudaMemcpy(result.x.data(), final_solution, vector_bytes,
                 cudaMemcpyDeviceToHost),
      "cudaMemcpy(Jacobi solution)");
  result.d2h_ms = pls::cuda::detail::host_elapsed_ms(d2h_start);

  if (validation::all_finite(result.x)) {
    detail::attach_residual(result, problem.A, problem.b);
  }
  return result;
}

}  // namespace pls::jacobi
