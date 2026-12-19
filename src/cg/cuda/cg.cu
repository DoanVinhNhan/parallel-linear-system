#include "pls/cg/cg.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstddef>

#include "../../common/backends/cuda/cuda_common.cuh"
#include "../shared/cg_common.hpp"

namespace pls::cg {

namespace {

__global__ void initialize_residual_kernel(const double* rhs,
                                           const double* product,
                                           double* residual,
                                           double* direction,
                                           const std::size_t n) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= n) {
    return;
  }
  const double value = rhs[index] - product[index];
  residual[index] = value;
  direction[index] = value;
}

__global__ void update_solution_residual_kernel(
    double* solution, double* residual, const double* direction,
    const double* product, const double alpha, const std::size_t n) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= n) {
    return;
  }
  solution[index] += alpha * direction[index];
  residual[index] -= alpha * product[index];
}

__global__ void update_direction_kernel(double* direction,
                                        const double* residual,
                                        const double beta,
                                        const std::size_t n) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < n) {
    direction[index] = residual[index] + beta * direction[index];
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
  const std::size_t launch_blocks =
      (n + config.threads_per_block - 1U) / config.threads_per_block;
  const double rhs_norm = metrics::l2_norm(problem.b);
  const double scale = detail::stopping_scale(problem.b, rhs_norm);

  SolveResult result;
  result.status = SolveStatus::max_iterations;

  const auto allocation_start = std::chrono::steady_clock::now();
  pls::cuda::detail::DeviceBuffer<double> device_matrix(
      problem.A.values().size());
  pls::cuda::detail::DeviceBuffer<double> device_rhs(n);
  pls::cuda::detail::DeviceBuffer<double> device_solution(n);
  pls::cuda::detail::DeviceBuffer<double> device_residual(n);
  pls::cuda::detail::DeviceBuffer<double> device_direction(n);
  pls::cuda::detail::DeviceBuffer<double> device_product(n);
  pls::cuda::detail::ReductionWorkspace reduction(n,
                                                  config.threads_per_block);
  result.allocation_ms =
      pls::cuda::detail::host_elapsed_ms(allocation_start);
  result.peak_device_bytes =
      matrix_bytes + (5U * vector_bytes) + reduction.first.bytes() +
      reduction.second.bytes();

  const auto h2d_start = std::chrono::steady_clock::now();
  pls::cuda::detail::check(
      cudaMemcpy(device_matrix.data(), problem.A.values().data(), matrix_bytes,
                 cudaMemcpyHostToDevice),
      "cudaMemcpy(CG matrix)");
  pls::cuda::detail::check(
      cudaMemcpy(device_rhs.data(), problem.b.data(), vector_bytes,
                 cudaMemcpyHostToDevice),
      "cudaMemcpy(CG rhs)");
  pls::cuda::detail::check(
      cudaMemcpy(device_solution.data(), problem.x0.data(), vector_bytes,
                 cudaMemcpyHostToDevice),
      "cudaMemcpy(CG initial guess)");
  result.h2d_ms = pls::cuda::detail::host_elapsed_ms(h2d_start);

  pls::cuda::detail::EventTimer solve_timer;
  solve_timer.start();
  pls::cuda::detail::launch_matvec(
      device_matrix.data(), device_solution.data(), device_product.data(), n,
      config.threads_per_block);
  initialize_residual_kernel<<<
      static_cast<unsigned int>(launch_blocks),
      static_cast<unsigned int>(config.threads_per_block)>>>(
      device_rhs.data(), device_product.data(), device_residual.data(),
      device_direction.data(), n);
  pls::cuda::detail::check_last_kernel("cg_initialize_residual_kernel");

  double residual_squared = pls::cuda::detail::device_dot(
      device_residual.data(), device_residual.data(), n,
      config.threads_per_block, reduction, &result.scalar_sync_ms);
  if (!std::isfinite(residual_squared)) {
    result.status = SolveStatus::numerical_breakdown;
    result.message = "CG initial residual is non-finite";
  } else if (std::sqrt(residual_squared) / scale <=
             config.relative_tolerance) {
    result.status = SolveStatus::success;
    result.message = "initial guess satisfies the configured residual tolerance";
  } else {
    for (std::size_t iteration = 1; iteration <= config.max_iterations;
         ++iteration) {
      pls::cuda::detail::launch_matvec(
          device_matrix.data(), device_direction.data(), device_product.data(),
          n, config.threads_per_block);
      const double denominator = pls::cuda::detail::device_dot(
          device_direction.data(), device_product.data(), n,
          config.threads_per_block, reduction, &result.scalar_sync_ms);
      if (!std::isfinite(denominator)) {
        result.status = SolveStatus::numerical_breakdown;
        result.iterations = iteration - 1U;
        result.message = "CG encountered non-finite p^T A p";
        break;
      }
      if (denominator <= 0.0) {
        result.status = SolveStatus::not_spd;
        result.iterations = iteration - 1U;
        result.message = "CG encountered non-positive p^T A p";
        break;
      }

      const double alpha = residual_squared / denominator;
      update_solution_residual_kernel<<<
          static_cast<unsigned int>(launch_blocks),
          static_cast<unsigned int>(config.threads_per_block)>>>(
          device_solution.data(), device_residual.data(),
          device_direction.data(), device_product.data(), alpha, n);
      pls::cuda::detail::check_last_kernel(
          "cg_update_solution_residual_kernel");

      const double next_residual_squared = pls::cuda::detail::device_dot(
          device_residual.data(), device_residual.data(), n,
          config.threads_per_block, reduction, &result.scalar_sync_ms);
      ++result.checks;
      if (!std::isfinite(next_residual_squared)) {
        result.status = SolveStatus::numerical_breakdown;
        result.iterations = iteration;
        result.message = "CG residual became non-finite";
        break;
      }
      if (std::sqrt(next_residual_squared) / scale <=
          config.relative_tolerance) {
        result.status = SolveStatus::success;
        result.iterations = iteration;
        result.message =
            "CG reached the configured recursive residual tolerance";
        break;
      }

      const double beta = next_residual_squared / residual_squared;
      update_direction_kernel<<<
          static_cast<unsigned int>(launch_blocks),
          static_cast<unsigned int>(config.threads_per_block)>>>(
          device_direction.data(), device_residual.data(), beta, n);
      pls::cuda::detail::check_last_kernel("cg_update_direction_kernel");
      residual_squared = next_residual_squared;

      if (iteration == config.max_iterations) {
        result.iterations = iteration;
        result.message = "CG reached the maximum iteration count";
      }
    }
  }

  result.solve_ms = solve_timer.stop();
  result.x.resize(n);
  const auto d2h_start = std::chrono::steady_clock::now();
  pls::cuda::detail::check(
      cudaMemcpy(result.x.data(), device_solution.data(), vector_bytes,
                 cudaMemcpyDeviceToHost),
      "cudaMemcpy(CG solution)");
  result.d2h_ms = pls::cuda::detail::host_elapsed_ms(d2h_start);

  if (validation::all_finite(result.x)) {
    detail::attach_true_residual(result, problem);
  }
  return result;
}

}  // namespace pls::cg
