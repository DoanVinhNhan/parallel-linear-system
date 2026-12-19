#include "pls/cg/cg.hpp"

#ifdef PLS_HAS_MPI

#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <utility>

#include "pls/common/mpi_support.hpp"

#include "../shared/cg_common.hpp"

namespace pls::cg {
namespace {

void allgather_local_segment(Vector& global,
                             const mpi_support::Partition& partition,
                             const MPI_Comm communicator,
                             double* const communication_seconds) {
  const double start = MPI_Wtime();
  mpi_support::check(
      MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, global.data(),
                     partition.counts.data(),
                     partition.displacements.data(), MPI_DOUBLE, communicator),
      "MPI_Allgatherv(CG vector)");
  *communication_seconds += MPI_Wtime() - start;
}

void gather_solution(const Vector& local, Vector& root_solution,
                     const mpi_support::Partition& partition,
                     const int process_rank, const int root,
                     const MPI_Comm communicator,
                     double* const communication_seconds) {
  if (process_rank == root) {
    root_solution.resize(partition.global_size);
  }
  const double start = MPI_Wtime();
  mpi_support::check(
      MPI_Gatherv(local.data(),
                  partition.counts[static_cast<std::size_t>(process_rank)],
                  MPI_DOUBLE,
                  process_rank == root ? root_solution.data() : nullptr,
                  partition.counts.data(), partition.displacements.data(),
                  MPI_DOUBLE, root, communicator),
      "MPI_Gatherv(CG solution)");
  *communication_seconds += MPI_Wtime() - start;
}

double local_dot(const Vector& left, const Vector& right) {
  double value = 0.0;
  for (std::size_t index = 0; index < left.size(); ++index) {
    value += left[index] * right[index];
  }
  return value;
}

void finish_timing(SolveResult& result, const double start,
                   const double communication_seconds,
                   const MPI_Comm communicator) {
  const double local_elapsed_ms = (MPI_Wtime() - start) * 1000.0;
  result.solve_ms = mpi_support::allreduce_max(local_elapsed_ms, communicator);
  result.communication_ms =
      mpi_support::allreduce_max(communication_seconds, communicator) * 1000.0;
}

void attach_root_residual(SolveResult& result, const LinearProblem& problem,
                          const int process_rank, const int root) {
  if (process_rank == root) {
    detail::attach_true_residual(result, problem);
  }
}

}  // namespace

SolveResult solve_mpi(const LinearProblem& problem, const SolveConfig& config,
                      const MPI_Comm communicator, const int root) {
  const int process_rank = mpi_support::rank(communicator);
  double communication_seconds = 0.0;
  std::optional<std::string> root_error;
  if (process_rank == root) {
    root_error = detail::validate(problem, config);
  }
  if (const auto error = mpi_support::broadcast_root_error(
          root_error, root, communicator, &communication_seconds)) {
    SolveResult result = detail::invalid_result(*error);
    result.communication_ms = communication_seconds * 1000.0;
    return result;
  }

  const std::size_t n = mpi_support::broadcast_size(
      process_rank == root ? problem.A.n() : 0U, root, communicator,
      &communication_seconds);
  const mpi_support::Partition partition =
      mpi_support::contiguous_partition(n, communicator);
  const std::vector<int> matrix_counts =
      mpi_support::scaled_counts(partition, n);
  const std::vector<int> matrix_displacements =
      mpi_support::scaled_displacements(partition, n);
  Vector local_matrix(partition.local_size * n);
  Vector local_rhs(partition.local_size);
  Vector full_x = process_rank == root ? problem.x0 : Vector(n, 0.0);

  double communication_start = MPI_Wtime();
  mpi_support::check(MPI_Barrier(communicator), "MPI_Barrier(CG start)");
  communication_seconds += MPI_Wtime() - communication_start;
  const double start = MPI_Wtime();
  communication_start = MPI_Wtime();
  mpi_support::check(
      MPI_Scatterv(process_rank == root ? problem.A.values().data() : nullptr,
                   matrix_counts.data(), matrix_displacements.data(), MPI_DOUBLE,
                   local_matrix.data(),
                   matrix_counts[static_cast<std::size_t>(process_rank)],
                   MPI_DOUBLE, root, communicator),
      "MPI_Scatterv(CG matrix)");
  communication_seconds += MPI_Wtime() - communication_start;
  communication_start = MPI_Wtime();
  mpi_support::check(
      MPI_Scatterv(process_rank == root ? problem.b.data() : nullptr,
                   partition.counts.data(), partition.displacements.data(),
                   MPI_DOUBLE, local_rhs.data(),
                   partition.counts[static_cast<std::size_t>(process_rank)],
                   MPI_DOUBLE, root, communicator),
      "MPI_Scatterv(CG rhs)");
  communication_seconds += MPI_Wtime() - communication_start;
  mpi_support::broadcast_vector(full_x, root, communicator,
                                &communication_seconds);

  Vector local_x(partition.local_size);
  Vector residual(partition.local_size, 0.0);
  Vector product(partition.local_size, 0.0);
  for (std::size_t local_row = 0; local_row < partition.local_size;
       ++local_row) {
    const std::size_t offset = local_row * n;
    double matrix_product = 0.0;
    for (std::size_t column = 0; column < n; ++column) {
      matrix_product += local_matrix[offset + column] * full_x[column];
    }
    local_x[local_row] = full_x[partition.local_begin + local_row];
    residual[local_row] = local_rhs[local_row] - matrix_product;
  }

  const std::array<double, 2> initial_norms = mpi_support::allreduce_sum_pair(
      {local_dot(residual, residual), local_dot(local_rhs, local_rhs)},
      communicator, &communication_seconds);
  double residual_squared = initial_norms[0];
  const double rhs_squared = initial_norms[1];
  const double scale = rhs_squared == 0.0 ? 1.0 : std::sqrt(rhs_squared);
  Vector full_direction = std::move(full_x);
  for (std::size_t local_row = 0; local_row < partition.local_size;
       ++local_row) {
    full_direction[partition.local_begin + local_row] = residual[local_row];
  }

  SolveResult result;
  if (std::sqrt(residual_squared) / scale <= config.relative_tolerance) {
    result.status = SolveStatus::success;
    gather_solution(local_x, result.x, partition, process_rank, root,
                    communicator, &communication_seconds);
    result.message =
        "initial guess satisfies the configured residual tolerance";
    attach_root_residual(result, problem, process_rank, root);
    finish_timing(result, start, communication_seconds, communicator);
    return result;
  }
  allgather_local_segment(full_direction, partition, communicator,
                          &communication_seconds);

  for (std::size_t iteration = 1; iteration <= config.max_iterations;
       ++iteration) {
    for (std::size_t local_row = 0; local_row < partition.local_size;
         ++local_row) {
      const std::size_t offset = local_row * n;
      double value = 0.0;
      for (std::size_t column = 0; column < n; ++column) {
        value += local_matrix[offset + column] * full_direction[column];
      }
      product[local_row] = value;
    }

    double local_denominator = 0.0;
    for (std::size_t index = 0; index < partition.local_size; ++index) {
      local_denominator +=
          full_direction[partition.local_begin + index] * product[index];
    }
    const double denominator = mpi_support::allreduce_sum(
        local_denominator, communicator, &communication_seconds);
    if (!std::isfinite(denominator) || denominator <= 0.0) {
      result.status = std::isfinite(denominator) ? SolveStatus::not_spd
                                                 : SolveStatus::numerical_breakdown;
      gather_solution(local_x, result.x, partition, process_rank, root,
                      communicator, &communication_seconds);
      result.iterations = iteration - 1;
      result.message = std::isfinite(denominator)
                           ? "MPI CG encountered non-positive p^T A p"
                           : "MPI CG encountered non-finite p^T A p";
      attach_root_residual(result, problem, process_rank, root);
      finish_timing(result, start, communication_seconds, communicator);
      return result;
    }

    const double alpha = residual_squared / denominator;
    double local_invalid_count = 0.0;
    for (std::size_t index = 0; index < partition.local_size; ++index) {
      local_x[index] +=
          alpha * full_direction[partition.local_begin + index];
      residual[index] -= alpha * product[index];
      if (!std::isfinite(local_x[index]) || !std::isfinite(residual[index])) {
        local_invalid_count = 1.0;
      }
    }
    const std::array<double, 2> residual_state =
        mpi_support::allreduce_sum_pair(
            {local_dot(residual, residual), local_invalid_count}, communicator,
            &communication_seconds);
    const double next_residual_squared = residual_state[0];
    ++result.checks;
    if (residual_state[1] != 0.0 ||
        !std::isfinite(next_residual_squared)) {
      result.status = SolveStatus::numerical_breakdown;
      gather_solution(local_x, result.x, partition, process_rank, root,
                      communicator, &communication_seconds);
      result.iterations = iteration;
      result.message = "MPI CG residual became non-finite";
      attach_root_residual(result, problem, process_rank, root);
      finish_timing(result, start, communication_seconds, communicator);
      return result;
    }

    if (std::sqrt(next_residual_squared) / scale <=
        config.relative_tolerance) {
      result.status = SolveStatus::success;
      gather_solution(local_x, result.x, partition, process_rank, root,
                      communicator, &communication_seconds);
      result.iterations = iteration;
      result.message =
          "MPI CG reached the configured recursive residual tolerance";
      attach_root_residual(result, problem, process_rank, root);
      finish_timing(result, start, communication_seconds, communicator);
      return result;
    }

    if (iteration == config.max_iterations) {
      continue;
    }

    const double beta = next_residual_squared / residual_squared;
    for (std::size_t index = 0; index < partition.local_size; ++index) {
      double& direction = full_direction[partition.local_begin + index];
      direction = residual[index] + beta * direction;
    }
    residual_squared = next_residual_squared;
    allgather_local_segment(full_direction, partition, communicator,
                            &communication_seconds);
  }

  result.status = SolveStatus::max_iterations;
  gather_solution(local_x, result.x, partition, process_rank, root,
                  communicator, &communication_seconds);
  result.iterations = config.max_iterations;
  result.message = "MPI CG reached the maximum iteration count";
  attach_root_residual(result, problem, process_rank, root);
  finish_timing(result, start, communication_seconds, communicator);
  return result;
}

}  // namespace pls::cg

#endif
