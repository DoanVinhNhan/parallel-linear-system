#include "pls/jacobi/jacobi.hpp"

#ifdef PLS_HAS_MPI

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <utility>

#include "pls/common/mpi_support.hpp"
#include "pls/common/validation.hpp"

#include "../shared/jacobi_common.hpp"

namespace pls::jacobi {
namespace {

struct ResidualValue {
  double l2{0.0};
  std::optional<double> relative_l2{};
};

ResidualValue distributed_residual(
    const Vector& local_matrix, const Vector& local_rhs,
    const Vector& solution, const mpi_support::Partition& partition,
    const MPI_Comm communicator, double* const communication_seconds) {
  const std::size_t n = partition.global_size;
  double local_residual_squared = 0.0;
  double local_rhs_squared = 0.0;
  for (std::size_t local_row = 0; local_row < partition.local_size;
       ++local_row) {
    const std::size_t offset = local_row * n;
    double product = 0.0;
    for (std::size_t column = 0; column < n; ++column) {
      product += local_matrix[offset + column] * solution[column];
    }
    const double difference = local_rhs[local_row] - product;
    local_residual_squared += difference * difference;
    local_rhs_squared += local_rhs[local_row] * local_rhs[local_row];
  }
  const double residual_squared = mpi_support::allreduce_sum(
      local_residual_squared, communicator, communication_seconds);
  const double rhs_squared = mpi_support::allreduce_sum(
      local_rhs_squared, communicator, communication_seconds);
  ResidualValue result;
  result.l2 = std::sqrt(residual_squared);
  if (rhs_squared != 0.0) {
    result.relative_l2 = result.l2 / std::sqrt(rhs_squared);
  }
  return result;
}

void finish_timing(SolveResult& result, const double start,
                   const double communication_seconds,
                   const MPI_Comm communicator) {
  const double local_elapsed_ms = (MPI_Wtime() - start) * 1000.0;
  result.solve_ms = mpi_support::allreduce_max(local_elapsed_ms, communicator);
  result.communication_ms =
      mpi_support::allreduce_max(communication_seconds, communicator) * 1000.0;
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
  Vector current = process_rank == root ? problem.x0 : Vector(n, 0.0);
  Vector next(n, 0.0);

  double communication_start = MPI_Wtime();
  mpi_support::check(MPI_Barrier(communicator), "MPI_Barrier(Jacobi start)");
  communication_seconds += MPI_Wtime() - communication_start;
  const double start = MPI_Wtime();
  communication_start = MPI_Wtime();
  mpi_support::check(
      MPI_Scatterv(process_rank == root ? problem.A.values().data() : nullptr,
                   matrix_counts.data(), matrix_displacements.data(), MPI_DOUBLE,
                   local_matrix.data(),
                   matrix_counts[static_cast<std::size_t>(process_rank)],
                   MPI_DOUBLE, root, communicator),
      "MPI_Scatterv(Jacobi matrix)");
  communication_seconds += MPI_Wtime() - communication_start;
  communication_start = MPI_Wtime();
  mpi_support::check(
      MPI_Scatterv(process_rank == root ? problem.b.data() : nullptr,
                   partition.counts.data(), partition.displacements.data(),
                   MPI_DOUBLE, local_rhs.data(),
                   partition.counts[static_cast<std::size_t>(process_rank)],
                   MPI_DOUBLE, root, communicator),
      "MPI_Scatterv(Jacobi rhs)");
  communication_seconds += MPI_Wtime() - communication_start;
  mpi_support::broadcast_vector(current, root, communicator,
                                &communication_seconds);

  SolveResult result;
  result.status = SolveStatus::max_iterations;
  Vector local_next(partition.local_size, 0.0);
  for (std::size_t iteration = 1; iteration <= config.max_iterations;
       ++iteration) {
    int local_finite = 1;
    for (std::size_t local_row = 0; local_row < partition.local_size;
         ++local_row) {
      const std::size_t global_row = partition.local_begin + local_row;
      const std::size_t offset = local_row * n;
      double off_diagonal_sum = 0.0;
      for (std::size_t column = 0; column < n; ++column) {
        if (column != global_row) {
          off_diagonal_sum += local_matrix[offset + column] * current[column];
        }
      }
      local_next[local_row] =
          (local_rhs[local_row] - off_diagonal_sum) /
          local_matrix[offset + global_row];
      if (!std::isfinite(local_next[local_row])) {
        local_finite = 0;
      }
    }

    communication_start = MPI_Wtime();
    mpi_support::check(
        MPI_Allgatherv(local_next.data(),
                       partition.counts[static_cast<std::size_t>(process_rank)],
                       MPI_DOUBLE, next.data(), partition.counts.data(),
                       partition.displacements.data(), MPI_DOUBLE, communicator),
        "MPI_Allgatherv(Jacobi iterate)");
    communication_seconds += MPI_Wtime() - communication_start;
    const int all_finite = mpi_support::allreduce_min(
        local_finite, communicator, &communication_seconds);
    if (all_finite == 0) {
      result.status = SolveStatus::numerical_breakdown;
      if (process_rank == root) {
        result.x = next;
      }
      result.iterations = iteration;
      result.message = "Jacobi produced NaN or infinity";
      finish_timing(result, start, communication_seconds, communicator);
      return result;
    }

    const bool should_check = iteration % config.check_every == 0 ||
                              iteration == config.max_iterations;
    if (should_check) {
      ++result.checks;
      const ResidualValue measured = distributed_residual(
          local_matrix, local_rhs, next, partition, communicator,
          &communication_seconds);
      const double stopping_value =
          measured.relative_l2.value_or(measured.l2);
      if (stopping_value <= config.relative_tolerance) {
        result.status = SolveStatus::success;
        if (process_rank == root) {
          result.x = next;
        }
        result.iterations = iteration;
        result.residual_l2 = measured.l2;
        result.relative_residual_l2 = measured.relative_l2;
        result.message =
            "MPI Jacobi reached the configured residual tolerance";
        finish_timing(result, start, communication_seconds, communicator);
        return result;
      }
    }
    std::swap(current, next);
  }

  if (process_rank == root) {
    result.x = current;
  }
  result.iterations = config.max_iterations;
  result.message = "MPI Jacobi reached the maximum iteration count";
  const ResidualValue measured = distributed_residual(
      local_matrix, local_rhs, current, partition, communicator,
      &communication_seconds);
  result.residual_l2 = measured.l2;
  result.relative_residual_l2 = measured.relative_l2;
  finish_timing(result, start, communication_seconds, communicator);
  return result;
}

}  // namespace pls::jacobi

#endif
