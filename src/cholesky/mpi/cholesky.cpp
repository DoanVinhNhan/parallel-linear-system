#include "pls/cholesky/cholesky.hpp"

#ifdef PLS_HAS_MPI

#include <algorithm>
#include <climits>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "pls/common/mpi_support.hpp"
#include "pls/common/validation.hpp"

#include "../shared/cholesky_common.hpp"

namespace pls::cholesky {
namespace {

bool factor_diagonal_panel(Vector& diagonal, const std::size_t width) {
  for (std::size_t column = 0; column < width; ++column) {
    double update = 0.0;
    for (std::size_t inner = 0; inner < column; ++inner) {
      const double value = diagonal[column * width + inner];
      update += value * value;
    }
    const double pivot = diagonal[column * width + column] - update;
    if (!std::isfinite(pivot) || pivot <= 0.0) {
      return false;
    }
    diagonal[column * width + column] = std::sqrt(pivot);
    for (std::size_t row = column + 1; row < width; ++row) {
      double row_update = 0.0;
      for (std::size_t inner = 0; inner < column; ++inner) {
        row_update += diagonal[row * width + inner] *
                      diagonal[column * width + inner];
      }
      diagonal[row * width + column] =
          (diagonal[row * width + column] - row_update) /
          diagonal[column * width + column];
    }
  }
  return true;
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
  Vector local_factor(partition.local_size * n);

  double communication_start = MPI_Wtime();
  mpi_support::check(MPI_Barrier(communicator),
                     "MPI_Barrier(Cholesky start)");
  communication_seconds += MPI_Wtime() - communication_start;
  const double start = MPI_Wtime();
  communication_start = MPI_Wtime();
  mpi_support::check(
      MPI_Scatterv(process_rank == root ? problem.A.values().data() : nullptr,
                   matrix_counts.data(), matrix_displacements.data(), MPI_DOUBLE,
                   local_factor.data(),
                   matrix_counts[static_cast<std::size_t>(process_rank)],
                   MPI_DOUBLE, root, communicator),
      "MPI_Scatterv(Cholesky matrix)");
  communication_seconds += MPI_Wtime() - communication_start;

  SolveResult result;
  for (std::size_t panel = 0; panel < n; panel += config.block_size) {
    const std::size_t panel_end = std::min(n, panel + config.block_size);
    const std::size_t width = panel_end - panel;
    if (width != 0 && width > static_cast<std::size_t>(INT_MAX) / width) {
      throw std::overflow_error("Cholesky panel exceeds MPI int range");
    }

    Vector local_diagonal(width * width, 0.0);
    for (std::size_t local_row = 0; local_row < partition.local_size;
         ++local_row) {
      const std::size_t global_row = partition.local_begin + local_row;
      if (global_row < panel || global_row >= panel_end) {
        continue;
      }
      const std::size_t block_row = global_row - panel;
      for (std::size_t block_column = 0; block_column <= block_row;
           ++block_column) {
        local_diagonal[block_row * width + block_column] =
            local_factor[local_row * n + panel + block_column];
      }
    }

    Vector diagonal(width * width, 0.0);
    communication_start = MPI_Wtime();
    mpi_support::check(
        MPI_Allreduce(local_diagonal.data(), diagonal.data(),
                      static_cast<int>(width * width), MPI_DOUBLE, MPI_SUM,
                      communicator),
        "MPI_Allreduce(Cholesky diagonal panel)");
    communication_seconds += MPI_Wtime() - communication_start;
    if (!factor_diagonal_panel(diagonal, width)) {
      result.status = SolveStatus::not_spd;
      result.message =
          "MPI Cholesky found a non-positive diagonal pivot";
      finish_timing(result, start, communication_seconds, communicator);
      return result;
    }

    Vector local_panel(partition.local_size * width, 0.0);
    for (std::size_t local_row = 0; local_row < partition.local_size;
         ++local_row) {
      const std::size_t global_row = partition.local_begin + local_row;
      if (global_row < panel) {
        continue;
      }
      if (global_row < panel_end) {
        const std::size_t block_row = global_row - panel;
        for (std::size_t block_column = 0; block_column <= block_row;
             ++block_column) {
          const double value = diagonal[block_row * width + block_column];
          local_panel[local_row * width + block_column] = value;
          local_factor[local_row * n + panel + block_column] = value;
        }
        continue;
      }

      for (std::size_t block_column = 0; block_column < width;
           ++block_column) {
        double update = 0.0;
        for (std::size_t inner = 0; inner < block_column; ++inner) {
          update += local_panel[local_row * width + inner] *
                    diagonal[block_column * width + inner];
        }
        const std::size_t matrix_index =
            local_row * n + panel + block_column;
        const double value =
            (local_factor[matrix_index] - update) /
            diagonal[block_column * width + block_column];
        local_panel[local_row * width + block_column] = value;
        local_factor[matrix_index] = value;
      }
    }

    const std::vector<int> panel_counts =
        mpi_support::scaled_counts(partition, width);
    const std::vector<int> panel_displacements =
        mpi_support::scaled_displacements(partition, width);
    Vector full_panel(n * width, 0.0);
    communication_start = MPI_Wtime();
    mpi_support::check(
        MPI_Allgatherv(
            local_panel.data(),
            panel_counts[static_cast<std::size_t>(process_rank)], MPI_DOUBLE,
            full_panel.data(), panel_counts.data(), panel_displacements.data(),
            MPI_DOUBLE, communicator),
        "MPI_Allgatherv(Cholesky panel)");
    communication_seconds += MPI_Wtime() - communication_start;

    for (std::size_t local_row = 0; local_row < partition.local_size;
         ++local_row) {
      const std::size_t global_row = partition.local_begin + local_row;
      if (global_row < panel_end) {
        continue;
      }
      for (std::size_t column = panel_end; column <= global_row; ++column) {
        double update = 0.0;
        for (std::size_t inner = 0; inner < width; ++inner) {
          update += full_panel[global_row * width + inner] *
                    full_panel[column * width + inner];
        }
        local_factor[local_row * n + column] -= update;
      }
    }
  }

  Vector gathered_factor;
  if (process_rank == root) {
    gathered_factor.resize(n * n);
  }
  communication_start = MPI_Wtime();
  mpi_support::check(
      MPI_Gatherv(local_factor.data(),
                  matrix_counts[static_cast<std::size_t>(process_rank)],
                  MPI_DOUBLE,
                  process_rank == root ? gathered_factor.data() : nullptr,
                  matrix_counts.data(), matrix_displacements.data(), MPI_DOUBLE,
                  root, communicator),
      "MPI_Gatherv(Cholesky factor)");
  communication_seconds += MPI_Wtime() - communication_start;

  int finite_solution = 1;
  if (process_rank == root) {
    const DenseMatrix factor(n, std::move(gathered_factor));
    result.x = detail::triangular_solve(factor, problem.b);
    finite_solution = validation::all_finite(result.x) ? 1 : 0;
  }
  communication_start = MPI_Wtime();
  mpi_support::check(MPI_Bcast(&finite_solution, 1, MPI_INT, root, communicator),
                     "MPI_Bcast(Cholesky solution status)");
  communication_seconds += MPI_Wtime() - communication_start;

  result.iterations = 1;
  result.checks = 1;
  if (finite_solution == 0) {
    result.status = SolveStatus::numerical_breakdown;
    result.message = "MPI Cholesky solve produced NaN or infinity";
  } else {
    result.status = SolveStatus::success;
    result.message =
        "MPI Blocked Cholesky factorization and triangular solves completed";
    if (process_rank == root) {
      detail::attach_residual(result, problem);
    }
  }
  finish_timing(result, start, communication_seconds, communicator);
  return result;
}

}  // namespace pls::cholesky

#endif
