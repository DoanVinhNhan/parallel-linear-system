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

int checked_mpi_product(const std::size_t left, const std::size_t right,
                        const char* const label) {
  if (right != 0 && left > static_cast<std::size_t>(INT_MAX) / right) {
    throw std::overflow_error(std::string(label) + " exceeds MPI int range");
  }
  return static_cast<int>(left * right);
}

void trailing_panel_layout(const mpi_support::Partition& partition,
                           const std::size_t panel_end,
                           const std::size_t width,
                           std::vector<int>& counts,
                           std::vector<int>& displacements) {
  for (std::size_t process = 0; process < partition.counts.size(); ++process) {
    const std::size_t begin =
        static_cast<std::size_t>(partition.displacements[process]);
    const std::size_t end =
        begin + static_cast<std::size_t>(partition.counts[process]);
    const std::size_t trailing_begin = std::max(begin, panel_end);
    const std::size_t trailing_rows =
        end > trailing_begin ? end - trailing_begin : 0U;
    counts[process] =
        checked_mpi_product(trailing_rows, width, "trailing panel count");
    displacements[process] =
        checked_mpi_product(trailing_begin, width,
                            "trailing panel displacement");
  }
}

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
  const std::size_t maximum_width = std::min(n, config.block_size);
  Vector local_diagonal(maximum_width * maximum_width, 0.0);
  Vector diagonal(maximum_width * maximum_width, 0.0);
  Vector local_panel;
  local_panel.reserve(partition.local_size * maximum_width);
  Vector full_panel;
  full_panel.reserve(n * maximum_width);
  std::vector<int> panel_counts(partition.counts.size(), 0);
  std::vector<int> panel_displacements(partition.counts.size(), 0);

  for (std::size_t panel = 0; panel < n; panel += config.block_size) {
    const std::size_t panel_end = std::min(n, panel + config.block_size);
    const std::size_t width = panel_end - panel;
    const int diagonal_count =
        checked_mpi_product(width, width, "Cholesky diagonal panel");

    std::fill_n(local_diagonal.begin(), static_cast<std::size_t>(diagonal_count),
                0.0);
    const std::size_t local_end =
        partition.local_begin + partition.local_size;
    const std::size_t diagonal_begin =
        std::max(partition.local_begin, panel);
    const std::size_t diagonal_end = std::min(local_end, panel_end);
    for (std::size_t global_row = diagonal_begin;
         global_row < diagonal_end; ++global_row) {
      const std::size_t local_row = global_row - partition.local_begin;
      const std::size_t block_row = global_row - panel;
      for (std::size_t block_column = 0; block_column <= block_row;
           ++block_column) {
        local_diagonal[block_row * width + block_column] =
            local_factor[local_row * n + panel + block_column];
      }
    }

    communication_start = MPI_Wtime();
    mpi_support::check(
        MPI_Allreduce(local_diagonal.data(), diagonal.data(),
                      diagonal_count, MPI_DOUBLE, MPI_SUM, communicator),
        "MPI_Allreduce(Cholesky diagonal panel)");
    communication_seconds += MPI_Wtime() - communication_start;
    if (!factor_diagonal_panel(diagonal, width)) {
      result.status = SolveStatus::not_spd;
      result.message =
          "MPI Cholesky found a non-positive diagonal pivot";
      finish_timing(result, start, communication_seconds, communicator);
      return result;
    }

    const std::size_t active_begin =
        std::max(partition.local_begin, panel);
    const std::size_t active_rows =
        local_end > active_begin ? local_end - active_begin : 0U;
    local_panel.resize(active_rows * width);
    std::fill(local_panel.begin(), local_panel.end(), 0.0);
    for (std::size_t active_row = 0; active_row < active_rows; ++active_row) {
      const std::size_t global_row = active_begin + active_row;
      const std::size_t local_row = global_row - partition.local_begin;
      if (global_row < panel_end) {
        const std::size_t block_row = global_row - panel;
        for (std::size_t block_column = 0; block_column <= block_row;
             ++block_column) {
          const double value = diagonal[block_row * width + block_column];
          local_panel[active_row * width + block_column] = value;
          local_factor[local_row * n + panel + block_column] = value;
        }
        continue;
      }

      for (std::size_t block_column = 0; block_column < width;
           ++block_column) {
        double update = 0.0;
        for (std::size_t inner = 0; inner < block_column; ++inner) {
          update += local_panel[active_row * width + inner] *
                    diagonal[block_column * width + inner];
        }
        const std::size_t matrix_index =
            local_row * n + panel + block_column;
        const double value =
            (local_factor[matrix_index] - update) /
            diagonal[block_column * width + block_column];
        local_panel[active_row * width + block_column] = value;
        local_factor[matrix_index] = value;
      }
    }

    if (panel_end == n) {
      continue;
    }
    trailing_panel_layout(partition, panel_end, width, panel_counts,
                          panel_displacements);
    full_panel.resize(n * width);
    const std::size_t trailing_begin =
        std::max(partition.local_begin, panel_end);
    const std::size_t trailing_rows =
        local_end > trailing_begin ? local_end - trailing_begin : 0U;
    const std::size_t local_panel_offset =
        (trailing_begin - active_begin) * width;
    const double* const send_panel =
        trailing_rows == 0 ? nullptr : local_panel.data() + local_panel_offset;
    communication_start = MPI_Wtime();
    mpi_support::check(
        MPI_Allgatherv(
            send_panel,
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
