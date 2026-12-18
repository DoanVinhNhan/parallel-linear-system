#include "pls/cholesky/cholesky.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <utility>
#include <vector>

#include "pls/common/openmp_operations.hpp"
#include "../shared/cholesky_common.hpp"

namespace pls::cholesky {

namespace {

struct BlockPair {
  std::size_t row_begin;
  std::size_t column_begin;
};

}  // namespace

SolveResult solve_openmp(const LinearProblem& problem,
                         const SolveConfig& config) {
  if (const auto error = detail::validate(problem, config)) {
    return detail::invalid_result(*error);
  }

  DenseMatrix factor = problem.A;
  const std::size_t n = factor.n();
  const std::size_t block_size = config.block_size;
  SolveResult result;
  const auto start = std::chrono::steady_clock::now();
  const std::size_t maximum_block_count =
      (n + block_size - 1) / block_size;
  std::vector<BlockPair> pairs;
  pairs.reserve(maximum_block_count * (maximum_block_count + 1) / 2);
  bool not_spd = false;

#pragma omp parallel shared(factor, pairs, not_spd)
  {
    for (std::size_t panel = 0; panel < n; panel += block_size) {
      const std::size_t panel_end = std::min(n, panel + block_size);
#pragma omp single
      not_spd =
          !detail::factor_diagonal_block(factor, panel, panel_end);

      if (not_spd) {
        break;
      }

      const std::size_t remaining = n - panel_end;
      const std::size_t row_block_count =
          (remaining + block_size - 1) / block_size;
      const std::int64_t row_blocks =
          static_cast<std::int64_t>(row_block_count);
#pragma omp for schedule(static)
      for (std::int64_t block_index = 0; block_index < row_blocks;
           ++block_index) {
        const std::size_t row_begin =
            panel_end + static_cast<std::size_t>(block_index) * block_size;
        const std::size_t row_end = std::min(n, row_begin + block_size);
        detail::solve_panel_block(factor, row_begin, row_end, panel, panel_end);
      }

#pragma omp single
      {
        pairs.clear();
        for (std::size_t row_index = 0; row_index < row_block_count;
             ++row_index) {
          const std::size_t row_begin = panel_end + row_index * block_size;
          for (std::size_t column_index = 0; column_index <= row_index;
               ++column_index) {
            pairs.push_back(
                BlockPair{row_begin, panel_end + column_index * block_size});
          }
        }
      }

      const std::int64_t pair_count =
          static_cast<std::int64_t>(pairs.size());
#pragma omp for schedule(dynamic, 1)
      for (std::int64_t pair_index = 0; pair_index < pair_count;
           ++pair_index) {
        const BlockPair pair = pairs[static_cast<std::size_t>(pair_index)];
        const std::size_t row_end = std::min(n, pair.row_begin + block_size);
        const std::size_t column_end =
            std::min(n, pair.column_begin + block_size);
        detail::update_trailing_block(
            factor, pair.row_begin, row_end, pair.column_begin, column_end,
            panel, panel_end);
      }
    }
  }

  if (not_spd) {
    result.status = SolveStatus::not_spd;
    result.message = "Cholesky found a non-positive diagonal pivot";
    result.solve_ms = detail::milliseconds_since(start);
    return result;
  }

  result.x = detail::triangular_solve(factor, problem.b);
  result.solve_ms = detail::milliseconds_since(start);
  result.iterations = 1;
  result.checks = 1;

  if (!validation::all_finite(result.x)) {
    result.status = SolveStatus::numerical_breakdown;
    result.message = "Cholesky solve produced NaN or infinity";
    return result;
  }

  result.status = SolveStatus::success;
  result.message = "Blocked Cholesky factorization and triangular solves completed";
  const metrics::ResidualMetrics measured =
      pls::openmp::residual(problem.A, problem.b, result.x);
  result.residual_l2 = measured.l2;
  result.relative_residual_l2 = measured.relative_l2;
  return result;
}

}  // namespace pls::cholesky
