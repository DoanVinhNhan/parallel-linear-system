#include "pls/cholesky/cholesky.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

#include "../shared/cholesky_common.hpp"

namespace pls::cholesky {

SolveResult solve_sequential(const LinearProblem& problem,
                             const SolveConfig& config) {
  if (const auto error = detail::validate(problem, config)) {
    return detail::invalid_result(*error);
  }

  DenseMatrix factor = problem.A;
  const std::size_t n = factor.n();
  const std::size_t block_size = config.block_size;
  SolveResult result;
  const auto start = std::chrono::steady_clock::now();

  for (std::size_t panel = 0; panel < n; panel += block_size) {
    const std::size_t panel_end = std::min(n, panel + block_size);
    if (!detail::factor_diagonal_block(factor, panel, panel_end)) {
      result.status = SolveStatus::not_spd;
      result.message = "Cholesky found a non-positive diagonal pivot";
      result.solve_ms = detail::milliseconds_since(start);
      return result;
    }

    for (std::size_t row_begin = panel_end; row_begin < n;
         row_begin += block_size) {
      const std::size_t row_end = std::min(n, row_begin + block_size);
      detail::solve_panel_block(factor, row_begin, row_end, panel, panel_end);
    }

    for (std::size_t row_begin = panel_end; row_begin < n;
         row_begin += block_size) {
      const std::size_t row_end = std::min(n, row_begin + block_size);
      for (std::size_t column_begin = panel_end; column_begin <= row_begin;
           column_begin += block_size) {
        const std::size_t column_end =
            std::min(n, column_begin + block_size);
        detail::update_trailing_block(factor, row_begin, row_end, column_begin,
                                      column_end, panel, panel_end);
      }
    }
  }

  detail::clear_upper_triangle(factor);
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
  detail::attach_residual(result, problem);
  return result;
}

}  // namespace pls::cholesky
