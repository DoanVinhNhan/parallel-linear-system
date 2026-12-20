#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

#include "pls/cg/cg.hpp"
#include "pls/cholesky/cholesky.hpp"
#include "pls/common/metrics.hpp"
#include "pls/dot_product/dot_product.hpp"
#include "pls/jacobi/jacobi.hpp"

namespace {

int failures = 0;

void expect(const bool condition, const std::string& message) {
  if (!condition) {
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
  }
}
pls::LinearProblem make_problem(const std::size_t n, pls::Vector& reference) {
  pls::DenseMatrix matrix(n);
  reference.resize(n);
  for (std::size_t row = 0; row < n; ++row) {
    double off_diagonal_sum = 0.0;
    for (std::size_t column = 0; column < n; ++column) {
      if (row == column) {
        continue;
      }
      const std::size_t distance =
          row > column ? row - column : column - row;
      const double value = 0.2 / static_cast<double>(distance + 1U);
      matrix(row, column) = value;
      off_diagonal_sum += std::abs(value);
    }
    matrix(row, row) = off_diagonal_sum + 3.0;
    reference[row] = row % 2U == 0U
                         ? 1.0 + 0.25 * static_cast<double>(row)
                         : -0.5 - 0.1 * static_cast<double>(row);
  }
  return pls::LinearProblem{matrix, pls::metrics::matvec(matrix, reference),
                            pls::Vector(n, 0.0)};
}

void expect_solution(const pls::SolveResult& result,
                     const pls::Vector& reference, const std::string& label) {
  expect(result.status == pls::SolveStatus::success,
         label + " should report success");
  if (result.x.size() != reference.size()) {
    expect(false, label + " should return a full solution");
    return;
  }
  const auto error = pls::metrics::relative_solution_error(result.x, reference);
  expect(error.has_value() && *error < 1.0e-9,
         label + " should recover the reference solution");
  expect(result.relative_residual_l2.has_value() &&
             *result.relative_residual_l2 < 1.0e-9,
         label + " should have a small true residual");
  expect(result.solve_ms >= 0.0, label + " should report device solve time");
  expect(result.peak_device_bytes > 0,
         label + " should report allocated device bytes");
}

}  // namespace

int main() {
  const pls::Vector left{1.0, 2.0, 3.0, 4.0, 5.0};
  const pls::Vector right{5.0, 4.0, 3.0, 2.0, 1.0};
  pls::dot_product::CudaMetrics dot_metrics;
  const double product =
      pls::dot_product::cuda(left, right, 128, &dot_metrics);
  expect(std::abs(product - 35.0) < 1.0e-12,
         "CUDA dot product should match the known result");
  expect(dot_metrics.solve_ms >= 0.0,
         "CUDA dot product should report device solve time");
  expect(dot_metrics.peak_device_bytes > 0,
         "CUDA dot product should report allocated device bytes");

  bool mismatch_rejected = false;
  try {
    static_cast<void>(
        pls::dot_product::cuda(pls::Vector{1.0}, pls::Vector{1.0, 2.0}));
  } catch (const std::invalid_argument&) {
    mismatch_rejected = true;
  }
  expect(mismatch_rejected,
         "CUDA dot product should reject mismatched vector sizes");

  pls::Vector reference;
  const pls::LinearProblem problem = make_problem(7, reference);
  pls::SolveConfig config;
  config.relative_tolerance = 1.0e-11;
  config.max_iterations = 1000;
  config.check_every = 1;
  config.block_size = 3;
  config.threads_per_block = 128;

  expect_solution(pls::jacobi::solve_cuda(problem, config), reference,
                  "CUDA Jacobi");
  expect_solution(pls::cg::solve_cuda(problem, config), reference, "CUDA CG");
  expect_solution(pls::cholesky::solve_cuda(problem, config), reference,
                  "CUDA blocked Cholesky with a remainder tile");

  pls::DenseMatrix indefinite(2, pls::Vector{1.0, 2.0, 2.0, 1.0});
  const pls::LinearProblem not_spd{indefinite, pls::Vector{1.0, 1.0},
                                   pls::Vector(2, 0.0)};
  expect(pls::cholesky::solve_cuda(not_spd, config).status ==
             pls::SolveStatus::not_spd,
         "CUDA Cholesky should reject a non-SPD matrix");

  pls::SolveConfig invalid_launch = config;
  invalid_launch.threads_per_block = 96;
  expect(pls::jacobi::solve_cuda(problem, invalid_launch).status ==
             pls::SolveStatus::invalid_input,
         "CUDA solvers should reject a non-power-of-two thread block");

  if (failures != 0) {
    std::cerr << failures << " CUDA test assertion(s) failed\n";
    return EXIT_FAILURE;
  }
  std::cout << "All CUDA algorithm tests passed\n";
  return EXIT_SUCCESS;
}
