#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#ifdef PLS_HAS_OPENMP
#include <omp.h>
#endif

#include "pls/cg/cg.hpp"
#include "pls/cholesky/cholesky.hpp"
#include "pls/common/io.hpp"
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

void expect_near(const double actual, const double expected,
                 const double tolerance, const std::string& message) {
  expect(std::abs(actual - expected) <= tolerance,
         message + " (actual=" + std::to_string(actual) +
             ", expected=" + std::to_string(expected) + ")");
}

pls::LinearProblem make_problem() {
  constexpr std::size_t n = 5;
  pls::DenseMatrix matrix(n);
  for (std::size_t row = 0; row < n; ++row) {
    for (std::size_t column = 0; column < n; ++column) {
      matrix(row, column) = row == column ? 6.0 : 1.0;
    }
  }
  const pls::Vector reference{1.0, -2.0, 3.0, 0.5, -1.0};
  return pls::LinearProblem{matrix, pls::metrics::matvec(matrix, reference),
                            pls::Vector(n, 0.0)};
}

void expect_solution(const pls::SolveResult& result,
                     const pls::Vector& reference, const std::string& label) {
  expect(result.status == pls::SolveStatus::success,
         label + " should report success");
  const auto error = pls::metrics::relative_solution_error(result.x, reference);
  expect(error.has_value() && *error < 1.0e-9,
         label + " should recover the reference solution");
  expect(result.relative_residual_l2.has_value() &&
             *result.relative_residual_l2 < 1.0e-9,
         label + " should have a small final residual");
}

void expect_solution(const pls::SolveResult& result,
                     const std::string& label) {
  expect_solution(result, pls::Vector{1.0, -2.0, 3.0, 0.5, -1.0}, label);
}

pls::LinearProblem make_diagonally_dominant_problem(const std::size_t n,
                                                     pls::Vector& reference) {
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
      const double value = 0.25 / static_cast<double>(distance + 1);
      matrix(row, column) = value;
      off_diagonal_sum += std::abs(value);
    }
    matrix(row, row) = off_diagonal_sum + 2.0;
    reference[row] = row % 2 == 0 ? 1.0 + 0.1 * static_cast<double>(row)
                                  : -0.5 - 0.2 * static_cast<double>(row);
  }
  return pls::LinearProblem{matrix, pls::metrics::matvec(matrix, reference),
                            pls::Vector(n, 0.0)};
}

void test_binary_io() {
  const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
  const std::filesystem::path path =
      std::filesystem::temp_directory_path() /
      ("pls-vector-" + std::to_string(suffix) + ".bin");
  const pls::Vector expected{1.25, -2.5, 3.75};
  {
    std::ofstream stream(path, std::ios::binary);
    stream.write(reinterpret_cast<const char*>(expected.data()),
                 static_cast<std::streamsize>(expected.size() * sizeof(double)));
  }
  const pls::Vector actual = pls::io::read_vector_f64le(path, expected.size());
  expect(actual == expected, "binary loader should preserve FP64 values");

  bool rejected_wrong_size = false;
  try {
    static_cast<void>(pls::io::read_vector_f64le(path, expected.size() + 1));
  } catch (const std::runtime_error&) {
    rejected_wrong_size = true;
  }
  expect(rejected_wrong_size, "binary loader should reject the wrong file size");
  std::filesystem::remove(path);
}

void test_invalid_inputs() {
  pls::LinearProblem invalid = make_problem();
  invalid.A(0, 0) = 0.0;
  pls::SolveConfig config;
  const pls::SolveResult jacobi =
      pls::jacobi::solve_sequential(invalid, config);
  expect(jacobi.status == pls::SolveStatus::invalid_input,
         "Jacobi should reject a zero diagonal");

  pls::DenseMatrix indefinite(2, pls::Vector{1.0, 2.0, 2.0, 1.0});
  pls::LinearProblem not_spd{indefinite, pls::Vector{1.0, 1.0},
                             pls::Vector(2, 0.0)};
  config.block_size = 1;
  const pls::SolveResult cholesky =
      pls::cholesky::solve_sequential(not_spd, config);
  expect(cholesky.status == pls::SolveStatus::not_spd,
         "Cholesky should reject a non-SPD matrix");

  expect(std::string(pls::to_string(pls::SolveStatus::validation_failed)) ==
             "validation_failed",
         "validation_failed status should have a stable serialized name");
}

void test_solver_edge_cases() {
  pls::Vector reference;
  const pls::LinearProblem problem =
      make_diagonally_dominant_problem(7, reference);
  pls::SolveConfig config;
  config.relative_tolerance = 1.0e-11;
  config.max_iterations = 1000;
  config.check_every = 1;

  for (const std::size_t block_size : {std::size_t{1}, std::size_t{3},
                                       std::size_t{16}}) {
    config.block_size = block_size;
    expect_solution(pls::cholesky::solve_sequential(problem, config),
                    reference,
                    "sequential Cholesky block size " +
                        std::to_string(block_size));
#ifdef PLS_HAS_OPENMP
    expect_solution(pls::cholesky::solve_openmp(problem, config), reference,
                    "OpenMP Cholesky block size " +
                        std::to_string(block_size));
#endif
  }

  pls::DenseMatrix identity(3);
  for (std::size_t index = 0; index < identity.n(); ++index) {
    identity(index, index) = 1.0;
  }
  const pls::LinearProblem zero_problem{identity, pls::Vector(3, 0.0),
                                        pls::Vector(3, 0.0)};
  const pls::SolveResult zero_jacobi =
      pls::jacobi::solve_sequential(zero_problem, config);
  expect(zero_jacobi.status == pls::SolveStatus::success,
         "Jacobi should solve a zero right-hand side");
  expect(zero_jacobi.residual_l2 == 0.0 &&
             !zero_jacobi.relative_residual_l2.has_value(),
         "zero right-hand side should use the absolute residual");
  const pls::SolveResult zero_cg = pls::cg::solve_sequential(zero_problem, config);
  expect(zero_cg.status == pls::SolveStatus::success &&
             zero_cg.iterations == 0,
         "CG should accept an exact initial guess without iterations");
#ifdef PLS_HAS_OPENMP
  const pls::SolveResult zero_jacobi_openmp =
      pls::jacobi::solve_openmp(zero_problem, config);
  expect(zero_jacobi_openmp.status == pls::SolveStatus::success &&
             zero_jacobi_openmp.residual_l2 == 0.0 &&
             !zero_jacobi_openmp.relative_residual_l2.has_value(),
         "OpenMP Jacobi should use the absolute residual for a zero "
         "right-hand side");
  const pls::SolveResult zero_cg_openmp =
      pls::cg::solve_openmp(zero_problem, config);
  expect(zero_cg_openmp.status == pls::SolveStatus::success &&
             zero_cg_openmp.iterations == 0,
         "OpenMP CG should accept an exact initial guess without iterations");
#endif

  pls::DenseMatrix divergent_matrix(
      2, pls::Vector{1.0, 2.0, 2.0, 1.0});
  const pls::LinearProblem divergent{divergent_matrix,
                                     pls::Vector{1.0, 1.0},
                                     pls::Vector(2, 0.0)};
  config.relative_tolerance = 1.0e-16;
  config.max_iterations = 3;
  const pls::SolveResult max_iterations =
      pls::jacobi::solve_sequential(divergent, config);
  expect(max_iterations.status == pls::SolveStatus::max_iterations &&
             max_iterations.iterations == config.max_iterations,
         "Jacobi should preserve an expected non-convergence result");
#ifdef PLS_HAS_OPENMP
  const pls::SolveResult max_iterations_openmp =
      pls::jacobi::solve_openmp(divergent, config);
  expect(max_iterations_openmp.status == pls::SolveStatus::max_iterations &&
             max_iterations_openmp.iterations == config.max_iterations,
         "OpenMP Jacobi should preserve an expected non-convergence result");
#endif

  pls::DenseMatrix indefinite_matrix(
      2, pls::Vector{1.0, 0.0, 0.0, -1.0});
  const pls::LinearProblem indefinite{indefinite_matrix,
                                      pls::Vector{1.0, 1.0},
                                      pls::Vector(2, 0.0)};
  const pls::SolveResult cg_indefinite =
      pls::cg::solve_sequential(indefinite, config);
  expect(cg_indefinite.status == pls::SolveStatus::not_spd,
         "CG should report a non-SPD matrix when p^T A p is non-positive");
#ifdef PLS_HAS_OPENMP
  const pls::SolveResult cg_indefinite_openmp =
      pls::cg::solve_openmp(indefinite, config);
  expect(cg_indefinite_openmp.status == pls::SolveStatus::not_spd,
         "OpenMP CG should report a non-SPD matrix");
#endif

  pls::DenseMatrix nonsymmetric_matrix(
      2, pls::Vector{2.0, 1.0, 0.0, 2.0});
  const pls::LinearProblem nonsymmetric{nonsymmetric_matrix,
                                        pls::Vector{1.0, 1.0},
                                        pls::Vector(2, 0.0)};
  const pls::SolveResult nonsymmetric_cholesky =
      pls::cholesky::solve_sequential(nonsymmetric, config);
  expect(nonsymmetric_cholesky.status == pls::SolveStatus::invalid_input,
         "Cholesky should reject a nonsymmetric matrix");
  const pls::SolveResult nonsymmetric_cg =
      pls::cg::solve_sequential(nonsymmetric, config);
  expect(nonsymmetric_cg.status == pls::SolveStatus::invalid_input,
         "CG should reject a nonsymmetric matrix");

  pls::LinearProblem nonfinite = problem;
  nonfinite.b[0] = std::numeric_limits<double>::quiet_NaN();
  expect(pls::jacobi::solve_sequential(nonfinite, config).status ==
             pls::SolveStatus::invalid_input,
         "solvers should reject NaN input");

  const auto zero_residual =
      pls::metrics::residual(identity, pls::Vector(3, 0.0),
                             pls::Vector(3, 0.0));
  expect(zero_residual.l2 == 0.0 && !zero_residual.relative_l2.has_value(),
         "relative residual should be null when the right-hand side is zero");
  expect(!pls::metrics::relative_solution_error(pls::Vector(3, 0.0),
                                                 pls::Vector(3, 0.0))
              .has_value(),
         "relative solution error should be null for a zero reference");
}

void test_vector_size_errors() {
  bool sequential_rejected = false;
  try {
    static_cast<void>(
        pls::dot_product::sequential(pls::Vector{1.0}, pls::Vector{1.0, 2.0}));
  } catch (const std::invalid_argument&) {
    sequential_rejected = true;
  }
  expect(sequential_rejected,
         "sequential dot product should reject mismatched vectors");

#ifdef PLS_HAS_OPENMP
  bool openmp_rejected = false;
  try {
    static_cast<void>(
        pls::dot_product::openmp(pls::Vector{1.0}, pls::Vector{1.0, 2.0}));
  } catch (const std::invalid_argument&) {
    openmp_rejected = true;
  }
  expect(openmp_rejected,
         "OpenMP dot product should reject mismatched vectors");
#endif
}

}  // namespace

int main() {
  const pls::Vector left{1.0, 2.0, 3.0};
  const pls::Vector right{4.0, -5.0, 6.0};
  expect_near(pls::dot_product::sequential(left, right), 12.0, 1.0e-14,
              "sequential dot product");

  const pls::LinearProblem problem = make_problem();
  pls::SolveConfig iterative;
  iterative.relative_tolerance = 1.0e-11;
  iterative.max_iterations = 1000;
  iterative.check_every = 1;

  pls::SolveConfig direct = iterative;
  direct.block_size = 2;

  expect_solution(pls::jacobi::solve_sequential(problem, iterative),
                  "sequential Jacobi");
  expect_solution(pls::cg::solve_sequential(problem, iterative),
                  "sequential CG");
  expect_solution(pls::cholesky::solve_sequential(problem, direct),
                  "sequential blocked Cholesky");

#ifdef PLS_HAS_OPENMP
  omp_set_dynamic(0);
  for (const int thread_count : {1, 2, 4}) {
    omp_set_num_threads(thread_count);
    const std::string suffix =
        " with " + std::to_string(thread_count) + " thread(s)";
    expect_near(pls::dot_product::openmp(left, right), 12.0, 1.0e-14,
                "OpenMP dot product" + suffix);
    expect_solution(pls::jacobi::solve_openmp(problem, iterative),
                    "OpenMP Jacobi" + suffix);
    expect_solution(pls::cg::solve_openmp(problem, iterative),
                    "OpenMP CG" + suffix);
    expect_solution(pls::cholesky::solve_openmp(problem, direct),
                    "OpenMP blocked Cholesky" + suffix);
  }
#endif

  test_binary_io();
  test_invalid_inputs();
  test_solver_edge_cases();
  test_vector_size_errors();

  if (failures != 0) {
    std::cerr << failures << " test assertion(s) failed\n";
    return EXIT_FAILURE;
  }
  std::cout << "All CPU algorithm tests passed\n";
  return EXIT_SUCCESS;
}
