#include <mpi.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

#include "pls/cg/cg.hpp"
#include "pls/cholesky/cholesky.hpp"
#include "pls/common/metrics.hpp"
#include "pls/common/mpi_support.hpp"
#include "pls/dot_product/dot_product.hpp"
#include "pls/jacobi/jacobi.hpp"

namespace {

int failures = 0;
int process_rank = 0;

void expect(const bool condition, const std::string& message) {
  if (!condition) {
    ++failures;
    std::cerr << "rank " << process_rank << " FAIL: " << message << '\n';
  }
}

pls::LinearProblem make_problem(pls::Vector& reference) {
  constexpr std::size_t n = 7;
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
      const double value = 0.2 / static_cast<double>(distance + 1);
      matrix(row, column) = value;
      off_diagonal_sum += std::abs(value);
    }
    matrix(row, row) = off_diagonal_sum + 3.0;
    reference[row] = row % 2 == 0 ? 1.0 + 0.1 * static_cast<double>(row)
                                  : -0.75 - 0.05 * static_cast<double>(row);
  }
  return pls::LinearProblem{matrix, pls::metrics::matvec(matrix, reference),
                            pls::Vector(n, 0.0)};
}

void expect_solution(const pls::SolveResult& result,
                     const pls::Vector& reference,
                     const std::string& label) {
  expect(result.status == pls::SolveStatus::success,
         label + " should report success on every rank");
  expect(result.solve_ms >= 0.0 && result.communication_ms >= 0.0,
         label + " should report nonnegative timings");
  if (process_rank != 0) {
    expect(result.x.empty(), label + " should retain the full solution on root only");
    return;
  }
  const auto relative_error =
      pls::metrics::relative_solution_error(result.x, reference);
  expect(relative_error.has_value() && *relative_error < 1.0e-9,
         label + " should recover the reference solution");
  expect(result.relative_residual_l2.has_value() &&
             *result.relative_residual_l2 < 1.0e-9,
         label + " should have a small final residual");
}

}  // namespace

int main(int argc, char** argv) {
  int provided = MPI_THREAD_SINGLE;
  if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) !=
      MPI_SUCCESS) {
    return EXIT_FAILURE;
  }
  MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);
  MPI_Comm_rank(MPI_COMM_WORLD, &process_rank);

  try {
    pls::Vector reference;
    pls::LinearProblem problem;
    if (process_rank == 0) {
      problem = make_problem(reference);
    }

    const pls::Vector left =
        process_rank == 0 ? pls::Vector{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0}
                          : pls::Vector{};
    const pls::Vector right =
        process_rank == 0 ? pls::Vector{7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0}
                          : pls::Vector{};
    const double dot = pls::dot_product::mpi(left, right);
    expect(std::abs(dot - 84.0) < 1.0e-13,
           "MPI dot product should reduce all local partial sums");

    pls::SolveConfig iterative;
    iterative.relative_tolerance = 1.0e-11;
    iterative.max_iterations = 1000;
    iterative.check_every = 1;
    expect_solution(pls::jacobi::solve_mpi(problem, iterative), reference,
                    "MPI Jacobi");
    expect_solution(pls::cg::solve_mpi(problem, iterative), reference,
                    "MPI CG");

    pls::LinearProblem exact_initial_problem;
    if (process_rank == 0) {
      exact_initial_problem = problem;
      exact_initial_problem.x0 = reference;
    }
    const pls::SolveResult exact_initial_cg =
        pls::cg::solve_mpi(exact_initial_problem, iterative);
    expect_solution(exact_initial_cg, reference, "MPI CG exact initial guess");
    expect(exact_initial_cg.iterations == 0,
           "MPI CG should skip iterations for an exact initial guess");

    pls::SolveConfig one_iteration = iterative;
    one_iteration.relative_tolerance = 1.0e-30;
    one_iteration.max_iterations = 1;
    const pls::SolveResult limited_jacobi =
        pls::jacobi::solve_mpi(problem, one_iteration);
    expect(limited_jacobi.status == pls::SolveStatus::max_iterations &&
               limited_jacobi.iterations == 1 &&
               limited_jacobi.checks == 1 &&
               std::isfinite(limited_jacobi.residual_l2),
           "MPI Jacobi should retain the final measured residual");
    const pls::SolveResult limited_cg =
        pls::cg::solve_mpi(problem, one_iteration);
    expect(limited_cg.status == pls::SolveStatus::max_iterations &&
               limited_cg.iterations == 1 && limited_cg.checks == 1,
           "MPI CG should stop cleanly without building an unused direction");

    for (const std::size_t block_size : {std::size_t{1}, std::size_t{3},
                                         std::size_t{16}}) {
      pls::SolveConfig direct = iterative;
      direct.block_size = block_size;
      expect_solution(pls::cholesky::solve_mpi(problem, direct), reference,
                      "MPI blocked Cholesky block size " +
                          std::to_string(block_size));
    }

    pls::LinearProblem invalid;
    if (process_rank == 0) {
      invalid = problem;
      invalid.A(0, 0) = 0.0;
    }
    const pls::SolveResult invalid_jacobi =
        pls::jacobi::solve_mpi(invalid, iterative);
    expect(invalid_jacobi.status == pls::SolveStatus::invalid_input,
           "MPI Jacobi should broadcast root-side validation failures");

    bool dot_rejected = false;
    try {
      const pls::Vector bad_left =
          process_rank == 0 ? pls::Vector{1.0} : pls::Vector{};
      const pls::Vector bad_right =
          process_rank == 0 ? pls::Vector{1.0, 2.0} : pls::Vector{};
      static_cast<void>(pls::dot_product::mpi(bad_left, bad_right));
    } catch (const std::invalid_argument&) {
      dot_rejected = true;
    }
    expect(dot_rejected,
           "MPI dot product should reject inconsistent root vector sizes");
  } catch (const std::exception& error) {
    ++failures;
    std::cerr << "rank " << process_rank
              << " unexpected exception: " << error.what() << '\n';
  }

  int global_failures = 0;
  MPI_Allreduce(&failures, &global_failures, 1, MPI_INT, MPI_SUM,
                MPI_COMM_WORLD);
  if (process_rank == 0 && global_failures == 0) {
    std::cout << "All MPI algorithm tests passed\n";
  }
  MPI_Finalize();
  return global_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
