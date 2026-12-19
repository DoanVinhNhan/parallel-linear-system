#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

#ifdef PLS_HAS_OPENMP
#include <omp.h>
#endif

#ifdef PLS_HAS_MPI
#include <mpi.h>
#endif

#include "pls/cg/cg.hpp"
#include "pls/cholesky/cholesky.hpp"
#include "pls/common/io.hpp"
#include "pls/common/metrics.hpp"
#ifdef PLS_HAS_MPI
#include "pls/common/mpi_support.hpp"
#endif
#include "pls/common/validation.hpp"
#include "pls/core/types.hpp"
#include "pls/jacobi/jacobi.hpp"

namespace {

using Arguments = std::unordered_map<std::string, std::string>;

#ifdef PLS_HAS_MPI
class MpiSession {
 public:
  MpiSession(int& argc, char**& argv) {
    int initialized = 0;
    pls::mpi_support::check(MPI_Initialized(&initialized), "MPI_Initialized");
    if (initialized == 0) {
      pls::mpi_support::check(MPI_Init(&argc, &argv), "MPI_Init");
      owns_initialization_ = true;
    }
    pls::mpi_support::check(
        MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN),
        "MPI_Comm_set_errhandler");
  }

  MpiSession(const MpiSession&) = delete;
  MpiSession& operator=(const MpiSession&) = delete;

  ~MpiSession() {
    if (!owns_initialization_) {
      return;
    }
    int finalized = 0;
    if (MPI_Finalized(&finalized) == MPI_SUCCESS && finalized == 0) {
      MPI_Finalize();
    }
  }

 private:
  bool owns_initialization_{false};
};
#endif

double elapsed_ms(const std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

std::string escape_json(const std::string& input) {
  std::string output;
  output.reserve(input.size());
  for (const char character : input) {
    switch (character) {
      case '\\':
        output += "\\\\";
        break;
      case '"':
        output += "\\\"";
        break;
      case '\n':
        output += "\\n";
        break;
      case '\r':
        output += "\\r";
        break;
      case '\t':
        output += "\\t";
        break;
      default:
        output += character;
        break;
    }
  }
  return output;
}

Arguments parse_arguments(const int argc, char** argv) {
  Arguments arguments;
  for (int index = 1; index < argc; index += 2) {
    const std::string key = argv[index];
    if (key == "--help") {
      arguments.emplace("--help", "true");
      break;
    }
    if (key.rfind("--", 0) != 0 || index + 1 >= argc) {
      throw std::invalid_argument("arguments must be --key value pairs");
    }
    if (!arguments.emplace(key, argv[index + 1]).second) {
      throw std::invalid_argument("duplicate argument: " + key);
    }
  }
  return arguments;
}

const std::string& require(const Arguments& arguments, const std::string& key) {
  const auto iterator = arguments.find(key);
  if (iterator == arguments.end()) {
    throw std::invalid_argument("missing required argument: " + key);
  }
  return iterator->second;
}

std::string value_or(const Arguments& arguments, const std::string& key,
                     const std::string& fallback) {
  const auto iterator = arguments.find(key);
  return iterator == arguments.end() ? fallback : iterator->second;
}

std::size_t parse_size(const std::string& value, const std::string& key) {
  std::size_t consumed = 0;
  const unsigned long long parsed = std::stoull(value, &consumed);
  if (consumed != value.size()) {
    throw std::invalid_argument("invalid integer for " + key + ": " + value);
  }
  return static_cast<std::size_t>(parsed);
}

double parse_double(const std::string& value, const std::string& key) {
  std::size_t consumed = 0;
  const double parsed = std::stod(value, &consumed);
  if (consumed != value.size()) {
    throw std::invalid_argument("invalid number for " + key + ": " + value);
  }
  return parsed;
}

std::string optional_number(const std::optional<double> value) {
  if (!value.has_value()) {
    return "null";
  }
  std::ostringstream stream;
  stream << std::setprecision(17) << *value;
  return stream.str();
}

pls::SolveResult solve(const std::string& solver, const std::string& backend,
                       const pls::LinearProblem& problem,
                       const pls::SolveConfig& config) {
  if (backend == "sequential") {
    if (solver == "jacobi") {
      return pls::jacobi::solve_sequential(problem, config);
    }
    if (solver == "cg") {
      return pls::cg::solve_sequential(problem, config);
    }
    if (solver == "cholesky") {
      return pls::cholesky::solve_sequential(problem, config);
    }
    throw std::invalid_argument("unknown solver: " + solver);
  }

  if (backend == "openmp") {
#ifdef PLS_HAS_OPENMP
    if (solver == "jacobi") {
      return pls::jacobi::solve_openmp(problem, config);
    }
    if (solver == "cg") {
      return pls::cg::solve_openmp(problem, config);
    }
    if (solver == "cholesky") {
      return pls::cholesky::solve_openmp(problem, config);
    }
    throw std::invalid_argument("unknown solver: " + solver);
#else
    throw std::invalid_argument("OpenMP backend was not built");
#endif
  }

  if (backend == "cuda") {
#ifdef PLS_HAS_CUDA
    if (solver == "jacobi") {
      return pls::jacobi::solve_cuda(problem, config);
    }
    if (solver == "cg") {
      return pls::cg::solve_cuda(problem, config);
    }
    if (solver == "cholesky") {
      return pls::cholesky::solve_cuda(problem, config);
    }
    throw std::invalid_argument("unknown solver: " + solver);
#else
    throw std::invalid_argument("CUDA backend was not built");
#endif
  }

  if (backend == "mpi") {
#ifdef PLS_HAS_MPI
    if (solver == "jacobi") {
      return pls::jacobi::solve_mpi(problem, config);
    }
    if (solver == "cg") {
      return pls::cg::solve_mpi(problem, config);
    }
    if (solver == "cholesky") {
      return pls::cholesky::solve_mpi(problem, config);
    }
    throw std::invalid_argument("unknown solver: " + solver);
#else
    throw std::invalid_argument("MPI backend was not built");
#endif
  }

  throw std::invalid_argument("unknown backend: " + backend);
}

void print_usage() {
  std::cout
      << "Usage: pls_solve --solver <jacobi|cg|cholesky> "
         "--backend <sequential|openmp|mpi|cuda> --n <size> --matrix <A.bin> "
         "--rhs <b.bin> --x0 <x0.bin> [--x-ref <x_ref.bin>] "
         "[--dataset-id <id>] [--tol <value>] [--max-iters <count>] "
         "[--check-every <count>] [--block-size <size>] [--threads <count>] "
         "[--threads-per-block <count>]\n";
}

}  // namespace

int main(int argc, char** argv) {
  int process_rank = 0;
  int process_count = 1;
  bool mpi_backend = false;
#ifdef PLS_HAS_MPI
  std::unique_ptr<MpiSession> mpi_session;
#endif
  try {
    const auto total_start = std::chrono::steady_clock::now();
    const Arguments arguments = parse_arguments(argc, argv);
    if (arguments.count("--help") != 0U) {
      print_usage();
      return EXIT_SUCCESS;
    }

    const std::string solver = require(arguments, "--solver");
    const std::string backend = require(arguments, "--backend");
    mpi_backend = backend == "mpi";
#ifdef PLS_HAS_MPI
    if (mpi_backend) {
      mpi_session = std::make_unique<MpiSession>(argc, argv);
      process_rank = pls::mpi_support::rank(MPI_COMM_WORLD);
      process_count = pls::mpi_support::size(MPI_COMM_WORLD);
    }
#else
    if (mpi_backend) {
      throw std::invalid_argument("MPI backend was not built");
    }
#endif
    const std::string dataset_id =
        value_or(arguments, "--dataset-id", "unspecified");
    const std::size_t n = parse_size(require(arguments, "--n"), "--n");

    pls::SolveConfig config;
    config.relative_tolerance =
        parse_double(value_or(arguments, "--tol", "1e-10"), "--tol");
    config.max_iterations = parse_size(
        value_or(arguments, "--max-iters", "10000"), "--max-iters");
    config.check_every = parse_size(
        value_or(arguments, "--check-every", "1"), "--check-every");
    config.block_size = parse_size(
        value_or(arguments, "--block-size", "64"), "--block-size");
    config.threads_per_block =
        parse_size(value_or(arguments, "--threads-per-block", "256"),
                   "--threads-per-block");

    const std::size_t requested_threads =
        parse_size(value_or(arguments, "--threads", "1"), "--threads");
    if (requested_threads == 0 ||
        requested_threads > static_cast<std::size_t>(INT_MAX)) {
      throw std::invalid_argument("--threads must be between 1 and INT_MAX");
    }
    if (backend == "sequential" && requested_threads != 1) {
      throw std::invalid_argument(
          "the sequential backend must be run with --threads 1");
    }
    if (backend == "cuda" && requested_threads != 1) {
      throw std::invalid_argument(
          "the CUDA backend must be run with --threads 1; use "
          "--threads-per-block for the GPU launch configuration");
    }
    if (mpi_backend && requested_threads != 1) {
      throw std::invalid_argument(
          "the MPI backend uses one CPU thread per rank; select parallelism "
          "with mpiexec -n");
    }

#ifdef PLS_HAS_OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(static_cast<int>(requested_threads));
    const std::size_t thread_count =
        backend == "openmp" ? requested_threads : 1;
#else
    if (requested_threads != 1) {
      throw std::invalid_argument(
          "--threads greater than 1 requires an OpenMP build");
    }
    const std::size_t thread_count = 1;
#endif

    const auto io_start = std::chrono::steady_clock::now();
    pls::LinearProblem problem;
    std::optional<pls::Vector> reference;
    std::optional<std::string> io_error;
    if (!mpi_backend || process_rank == 0) {
      try {
        problem = pls::io::read_problem_f64le(
            require(arguments, "--matrix"), require(arguments, "--rhs"),
            require(arguments, "--x0"), n);
        const auto reference_path = arguments.find("--x-ref");
        if (reference_path != arguments.end()) {
          reference = pls::io::read_vector_f64le(reference_path->second, n);
        }
      } catch (const std::exception& error) {
        io_error = error.what();
      }
    }
#ifdef PLS_HAS_MPI
    if (mpi_backend) {
      io_error = pls::mpi_support::broadcast_root_error(
          io_error, 0, MPI_COMM_WORLD);
    }
#endif
    if (io_error.has_value()) {
      throw std::runtime_error(*io_error);
    }
    const double io_ms = elapsed_ms(io_start);

    pls::SolveResult result = solve(solver, backend, problem, config);

    const auto validation_start = std::chrono::steady_clock::now();
    std::optional<pls::metrics::ResidualMetrics> final_residual;
    if ((!mpi_backend || process_rank == 0) && result.x.size() == n &&
        pls::validation::all_finite(result.x)) {
      final_residual =
          pls::metrics::residual(problem.A, problem.b, result.x);
    }
    std::optional<double> relative_error;
    if ((!mpi_backend || process_rank == 0) && reference.has_value() &&
        result.x.size() == n &&
        pls::validation::all_finite(result.x)) {
      relative_error =
          pls::metrics::relative_solution_error(result.x, *reference);
    }
    const double validation_ms = elapsed_ms(validation_start);
    const double total_ms = elapsed_ms(total_start);

    if ((!mpi_backend || process_rank == 0) &&
        result.status == pls::SolveStatus::success) {
      if (!final_residual.has_value()) {
        result.status = pls::SolveStatus::validation_failed;
        result.message = "solver completed without a finite solution vector";
      } else {
        const double final_stopping_value =
            final_residual->relative_l2.value_or(final_residual->l2);
        if (final_stopping_value > config.relative_tolerance) {
          result.status = pls::SolveStatus::validation_failed;
          result.message =
              "solver completed, but the recomputed residual exceeds the tolerance";
        }
      }
    }

#ifdef PLS_HAS_MPI
    if (mpi_backend) {
      int final_status = static_cast<int>(result.status);
      pls::mpi_support::check(
          MPI_Bcast(&final_status, 1, MPI_INT, 0, MPI_COMM_WORLD),
          "MPI_Bcast(final solver status)");
      result.status = static_cast<pls::SolveStatus>(final_status);
    }
#endif

    if (!mpi_backend || process_rank == 0) {
      std::cout << std::setprecision(17) << '{'
              << "\"dataset_id\":\"" << escape_json(dataset_id) << "\","
              << "\"solver\":\"" << escape_json(solver) << "\","
              << "\"backend\":\"" << escape_json(backend) << "\","
              << "\"n\":" << n << ','
              << "\"threads\":" << thread_count << ','
              << "\"mpi_ranks\":" << process_count << ','
              << "\"relative_tolerance\":" << config.relative_tolerance
              << ','
              << "\"max_iterations\":" << config.max_iterations << ','
              << "\"check_every\":" << config.check_every << ','
              << "\"block_size\":" << config.block_size << ','
              << "\"threads_per_block\":" << config.threads_per_block << ','
              << "\"status\":\"" << pls::to_string(result.status) << "\","
              << "\"stop_reason\":\"" << escape_json(result.message) << "\","
              << "\"iterations\":" << result.iterations << ','
              << "\"checks\":" << result.checks << ','
              << "\"residual_l2\":"
              << optional_number(final_residual.has_value()
                                     ? std::optional<double>{final_residual->l2}
                                     : std::nullopt)
              << ','
              << "\"relative_residual_l2\":"
              << optional_number(final_residual.has_value()
                                     ? final_residual->relative_l2
                                     : std::nullopt)
              << ','
              << "\"relative_solution_error_l2\":"
              << optional_number(relative_error) << ','
              << "\"io_ms\":" << io_ms << ','
              << "\"solve_ms\":" << result.solve_ms << ','
              << "\"allocation_ms\":" << result.allocation_ms << ','
              << "\"h2d_ms\":" << result.h2d_ms << ','
              << "\"d2h_ms\":" << result.d2h_ms << ','
              << "\"scalar_sync_ms\":" << result.scalar_sync_ms << ','
              << "\"communication_ms\":" << result.communication_ms << ','
              << "\"peak_device_bytes\":" << result.peak_device_bytes << ','
              << "\"validation_ms\":" << validation_ms << ','
              << "\"total_ms\":" << total_ms << "}\n";
    }

    return result.status == pls::SolveStatus::success ? EXIT_SUCCESS : 2;
  } catch (const std::exception& error) {
    if (!mpi_backend || process_rank == 0) {
      std::cerr << "pls_solve: " << error.what() << '\n';
    }
    return EXIT_FAILURE;
  }
}
