#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

#ifdef PLS_HAS_OPENMP
#include <omp.h>
#endif

#ifdef PLS_HAS_MPI
#include <mpi.h>
#include "pls/common/mpi_support.hpp"
#endif

#include "pls/dot_product/dot_product.hpp"

namespace {

using Arguments = std::unordered_map<std::string, std::string>;

constexpr const char* kInputGenerator = "periodic-positive-int-v1";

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

struct GeneratedInput {
  pls::Vector left;
  pls::Vector right;
  std::int64_t expected{0};
};

double elapsed_ms(const std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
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
  if (consumed != value.size() ||
      parsed > static_cast<unsigned long long>(SIZE_MAX)) {
    throw std::invalid_argument("invalid integer for " + key + ": " + value);
  }
  return static_cast<std::size_t>(parsed);
}

GeneratedInput generate_input(const std::size_t n) {
  GeneratedInput input{pls::Vector(n), pls::Vector(n), 0};
  for (std::size_t index = 0; index < n; ++index) {
    const std::int64_t left_value =
        1 + static_cast<std::int64_t>(index % 7U);
    const std::int64_t right_value =
        1 + static_cast<std::int64_t>(index % 11U);
    input.left[index] = static_cast<double>(left_value);
    input.right[index] = static_cast<double>(right_value);
    input.expected += left_value * right_value;
  }
  return input;
}

double compute(const std::string& backend, const pls::Vector& left,
               const pls::Vector& right) {
  if (backend == "sequential") {
    return pls::dot_product::sequential(left, right);
  }
  if (backend == "openmp") {
#ifdef PLS_HAS_OPENMP
    return pls::dot_product::openmp(left, right);
#else
    throw std::invalid_argument("OpenMP backend was not built");
#endif
  }
  if (backend == "mpi") {
#ifdef PLS_HAS_MPI
    return pls::dot_product::mpi(left, right);
#else
    throw std::invalid_argument("MPI backend was not built");
#endif
  }
  if (backend == "cuda") {
    throw std::invalid_argument("CUDA backend was not built");
  }
  throw std::invalid_argument("unknown backend: " + backend);
}

void print_usage() {
  std::cout
      << "Usage: pls_dot_product --backend <sequential|openmp|mpi|cuda> "
         "--n <vector-length> [--threads <count>] "
         "[--threads-per-block <count>] [--dataset-id <id>]\n";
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

    const std::size_t n = parse_size(require(arguments, "--n"), "--n");
    const std::size_t requested_threads =
        parse_size(value_or(arguments, "--threads", "1"), "--threads");
    const std::size_t threads_per_block = parse_size(
        value_or(arguments, "--threads-per-block", "256"),
        "--threads-per-block");
    if (requested_threads == 0 ||
        requested_threads > static_cast<std::size_t>(INT_MAX)) {
      throw std::invalid_argument("--threads must be between 1 and INT_MAX");
    }
    if ((backend == "sequential" || backend == "cuda" || mpi_backend) &&
        requested_threads != 1) {
      throw std::invalid_argument(
          "sequential, MPI and CUDA backends use --threads 1");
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

    const auto generation_start = std::chrono::steady_clock::now();
    GeneratedInput input;
    if (!mpi_backend || process_rank == 0) {
      input = generate_input(n);
    }
    const double input_generation_ms = elapsed_ms(generation_start);

#ifdef PLS_HAS_MPI
    if (mpi_backend) {
      pls::mpi_support::check(MPI_Barrier(MPI_COMM_WORLD),
                              "MPI_Barrier(dot benchmark)");
    }
#endif
    const auto solve_start = std::chrono::steady_clock::now();
#ifdef PLS_HAS_CUDA
    pls::dot_product::CudaMetrics cuda_metrics;
    const double result =
        backend == "cuda"
            ? pls::dot_product::cuda(input.left, input.right,
                                     threads_per_block, &cuda_metrics)
            : compute(backend, input.left, input.right);
#else
    const double result = compute(backend, input.left, input.right);
#endif
    const double local_solve_ms = elapsed_ms(solve_start);
    double operation_ms = local_solve_ms;
    double solve_ms = local_solve_ms;
#ifdef PLS_HAS_CUDA
    if (backend == "cuda") {
      solve_ms = cuda_metrics.solve_ms;
    }
#endif
#ifdef PLS_HAS_MPI
    if (mpi_backend) {
      solve_ms = pls::mpi_support::allreduce_max(local_solve_ms, MPI_COMM_WORLD);
      operation_ms = solve_ms;
    }
#endif

    const auto validation_start = std::chrono::steady_clock::now();
    const double expected = static_cast<double>(input.expected);
    const double absolute_error =
        (!mpi_backend || process_rank == 0) ? std::abs(result - expected) : 0.0;
    const bool valid =
        (!mpi_backend || process_rank != 0) ||
        (std::isfinite(result) && absolute_error == 0.0);
    const double validation_ms = elapsed_ms(validation_start);
    const double total_ms = elapsed_ms(total_start);

    if (!mpi_backend || process_rank == 0) {
      const std::string dataset_id = value_or(
          arguments, "--dataset-id",
          std::string(kInputGenerator) + "-n" + std::to_string(n));
      std::cout << std::setprecision(17) << '{'
                << "\"dataset_id\":\"" << dataset_id << "\","
                << "\"solver\":\"dot_product\","
                << "\"backend\":\"" << backend << "\","
                << "\"input_generator\":\"" << kInputGenerator << "\","
                << "\"n\":" << n << ','
                << "\"threads\":" << thread_count << ','
                << "\"mpi_ranks\":" << process_count << ','
                << "\"threads_per_block\":"
                << (backend == "cuda" ? threads_per_block : 0U) << ','
                << "\"status\":\"" << (valid ? "success" : "validation_failed")
                << "\","
                << "\"result\":" << result << ','
                << "\"expected\":" << expected << ','
                << "\"absolute_error\":" << absolute_error << ','
                << "\"input_generation_ms\":" << input_generation_ms << ','
                << "\"solve_ms\":" << solve_ms << ','
                << "\"operation_ms\":" << operation_ms << ','
#ifdef PLS_HAS_CUDA
                << "\"allocation_ms\":" << cuda_metrics.allocation_ms << ','
                << "\"h2d_ms\":" << cuda_metrics.h2d_ms << ','
                << "\"d2h_ms\":" << cuda_metrics.d2h_ms << ','
                << "\"scalar_sync_ms\":" << cuda_metrics.scalar_sync_ms << ','
                << "\"peak_device_bytes\":"
                << cuda_metrics.peak_device_bytes << ','
#else
                << "\"allocation_ms\":0,"
                << "\"h2d_ms\":0,"
                << "\"d2h_ms\":0,"
                << "\"scalar_sync_ms\":0,"
                << "\"peak_device_bytes\":0,"
#endif
                << "\"validation_ms\":" << validation_ms << ','
                << "\"total_ms\":" << total_ms << "}\n";
    }
    return valid ? EXIT_SUCCESS : 2;
  } catch (const std::exception& error) {
    if (!mpi_backend || process_rank == 0) {
      std::cerr << "pls_dot_product: " << error.what() << '\n';
    }
    return EXIT_FAILURE;
  }
}
