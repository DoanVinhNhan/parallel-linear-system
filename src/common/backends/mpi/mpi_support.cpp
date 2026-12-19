#include "pls/common/mpi_support.hpp"

#ifdef PLS_HAS_MPI

#include <climits>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace pls::mpi_support {
namespace {

void add_elapsed(const double start, double* const communication_seconds) {
  if (communication_seconds != nullptr) {
    *communication_seconds += MPI_Wtime() - start;
  }
}

int checked_int(const std::size_t value, const char* const label) {
  if (value > static_cast<std::size_t>(INT_MAX)) {
    throw std::overflow_error(std::string(label) + " exceeds MPI int range");
  }
  return static_cast<int>(value);
}

}  // namespace

void check(const int error_code, const char* const operation) {
  if (error_code == MPI_SUCCESS) {
    return;
  }
  char buffer[MPI_MAX_ERROR_STRING]{};
  int length = 0;
  MPI_Error_string(error_code, buffer, &length);
  throw std::runtime_error(std::string(operation) + ": " +
                           std::string(buffer, static_cast<std::size_t>(length)));
}

int rank(const MPI_Comm communicator) {
  int value = 0;
  check(MPI_Comm_rank(communicator, &value), "MPI_Comm_rank");
  return value;
}

int size(const MPI_Comm communicator) {
  int value = 0;
  check(MPI_Comm_size(communicator, &value), "MPI_Comm_size");
  return value;
}

Partition contiguous_partition(const std::size_t global_size,
                               const MPI_Comm communicator) {
  const int process_count = size(communicator);
  const int process_rank = rank(communicator);
  if (process_count <= 0) {
    throw std::runtime_error("MPI communicator has no processes");
  }

  Partition partition;
  partition.global_size = global_size;
  partition.counts.resize(static_cast<std::size_t>(process_count));
  partition.displacements.resize(static_cast<std::size_t>(process_count));

  const std::size_t count = static_cast<std::size_t>(process_count);
  const std::size_t base = global_size / count;
  const std::size_t remainder = global_size % count;
  std::size_t displacement = 0;
  for (int process = 0; process < process_count; ++process) {
    const std::size_t process_index = static_cast<std::size_t>(process);
    const std::size_t local = base + (process_index < remainder ? 1U : 0U);
    partition.counts[process_index] = checked_int(local, "row count");
    partition.displacements[process_index] =
        checked_int(displacement, "row displacement");
    if (process == process_rank) {
      partition.local_begin = displacement;
      partition.local_size = local;
    }
    displacement += local;
  }
  return partition;
}

std::vector<int> scaled_counts(const Partition& partition,
                               const std::size_t factor) {
  std::vector<int> output(partition.counts.size());
  for (std::size_t index = 0; index < output.size(); ++index) {
    const std::size_t count = static_cast<std::size_t>(partition.counts[index]);
    if (factor != 0 && count > std::numeric_limits<std::size_t>::max() / factor) {
      throw std::overflow_error("scaled MPI count overflows size_t");
    }
    output[index] = checked_int(count * factor, "scaled MPI count");
  }
  return output;
}

std::vector<int> scaled_displacements(const Partition& partition,
                                      const std::size_t factor) {
  std::vector<int> output(partition.displacements.size());
  for (std::size_t index = 0; index < output.size(); ++index) {
    const std::size_t displacement =
        static_cast<std::size_t>(partition.displacements[index]);
    if (factor != 0 &&
        displacement > std::numeric_limits<std::size_t>::max() / factor) {
      throw std::overflow_error("scaled MPI displacement overflows size_t");
    }
    output[index] =
        checked_int(displacement * factor, "scaled MPI displacement");
  }
  return output;
}

std::optional<std::string> broadcast_root_error(
    const std::optional<std::string>& root_error, const int root,
    const MPI_Comm communicator, double* const communication_seconds) {
  const int process_rank = rank(communicator);
  int has_error = process_rank == root && root_error.has_value() ? 1 : 0;
  double start = MPI_Wtime();
  check(MPI_Bcast(&has_error, 1, MPI_INT, root, communicator),
        "MPI_Bcast(error flag)");
  add_elapsed(start, communication_seconds);
  if (has_error == 0) {
    return std::nullopt;
  }

  std::uint64_t length =
      process_rank == root
          ? static_cast<std::uint64_t>(root_error.value().size())
          : 0U;
  start = MPI_Wtime();
  check(MPI_Bcast(&length, 1, MPI_UINT64_T, root, communicator),
        "MPI_Bcast(error length)");
  add_elapsed(start, communication_seconds);
  if (length > static_cast<std::uint64_t>(INT_MAX)) {
    throw std::overflow_error("MPI error message is too long");
  }

  std::string message;
  if (process_rank == root) {
    message = root_error.value();
  } else {
    message.resize(static_cast<std::size_t>(length));
  }
  start = MPI_Wtime();
  check(MPI_Bcast(message.data(), static_cast<int>(length), MPI_CHAR, root,
                  communicator),
        "MPI_Bcast(error message)");
  add_elapsed(start, communication_seconds);
  return message;
}

std::size_t broadcast_size(const std::size_t root_value, const int root,
                           const MPI_Comm communicator,
                           double* const communication_seconds) {
  std::uint64_t value = static_cast<std::uint64_t>(root_value);
  const double start = MPI_Wtime();
  check(MPI_Bcast(&value, 1, MPI_UINT64_T, root, communicator),
        "MPI_Bcast(size)");
  add_elapsed(start, communication_seconds);
  if (value > static_cast<std::uint64_t>(
                  std::numeric_limits<std::size_t>::max())) {
    throw std::overflow_error("broadcast size does not fit size_t");
  }
  return static_cast<std::size_t>(value);
}

void broadcast_vector(std::vector<double>& values, const int root,
                      const MPI_Comm communicator,
                      double* const communication_seconds) {
  const int count = checked_int(values.size(), "broadcast vector size");
  const double start = MPI_Wtime();
  check(MPI_Bcast(values.data(), count, MPI_DOUBLE, root, communicator),
        "MPI_Bcast(vector)");
  add_elapsed(start, communication_seconds);
}

double allreduce_sum(const double local_value, const MPI_Comm communicator,
                     double* const communication_seconds) {
  double global_value = 0.0;
  const double start = MPI_Wtime();
  check(MPI_Allreduce(&local_value, &global_value, 1, MPI_DOUBLE, MPI_SUM,
                      communicator),
        "MPI_Allreduce(sum)");
  add_elapsed(start, communication_seconds);
  return global_value;
}

std::array<double, 2> allreduce_sum_pair(
    const std::array<double, 2>& local_values,
    const MPI_Comm communicator, double* const communication_seconds) {
  std::array<double, 2> global_values{};
  const double start = MPI_Wtime();
  check(MPI_Allreduce(local_values.data(), global_values.data(),
                      static_cast<int>(global_values.size()), MPI_DOUBLE,
                      MPI_SUM, communicator),
        "MPI_Allreduce(sum pair)");
  add_elapsed(start, communication_seconds);
  return global_values;
}

double allreduce_max(const double local_value, const MPI_Comm communicator,
                     double* const communication_seconds) {
  double global_value = 0.0;
  const double start = MPI_Wtime();
  check(MPI_Allreduce(&local_value, &global_value, 1, MPI_DOUBLE, MPI_MAX,
                      communicator),
        "MPI_Allreduce(max)");
  add_elapsed(start, communication_seconds);
  return global_value;
}

}  // namespace pls::mpi_support

#endif
