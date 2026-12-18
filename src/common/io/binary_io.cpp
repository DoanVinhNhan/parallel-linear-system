#include "pls/common/io.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace pls::io {

namespace {

std::size_t checked_byte_count(const std::size_t count) {
  if (count > std::numeric_limits<std::size_t>::max() / sizeof(double)) {
    throw std::overflow_error("binary input size overflows size_t");
  }
  return count * sizeof(double);
}

bool host_is_little_endian() noexcept {
  const std::uint16_t value = 1;
  return *reinterpret_cast<const unsigned char*>(&value) == 1;
}

double byteswap_double(const double input) noexcept {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &input, sizeof(bits));
  bits = ((bits & 0x00000000000000FFULL) << 56U) |
         ((bits & 0x000000000000FF00ULL) << 40U) |
         ((bits & 0x0000000000FF0000ULL) << 24U) |
         ((bits & 0x00000000FF000000ULL) << 8U) |
         ((bits & 0x000000FF00000000ULL) >> 8U) |
         ((bits & 0x0000FF0000000000ULL) >> 24U) |
         ((bits & 0x00FF000000000000ULL) >> 40U) |
         ((bits & 0xFF00000000000000ULL) >> 56U);
  double output = 0.0;
  std::memcpy(&output, &bits, sizeof(output));
  return output;
}

Vector read_values(const std::filesystem::path& path, const std::size_t count) {
  const std::size_t expected_bytes = checked_byte_count(count);
  std::error_code error;
  const std::uintmax_t actual_bytes = std::filesystem::file_size(path, error);
  if (error) {
    throw std::runtime_error("cannot inspect binary input " + path.string() +
                             ": " + error.message());
  }
  if (actual_bytes != expected_bytes) {
    throw std::runtime_error("unexpected byte count for " + path.string() +
                             ": expected " +
                             std::to_string(expected_bytes) + ", got " +
                             std::to_string(actual_bytes));
  }

  Vector values(count);
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    throw std::runtime_error("cannot open binary input " + path.string());
  }
  stream.read(reinterpret_cast<char*>(values.data()),
              static_cast<std::streamsize>(expected_bytes));
  if (!stream || stream.gcount() != static_cast<std::streamsize>(expected_bytes)) {
    throw std::runtime_error("cannot read complete binary input " + path.string());
  }

  if (!host_is_little_endian()) {
    std::transform(values.begin(), values.end(), values.begin(), byteswap_double);
  }
  return values;
}

}  // namespace

DenseMatrix read_dense_matrix_f64le(const std::filesystem::path& path,
                                    const std::size_t n) {
  if (n != 0 && n > std::numeric_limits<std::size_t>::max() / n) {
    throw std::overflow_error("matrix dimension overflows size_t");
  }
  return DenseMatrix(n, read_values(path, n * n));
}

Vector read_vector_f64le(const std::filesystem::path& path,
                         const std::size_t length) {
  return read_values(path, length);
}

LinearProblem read_problem_f64le(
    const std::filesystem::path& matrix_path,
    const std::filesystem::path& rhs_path,
    const std::filesystem::path& initial_guess_path, const std::size_t n) {
  return LinearProblem{read_dense_matrix_f64le(matrix_path, n),
                       read_vector_f64le(rhs_path, n),
                       read_vector_f64le(initial_guess_path, n)};
}

}  // namespace pls::io
