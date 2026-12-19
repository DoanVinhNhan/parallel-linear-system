#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace pls {

using Vector = std::vector<double>;

class DenseMatrix {
 public:
  DenseMatrix() = default;
  explicit DenseMatrix(std::size_t n);
  DenseMatrix(std::size_t n, Vector values);

  [[nodiscard]] std::size_t n() const noexcept { return n_; }
  [[nodiscard]] const Vector& values() const noexcept { return values_; }
  [[nodiscard]] Vector& values() noexcept { return values_; }

  [[nodiscard]] double operator()(std::size_t row, std::size_t column) const;
  [[nodiscard]] double& operator()(std::size_t row, std::size_t column);

 private:
  std::size_t n_{0};
  Vector values_{};
};

struct LinearProblem {
  DenseMatrix A;
  Vector b;
  Vector x0;
};

enum class SolveStatus {
  success,
  validation_failed,
  max_iterations,
  invalid_input,
  numerical_breakdown,
  not_spd,
};

[[nodiscard]] const char* to_string(SolveStatus status) noexcept;

struct SolveConfig {
  double relative_tolerance{1.0e-10};
  std::size_t max_iterations{10000};
  std::size_t check_every{1};
  std::size_t block_size{64};
  std::size_t threads_per_block{256};
};

struct SolveResult {
  SolveStatus status{SolveStatus::invalid_input};
  Vector x{};
  std::size_t iterations{0};
  std::size_t checks{0};
  double residual_l2{0.0};
  std::optional<double> relative_residual_l2{};
  double solve_ms{0.0};
  double allocation_ms{0.0};
  double h2d_ms{0.0};
  double d2h_ms{0.0};
  double scalar_sync_ms{0.0};
  double communication_ms{0.0};
  std::size_t peak_device_bytes{0};
  std::string message{};
};

}  // namespace pls
