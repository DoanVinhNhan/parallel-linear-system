#pragma once

#include <optional>
#include <string>

#include "pls/core/types.hpp"

namespace pls::validation {

[[nodiscard]] std::optional<std::string> validate_linear_problem(
    const LinearProblem& problem);

[[nodiscard]] std::optional<std::string> validate_iterative_config(
    const SolveConfig& config);

[[nodiscard]] std::optional<std::string> validate_symmetric(
    const DenseMatrix& matrix, double relative_tolerance = 1.0e-12);

[[nodiscard]] bool all_finite(const Vector& values) noexcept;

}  // namespace pls::validation
