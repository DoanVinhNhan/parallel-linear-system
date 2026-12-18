#pragma once

#include <cstddef>
#include <filesystem>

#include "pls/core/types.hpp"

namespace pls::io {

[[nodiscard]] DenseMatrix read_dense_matrix_f64le(
    const std::filesystem::path& path, std::size_t n);

[[nodiscard]] Vector read_vector_f64le(const std::filesystem::path& path,
                                       std::size_t length);

[[nodiscard]] LinearProblem read_problem_f64le(
    const std::filesystem::path& matrix_path,
    const std::filesystem::path& rhs_path,
    const std::filesystem::path& initial_guess_path, std::size_t n);

}  // namespace pls::io
