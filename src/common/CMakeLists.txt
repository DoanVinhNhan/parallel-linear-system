add_library(
  pls_common
  STATIC
    io/binary_io.cpp
    metrics/metrics.cpp
    validation/problem_validation.cpp
)
add_library(pls::common ALIAS pls_common)

target_include_directories(
  pls_common
  PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
)

target_link_libraries(pls_common PUBLIC pls::core)
target_compile_features(pls_common PUBLIC cxx_std_17)
pls_enable_warnings(pls_common)

if(PLS_ENABLE_OPENMP)
  add_library(
    pls_common_openmp
    STATIC
      backends/openmp/operations.cpp
  )
  add_library(pls::common_openmp ALIAS pls_common_openmp)

  target_include_directories(
    pls_common_openmp
    PUBLIC
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  )

  target_link_libraries(
    pls_common_openmp
    PUBLIC
      pls::common
      OpenMP::OpenMP_CXX
  )
  target_compile_features(pls_common_openmp PUBLIC cxx_std_17)
  pls_enable_warnings(pls_common_openmp)
endif()
