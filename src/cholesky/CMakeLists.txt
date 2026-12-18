add_library(pls_cholesky_cpu STATIC cpu/cholesky.cpp)
add_library(pls::cholesky_cpu ALIAS pls_cholesky_cpu)

target_include_directories(
  pls_cholesky_cpu
  PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
)
target_link_libraries(pls_cholesky_cpu PUBLIC pls::common)
target_compile_features(pls_cholesky_cpu PUBLIC cxx_std_17)
pls_enable_warnings(pls_cholesky_cpu)

if(PLS_ENABLE_OPENMP)
  add_library(pls_cholesky_openmp STATIC openmp/cholesky.cpp)
  add_library(pls::cholesky_openmp ALIAS pls_cholesky_openmp)

  target_include_directories(
    pls_cholesky_openmp
    PUBLIC
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  )
  target_link_libraries(pls_cholesky_openmp PUBLIC pls::common_openmp)
  target_compile_features(pls_cholesky_openmp PUBLIC cxx_std_17)
  target_compile_definitions(pls_cholesky_openmp PUBLIC PLS_HAS_OPENMP=1)
  pls_enable_warnings(pls_cholesky_openmp)
endif()
