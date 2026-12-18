add_library(pls_jacobi_cpu STATIC cpu/jacobi.cpp)
add_library(pls::jacobi_cpu ALIAS pls_jacobi_cpu)

target_include_directories(
  pls_jacobi_cpu
  PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
)
target_link_libraries(pls_jacobi_cpu PUBLIC pls::common)
target_compile_features(pls_jacobi_cpu PUBLIC cxx_std_17)
pls_enable_warnings(pls_jacobi_cpu)

if(PLS_ENABLE_OPENMP)
  add_library(pls_jacobi_openmp STATIC openmp/jacobi.cpp)
  add_library(pls::jacobi_openmp ALIAS pls_jacobi_openmp)

  target_include_directories(
    pls_jacobi_openmp
    PUBLIC
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  )
  target_link_libraries(pls_jacobi_openmp PUBLIC pls::common_openmp)
  target_compile_features(pls_jacobi_openmp PUBLIC cxx_std_17)
  target_compile_definitions(pls_jacobi_openmp PUBLIC PLS_HAS_OPENMP=1)
  pls_enable_warnings(pls_jacobi_openmp)
endif()
